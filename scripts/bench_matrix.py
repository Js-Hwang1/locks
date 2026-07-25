#!/usr/bin/env python3
"""bench_matrix — one-command benchmark driver for the vLLM+dynkv stack.

OPERATING MODEL (primary mode): ONE benchmark at a time at MAXIMUM
throughput. Configs (fullkv / dyn-topp95 / dyn-fix10 / custom KVCOMP env
passthrough) run SEQUENTIALLY — each config gets the ENTIRE node: its record
set is sharded across ALL GPUs (one engine per GPU, large batches), shards
are merged into one metrics.json afterwards, and the manifest records the
shard layout. --parallel-configs restores side-by-side configs (secondary).

Sharding granularity:
  * NEW runners (math500, aime, swebench, scbench): record-level
    --record-slice i/n; n_slices = n_gpus // n_units (so units x slices
    saturates the node); merged deterministically (original record order) by
    this file's --merge mode inside the container.
  * EXISTING runners (longbench, ruler: many subsets/tasks): subset-level
    sharding — the config's subsets are striped across all GPUs (the
    scripts/*_v1.sh pattern). longbench-v2 has a single unit and its runner
    (unmodified, per repo policy) has no --record-slice: it runs one engine
    per config (known gap, documented in ours_doc/BENCH_MATRIX.md).

Runs on the GPU node's HOST python3 (3.9, stdlib only); every unit of work is
executed inside the container via scripts/container_exec.sh with the
canonical /tmp/kvcomp_vllm24 env block (CLAUDE.md / HANDOFF_V2 §5).

Usage (from the repo root on a GPU node):
  scripts/bench_matrix.sh math500      --configs fullkv,dyn-topp95 --limit 10
  scripts/bench_matrix.sh aime         --configs fullkv,dyn-topp95
  scripts/bench_matrix.sh ruler        --ruler-length 16384 --fraction 0.1
  scripts/bench_matrix.sh longbench    --fraction 0.1
  scripts/bench_matrix.sh longbench-v2 --fraction 0.1
  scripts/bench_matrix.sh scbench      --limit 4 --scbench-tasks scbench_kv
  scripts/bench_matrix.sh swebench     --limit 10
  # custom config: KVCOMP env passthrough
  scripts/bench_matrix.sh ruler --configs custom --custom-tag dyn-w32 \
      --extra-env "KVCOMP_DYN_TABLE=topp;KVCOMP_DYN_TOPP=0.95" --window-pages 32

Results land in the standard per-runner leaves
results/<model>-vllm/<tag>/<bench>/<subset>/<cr>/seed0/<part>/ and are never
clobbered across --limit/--fraction settings. A summary (+ ACTIVE/fallback
verification per run) is written to logs/bench_matrix/<ts>_<bench>/summary.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# --------------------------------------------------------------------------- #
# Canonical container env block (HANDOFF_V2 §5; lbv2_v1.sh / ruler32k_v1.sh)    #
# --------------------------------------------------------------------------- #
ENV_BLOCK = r"""
export HOME=/tmp/kvcomp_home; mkdir -p /tmp/kvcomp_home /tmp/kvcomp_cache24/triton
export KVCOMP_VLLM_SITE=/tmp/kvcomp_vllm24
export LD_LIBRARY_PATH=$(ls -d /tmp/kvcomp_vllm24/nvidia/*/lib 2>/dev/null | tr "\n" ":")$LD_LIBRARY_PATH
export XDG_CACHE_HOME=/tmp/kvcomp_cache24 VLLM_CACHE_ROOT=/tmp/kvcomp_cache24/vllm
export TRITON_CACHE_DIR=/tmp/kvcomp_cache24/triton HF_HOME=$KVCOMP_ROOT/hf_cache
export TRITON_LIBCUDA_PATH=/.singularity.d/libs
""".strip()

RUN_PY = ("PYTHONPATH=/tmp/kvcomp_vllm24:$KVCOMP_ROOT/src "
          "VLLM_LOGGING_LEVEL=WARNING python")

# Configs: tag + runner flags (canonical quality configs; scripts/*_v1.sh).
# "budgets": True configs expand over --budgets (matched-B baseline axis, one run
# per budget under a B<budget>/ leaf); else a single --cr run.
CONFIGS = {
    "fullkv": {"tag": "fullkv", "flags": ["--method", "fullkv"], "budgets": False},
    "quest":  {"tag": "quest",  "flags": ["--method", "quest"],  "budgets": True},
    "locks":  {"tag": "locks",  "flags": ["--method", "locks", "--table", "qhead"],
               "budgets": True},
    "dyn-topp95": {"tag": "dyn-topp95",
                   "flags": ["--table", "topp", "--topp", "0.95"], "budgets": False},
    "dyn-fix10": {"tag": "dyn-fix10", "flags": ["--table", "qhead"], "budgets": False},
    # "custom": tag from --custom-tag, KVCOMP env from --extra-env
}

LB_SUBSETS = ["narrativeqa", "qasper", "multifieldqa_en", "hotpotqa",
              "2wikimqa", "musique", "dureader", "gov_report", "qmsum",
              "multi_news", "trec", "triviaqa", "samsum",
              "passage_retrieval_en"]
RULER_TASKS = ["niah_single_1", "niah_single_2", "niah_single_3",
               "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
               "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe",
               "qa_1", "qa_2"]
SCBENCH_TASKS = ["scbench_kv", "scbench_prefix_suffix", "scbench_vt",
                 "scbench_qa_eng", "scbench_summary"]

# bench -> (runner, default max_num_seqs, record-sliceable?)
# max_num_seqs defaults: short-context reasoning benches run big batches
# (prompt ~0.3K, KV grows at decode); 32K+ context benches are KV-bound.
# Measured saturation numbers live in ours_doc/BENCH_MATRIX.md.
BENCHES = {
    "math500":      ("vllm/integration/run_reasoning_vllm.py", 32, True),
    "aime":         ("vllm/integration/run_reasoning_vllm.py", 32, True),
    "longbench":    ("vllm/integration/run_longbench_vllm.py", 4, False),
    "longbench-v2": ("vllm/integration/run_lbv2_vllm.py", 4, False),
    "ruler":        ("vllm/integration/run_ruler_vllm.py", 4, False),
    "scbench":      ("vllm/integration/run_scbench_vllm.py", 4, True),
    "swebench":     ("vllm/integration/run_swebench_vllm.py", 8, True),
}
NEW_RUNNERS = {"math500", "aime", "scbench", "swebench"}  # support --record-slice etc.


def units_for(bench, args):
    if bench == "math500":
        return ["math500"]
    if bench == "aime":
        return ["aime24", "aime25"]
    if bench == "longbench":
        return (args.lb_subsets.split(",") if args.lb_subsets else LB_SUBSETS)
    if bench == "longbench-v2":
        return ["0shot"]
    if bench == "ruler":
        return (args.ruler_tasks.split(",") if args.ruler_tasks else RULER_TASKS)
    if bench == "scbench":
        return (args.scbench_tasks.split(",") if args.scbench_tasks
                else SCBENCH_TASKS)
    if bench == "swebench":
        return [args.swebench_dataset]
    raise KeyError(bench)


def unit_flags(bench, unit, args):
    if bench in ("math500", "aime"):
        return ["--subset", unit]
    if bench == "longbench":
        return ["--subset", unit]
    if bench == "longbench-v2":
        return ["--subset", "0shot"]
    if bench == "ruler":
        return ["--length", str(args.ruler_length), "--subset", unit]
    if bench == "scbench":
        return ["--tasks", unit]
    if bench == "swebench":
        return ["--dataset", unit]
    raise KeyError(bench)


def bench_subset_dir(bench, unit, args):
    """Relative results dir under <tag>/ for a (bench, unit) leaf."""
    if bench in ("math500", "aime"):
        return f"reasoning/{unit}"
    if bench == "longbench":
        return f"longbench/{unit}"
    if bench == "longbench-v2":
        return "longbench-v2/0shot"
    if bench == "ruler":
        return f"ruler/{args.ruler_length}/{unit}"
    if bench == "scbench":
        return f"scbench/{unit}"
    if bench == "swebench":
        return f"swebench/{unit}"
    raise KeyError(bench)


def part_dir(args):
    if args.limit:
        return f"limit{args.limit}"
    if args.fraction < 1.0:
        return f"frac{args.fraction:g}"
    return "full"


def cr_dir(cfg_name, args, budget=0):
    if cfg_name == "fullkv":
        return "cr0"
    if budget:
        return f"B{budget}"
    return f"cr{args.cr:g}"


def leaf_for(bench, cfg_name, tag, unit, args, budget=0):
    return (REPO / "results" / f"{args.model}-vllm" / tag
            / bench_subset_dir(bench, unit, args) / cr_dir(cfg_name, args, budget)
            / "seed0" / part_dir(args))


# --------------------------------------------------------------------------- #
# Run construction                                                             #
# --------------------------------------------------------------------------- #
def build_runs(args):
    """-> (runs, n_slices). One run = one engine on one GPU. Configs run
    SEQUENTIALLY (each gets the whole node), so per config the node is filled
    with units x slices work items: sliceable benches shard records
    n_slices = n_gpus // n_units ways; non-sliceable ones stripe their
    subsets/tasks over the GPUs."""
    runner, default_seqs, sliceable = BENCHES[args.bench]
    max_seqs = args.max_num_seqs or default_seqs
    n_gpus = len(args.gpu_list)

    cfgs = []
    for name in args.configs.split(","):
        name = name.strip()
        if name == "custom":
            if not args.custom_tag:
                sys.exit("--configs custom requires --custom-tag")
            cfgs.append((name, {"tag": args.custom_tag, "flags": [], "budgets": False}))
        elif name in CONFIGS:
            cfgs.append((name, CONFIGS[name]))
        else:
            sys.exit(f"unknown config {name!r} (known: "
                     f"{sorted(CONFIGS) + ['custom']})")

    budgets = [int(b) for b in args.budgets.split(",") if b != ""]
    units = units_for(args.bench, args)
    slices = 1
    if sliceable:
        slices = max(1, n_gpus // len(units))
        # side-by-side configs (secondary mode) split the node between them
        if args.parallel_configs:
            slices = max(1, n_gpus // (len(units) * max(len(cfgs), 1)))

    runs = []
    for cfg_name, cfg in cfgs:
        # budget-taking configs expand over --budgets (0 = single --cr run)
        cfg_budgets = budgets if (cfg.get("budgets") and budgets) else [0]
        for budget in cfg_budgets:
            for unit in units:
                for si in range(slices):
                    flags = ["--tag", cfg["tag"], "--cr", str(args.cr),
                             "--model", args.model, "--hf-id", args.hf_id]
                    flags += cfg["flags"]
                    if budget:
                        flags += ["--budget", str(budget)]
                    flags += unit_flags(args.bench, unit, args)
                    flags += ["--backend", args.backend,
                              "--max-num-seqs", str(max_seqs)]
                    if args.block_size:
                        flags += ["--block-size", str(args.block_size)]
                    if args.fraction < 1.0:
                        flags += ["--fraction", str(args.fraction)]
                    if args.limit:
                        flags += ["--limit", str(args.limit)]
                    if slices > 1:
                        flags += ["--record-slice", f"{si}/{slices}"]
                    if args.bench in NEW_RUNNERS and args.latency_sidecar:
                        flags += ["--latency-sidecar"]
                    if args.runner_args:
                        flags += shlex.split(args.runner_args)
                    sl = f"_slice{si}of{slices}" if slices > 1 else ""
                    bt = f"_B{budget}" if budget else ""
                    runs.append({
                        "config": cfg_name, "tag": cfg["tag"], "unit": unit,
                        "budget": budget,
                        "slice": f"{si}/{slices}" if slices > 1 else None,
                        "runner": runner, "flags": flags,
                        "leaf": leaf_for(args.bench, cfg_name, cfg["tag"], unit,
                                         args, budget),
                        "log_name":
                            f"{cfg['tag']}{bt}_{unit}{sl}.log".replace("/", "-"),
                    })
    return runs, slices


def shell_line(args, runner, flags):
    env_lines = [ENV_BLOCK,
                 f"export KVCOMP_DYN_WINDOW_PAGES={args.window_pages}"]
    if args.kv_layout:
        env_lines.append(f"export VLLM_KV_CACHE_LAYOUT={args.kv_layout}")
    for kv in filter(None, (args.extra_env or "").split(";")):
        k, _, v = kv.partition("=")
        env_lines.append(f"export {k.strip()}={shlex.quote(v.strip())}")
    py = " ".join([RUN_PY, runner] + [shlex.quote(f) for f in flags])
    return "\n".join(env_lines + [py])


def execute(runs, args, log_dir):
    """PRIMARY mode: configs sequential, each config's runs striped across
    ALL GPUs (per-GPU sequential queues, GPUs in parallel — the lb_vllm.sh
    pattern). --parallel-configs stripes everything at once instead."""
    if args.parallel_configs:
        waves = [runs]
    else:
        order = []  # preserve --configs order
        for r in runs:
            if r["config"] not in order:
                order.append(r["config"])
        waves = [[r for r in runs if r["config"] == c] for c in order]

    def worker(gpu, queue):
        for run in queue:
            log = log_dir / run["log_name"]
            cmd = ["scripts/container_exec.sh", "bash", "-lc",
                   shell_line(args, run["runner"], run["flags"])]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            print(f"[matrix] gpu{gpu} START {run['log_name']}", flush=True)
            t0 = time.time()
            with open(log, "w") as f:
                f.write("# " + " ".join(map(shlex.quote, cmd)) + "\n\n")
                f.flush()
                rc = subprocess.run(cmd, cwd=REPO, env=env, stdout=f,
                                    stderr=subprocess.STDOUT).returncode
            run["returncode"] = rc
            run["wall_s"] = round(time.time() - t0, 1)
            run["log"] = str(log)
            verify_log(run, log)
            state = "OK" if rc == 0 else f"FAILED rc={rc}"
            print(f"[matrix] gpu{gpu} {state} {run['log_name']} "
                  f"({run['wall_s']}s) active={run['active_verified']} "
                  f"fallback_lines={run['fallback_lines']}", flush=True)

    for wave_i, wave in enumerate(waves):
        if len(waves) > 1:
            print(f"[matrix] === config wave {wave_i + 1}/{len(waves)}: "
                  f"{wave[0]['config']} ({len(wave)} runs, full node) ===",
                  flush=True)
        gpu_queues = {g: [] for g in args.gpu_list}
        for i, run in enumerate(wave):
            gpu_queues[args.gpu_list[i % len(args.gpu_list)]].append(run)
        threads = [threading.Thread(target=worker, args=(g, q), daemon=True)
                   for g, q in gpu_queues.items() if q]
        for t in threads:
            t.start()
        for t in threads:
            t.join()


def verify_log(run, log):
    """Rule: a dyn run is REAL only if [dynkv...] ACTIVE printed from the
    EngineCore and there are zero 'fallback' lines."""
    active = False
    fallback = 0
    try:
        for line in open(log, errors="replace"):
            if "ACTIVE" in line and any(b in line for b in (
                    "dynkv", "quest_plugin", "[quest]", "[magicpig]",
                    "[rkv]", "[snapkv]", "[lse]")):
                active = True
            if "fallback" in line:
                fallback += 1
    except OSError:
        pass
    is_dyn = run["tag"] != "fullkv"
    run["active_seen"] = active
    run["fallback_lines"] = fallback
    run["active_verified"] = (active and fallback == 0) if is_dyn else True
    if is_dyn and not run["active_verified"]:
        print(f"[matrix] WARNING: dyn run {run['log_name']} NOT verified "
              f"(active={active}, fallback_lines={fallback}) — "
              f"treat its numbers as INVALID", flush=True)
    if not is_dyn and active:
        print(f"[matrix] WARNING: fullkv run {run['log_name']} printed a "
              f"dynkv ACTIVE line — plugin not disabled?!", flush=True)


# --------------------------------------------------------------------------- #
# Merge mode (runs INSIDE the container; imports kvcomp scorers)               #
# --------------------------------------------------------------------------- #
def merge_leaf(leaf, bench):
    """Merge slice outputs deterministically. Slice i holds records[i::n] of
    the deterministic (subsample-seeded, then --limit'd) record list, in
    order — so round-robin interleaving the slice files restores the ORIGINAL
    record order exactly, independent of which shard finished first."""
    sys.path.insert(0, str(REPO / "src"))
    leaf = Path(leaf)

    def slice_index(p):
        m = re.match(r"slice(\d+)of(\d+)$", p.name)
        return int(m.group(1)) if m else 1 << 30

    slice_dirs = sorted(leaf.glob("slice*of*"), key=slice_index)
    per_slice = []
    for sd in slice_dirs:
        p = sd / "predictions.jsonl"
        if p.exists():
            with open(p, encoding="utf-8") as f:
                per_slice.append([json.loads(line) for line in f if line.strip()])
        else:
            per_slice.append([])
    total = sum(len(s) for s in per_slice)
    if not total:
        sys.exit(f"[merge] no slice*of*/predictions.jsonl under {leaf}")
    try:
        preds = [per_slice[j % len(per_slice)][j // len(per_slice)]
                 for j in range(total)]
    except IndexError:
        sys.exit(f"[merge] incomplete shard set under {leaf}: "
                 f"sizes {[len(s) for s in per_slice]} are not a valid "
                 f"records[i::n] partition — did a shard run fail?")

    if bench in ("math500", "aime"):
        from kvcomp.benchmarks import reasoning as module
    elif bench == "swebench":
        from kvcomp.benchmarks import swebench as module
    elif bench == "scbench":
        from kvcomp.benchmarks import scbench as module
    else:
        sys.exit(f"[merge] bench {bench} is not sharded — nothing to merge")
    metrics = module.score(preds)

    with open(leaf / "predictions.jsonl", "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False, default=str) + "\n")
    (leaf / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    slice_manifests = []
    for sd in slice_dirs:
        m = sd / "manifest.json"
        if m.exists():
            slice_manifests.append(json.loads(m.read_text()))
    wall = max((m.get("wall_time_s") or 0) for m in slice_manifests) \
        if slice_manifests else None
    (leaf / "manifest.json").write_text(json.dumps({
        "merged_from": [sd.name for sd in slice_dirs],
        "shard_layout": {"n_slices": len(slice_dirs),
                         "scheme": "slice i = records[i::n] of the "
                                   "deterministic record list; merge "
                                   "restores original order",
                         "per_slice_n": [len(s) for s in per_slice]},
        "n_records": len(preds),
        "wall_time_s_max_slice": wall,
        "records_per_min_aggregate":
            round(60.0 * len(preds) / wall, 3) if wall else None,
        "metrics": metrics,
        "slice_manifests": slice_manifests}, indent=2, default=str))
    if bench == "swebench":  # official preds format, concatenated
        with open(leaf / "preds.jsonl", "w", encoding="utf-8") as f:
            for sd in slice_dirs:
                p = sd / "preds.jsonl"
                if p.exists():
                    f.write(p.read_text(encoding="utf-8"))
    print(f"[merge] {len(preds)} records from {len(slice_dirs)} slices -> "
          f"{leaf / 'metrics.json'}\n{json.dumps(metrics, default=str)}")


def merge_all(runs, args, log_dir):
    leaves = sorted({str(r["leaf"]) for r in runs if r["slice"]})
    for i, leaf in enumerate(leaves):
        cmd = ["scripts/container_exec.sh", "bash", "-lc",
               f"PYTHONPATH=/tmp/kvcomp_vllm24:$KVCOMP_ROOT/src python "
               f"scripts/bench_matrix.py --merge {shlex.quote(leaf)} "
               f"--bench-name {args.bench}"]
        # <tag>/<bench.../subset>/<cr>/seed0/<part> -> unique readable log name
        rel = Path(leaf).relative_to(REPO / "results")
        log = log_dir / ("merge_" + "_".join(rel.parts[1:]).replace("/", "-")
                         + f"_{i}.log")
        with open(log, "w") as f:
            rc = subprocess.run(cmd, cwd=REPO, stdout=f,
                                stderr=subprocess.STDOUT).returncode
        print(f"[matrix] merge {'OK' if rc == 0 else 'FAILED'}: {leaf}",
              flush=True)


# --------------------------------------------------------------------------- #
# Summary                                                                      #
# --------------------------------------------------------------------------- #
def summarize(runs, args, log_dir):
    rows = []
    seen = set()
    for run in runs:
        key = (run["config"], run.get("budget", 0), run["unit"])
        if key in seen:  # slices share a merged leaf; report once
            continue
        seen.add(key)
        leaf = run["leaf"]
        metrics = manifest = None
        if (leaf / "metrics.json").exists():
            metrics = json.loads((leaf / "metrics.json").read_text())
        if (leaf / "manifest.json").exists():
            manifest = json.loads((leaf / "manifest.json").read_text())
        rpm = None
        if manifest:
            rpm = manifest.get("records_per_min",
                               manifest.get("records_per_min_aggregate"))
            if rpm is None and manifest.get("wall_time_s"):
                rpm = round(60.0 * manifest.get("n_records", 0)
                            / manifest["wall_time_s"], 3)
        peers = [r for r in runs
                 if (r["config"], r.get("budget", 0), r["unit"]) == key]
        rows.append({
            "config": run["config"], "tag": run["tag"], "unit": run["unit"],
            "budget": run.get("budget", 0),
            "leaf": str(leaf), "metrics": metrics, "records_per_min": rpm,
            "returncodes": [r.get("returncode") for r in peers],
            "active_verified": all(r.get("active_verified") for r in peers),
            "fallback_lines": sum(r.get("fallback_lines", 0) for r in peers),
            "logs": [r.get("log") for r in peers],
        })
    summary = {"bench": args.bench, "argv": sys.argv[1:], "rows": rows,
               "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (log_dir / "summary.json").write_text(json.dumps(summary, indent=2,
                                                     default=str))
    print(f"\n===== bench_matrix summary: {args.bench} "
          f"({part_dir(args)}) =====")
    for row in rows:
        m = row["metrics"]
        mtxt = (json.dumps(m, default=str)[:100] if m else "NO METRICS")
        ok = ("ok" if all(rc == 0 for rc in row["returncodes"]
                          if rc is not None) else "FAILED")
        ver = "verified" if row["active_verified"] else "UNVERIFIED"
        bt = f"B{row['budget']}" if row.get("budget") else "-"
        print(f"  {row['config']:<10} {bt:<7} {row['unit']:<20} {ok:<7} "
              f"{ver:<11} rec/min={row['records_per_min']} {mtxt}")
    print(f"summary -> {log_dir / 'summary.json'}")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bench", nargs="?", choices=sorted(BENCHES),
                    help="benchmark to run")
    ap.add_argument("--configs", default="fullkv,dyn-topp95",
                    help=f"comma list of {sorted(CONFIGS) + ['custom']}")
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0,
                    help="per-unit record cap (results under limitN/)")
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--cr", type=float, default=0.9,
                    help="compression ratio for dyn configs (canonical 0.9)")
    ap.add_argument("--backend", choices=("v0", "v1"), default="v1")
    ap.add_argument("--max-num-seqs", type=int, default=0,
                    help="0 = per-bench default "
                         f"({ {b: s for b, (_, s, _) in BENCHES.items()} })")
    ap.add_argument("--window-pages", type=int, default=16,
                    help="KVCOMP_DYN_WINDOW_PAGES (canonical 16)")
    ap.add_argument("--kv-layout", default="",
                    help="VLLM_KV_CACHE_LAYOUT (e.g. HND for serving parity; "
                         "empty = engine default, matches collected quality runs)")
    ap.add_argument("--extra-env", default="",
                    help="semicolon list K=V exported inside the container "
                         "(KVCOMP_DYN_* passthrough for custom configs)")
    ap.add_argument("--custom-tag", default="",
                    help="results tag for --configs custom")
    ap.add_argument("--runner-args", default="",
                    help="extra flags appended verbatim to every runner call")
    ap.add_argument("--latency-sidecar", action="store_true",
                    help="per-request latency.json (new runners only)")
    ap.add_argument("--parallel-configs", action="store_true",
                    help="secondary mode: run configs side-by-side splitting "
                         "the node, instead of sequentially at full node "
                         "throughput (the default)")
    ap.add_argument("--ruler-length", type=int, default=16384,
                    choices=(4096, 8192, 16384, 32768))
    ap.add_argument("--ruler-tasks", default="", help="comma subset of RULER tasks")
    ap.add_argument("--lb-subsets", default="", help="comma subset of LBv1 subsets")
    ap.add_argument("--scbench-tasks", default="",
                    help=f"comma subset of {SCBENCH_TASKS}")
    ap.add_argument("--swebench-dataset", default="lite-oracle",
                    choices=("lite-oracle", "full-oracle"))
    ap.add_argument("--model", default="qwen3-4B")
    ap.add_argument("--hf-id", default="Qwen/Qwen3-4B",
                    help="HF id / local snapshot path passed to the runner")
    ap.add_argument("--budgets", default="",
                    help="comma matched-B token budgets (e.g. 64,128,256,512,"
                         "1024,2048); expands quest/locks configs into per-budget "
                         "runs under B<budget>/ leaves")
    ap.add_argument("--block-size", type=int, default=0,
                    help="engine KV block size (16 = page-16 for matched-B "
                         "quest/locks; 0 = engine default)")
    ap.add_argument("--dry-run", action="store_true")
    # merge mode (internal; executed inside the container)
    ap.add_argument("--merge", default="",
                    help="INTERNAL: merge slice outputs under this leaf dir")
    ap.add_argument("--bench-name", default="",
                    help="INTERNAL: bench name for --merge scoring")
    args = ap.parse_args()

    if args.merge:
        merge_leaf(args.merge, args.bench_name or "math500")
        return
    if not args.bench:
        ap.error("bench is required (or --merge)")
    if args.limit and args.fraction < 1.0:
        ap.error("use --limit OR --fraction, not both")
    args.gpu_list = [int(g) for g in args.gpus.split(",") if g != ""]

    runs, slices = build_runs(args)
    ts = time.strftime("%Y%m%d-%H%M%S")
    log_dir = REPO / "logs" / "bench_matrix" / f"{ts}_{args.bench}"
    log_dir.mkdir(parents=True, exist_ok=True)

    print(f"[matrix] {args.bench}: {len(runs)} runs "
          f"({args.configs}; {slices} slice(s)/unit) on GPUs {args.gpu_list}; "
          f"logs -> {log_dir}", flush=True)
    if args.dry_run:
        for run in runs:
            print(f"\n--- gpu-queue slot: {run['log_name']} ---")
            print(shell_line(args, run["runner"], run["flags"]))
        return

    execute(runs, args, log_dir)
    if slices > 1:
        merge_all(runs, args, log_dir)
    summarize(runs, args, log_dir)


if __name__ == "__main__":
    main()
