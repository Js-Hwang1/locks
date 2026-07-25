#!/usr/bin/env python3
"""benchmarks/sweep.py -- PULL-QUEUE sweep driver over benchmarks/run.py.

Why this exists: the previous shell launchers ran jobs in WAVES, waiting for a
whole wave of N to finish before starting the next. A wave costs as long as its
slowest cell, so with LongBench cells spanning 200s..3000s the GPUs sat idle a
large fraction of the time -- measured 2.7h wall for 1.6h of work on 15 GPUs,
i.e. ~40% wasted. Here each worker owns one GPU and PULLS the next job the
instant it frees, so the only idle time is the tail.

Every cell goes through benchmarks/run.py, so every cell gets the post-run
correctness gate (activation == 1.0, dense_decode_rows == 0, ...). A cell whose
gate fails is reported as FAILED and is NOT counted as done.

Resumable: a cell that already exists AND passes its gate is skipped, so an
interrupted sweep can be relaunched without redoing work -- and, unlike an
existence-only check, a contaminated cell is re-run rather than protected.

  python benchmarks/sweep.py --method quest --budget 64,128,256,512,1024,2048 \
      --bench longbenchv1,ruler --max-num-seqs 4 --tag quest
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shlex
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
import registry as R   # noqa: E402
from run import _ACT_KEYS   # noqa: E402  ONE list of activation keys, shared
                            # with the post-run gate: a key added for a new
                            # method must not have to be added twice.

# GPUs we must never take (other users' jobs on shared nodes).
FOREIGN = {("b40x4-01", 1), ("b40x4-03", 2), ("b40x4-07", 0),
           ("b40x4-09", 0), ("b40x4-09", 2)}
NEED_MIB = 82000

RULER_TASKS = ["niah_single_1", "niah_single_2", "niah_single_3",
               "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
               "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe",
               "qa_1", "qa_2"]
LB_SUBSETS = ["narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa",
              "musique", "dureader", "gov_report", "qmsum", "multi_news",
              "trec", "triviaqa", "samsum", "passage_retrieval_en"]

# InfiniteBench RUN SET. The upstream task list is 12 and stays 12 in
# infinitebench.ALL_TASKS (pinned by test_infinitebench_parity.py against
# OpenBMB/InfiniteBench); this is the subset we EVALUATE, which is a different
# thing and is documented as an exclusion.
#
# math_calc is excluded for two independent reasons, either of which alone is
# disqualifying:
#   1. PROMPTING. We wrap the whole prompt in one user turn and drop upstream's
#      system message. For math_calc that also drops a 4-message few-shot
#      priming ("1 + 2 - 4 - 10" -> "[1, 3, -1, -11]") whose only job is to make
#      the model emit a bare list of numbers. It therefore scores near zero for
#      PROMPTING reasons, not compression reasons, and reporting it as a
#      compression result would be wrong.
#   2. FAIRNESS. It carries max_new_tokens=30000, an order of magnitude past any
#      other task, and several baselines do not handle long generation on equal
#      terms (KVzip's reads grow with the generated tail; RocketKV sizes its
#      split against prompt+generation). A task where the arms are not comparable
#      is not evidence, whatever the numbers say.
INFINITEBENCH_TASKS = ["passkey", "number_string", "kv_retrieval",
                       "longdialogue_qa_eng", "longbook_sum_eng",
                       "longbook_choice_eng", "longbook_qa_eng",
                       "longbook_qa_chn", "math_find", "code_run", "code_debug"]
INFINITEBENCH_EXCLUDED = {"math_calc": "prompting artifact + 30000-token "
                                       "generation the baselines cannot serve fairly"}

_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def alloc_nodes() -> list[str]:
    """b40x4 nodes from OUR slurm allocation -- never a hardcoded guess."""
    try:
        raw = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h",
                              "-t", "RUNNING", "-o", "%N"],
                             capture_output=True, text=True, timeout=30).stdout
        names = subprocess.run(["scontrol", "show", "hostnames",
                                ",".join(x for x in raw.split() if x)],
                               capture_output=True, text=True, timeout=30).stdout
        return sorted({n for n in names.split() if n.startswith("b40x4-")})
    except Exception as e:                                   # noqa: BLE001
        log(f"squeue failed ({e}); no nodes")
        return []


def free_gpus(nodes: list[str]) -> list[tuple[str, int]]:
    out = []
    for n in nodes:
        try:
            r = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", f"{n}-ib",
                 "nvidia-smi --query-gpu=index,memory.free "
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=40)
            if r.returncode != 0:
                continue
            for line in r.stdout.strip().splitlines():
                i, free = (x.strip() for x in line.split(","))
                if (n, int(i)) in FOREIGN:
                    continue
                if int(free) > NEED_MIB:
                    out.append((n, int(i)))
        except Exception:                                    # noqa: BLE001
            continue
    return out


def cell_ok(tag: str, model: str, bench: str, subset: str, budget, length,
            sparse: bool, want_mns: int | None = None) -> bool:
    """True only if the cell EXISTS, PASSES its gate, AND was produced under the
    SAME configuration we are asking for.

    Existence alone would protect a contaminated cell from being re-run. Gate
    alone is not enough either: a cell run at a different max_num_seqs is
    perfectly VALID but not COMPARABLE -- batch shape changes reduction order,
    which flips near-tie page selections (measured: 32/50 records differ between
    mns=1 and mns=4 at b=64). Reusing one would silently mix two configurations
    inside a single tag."""
    import glob
    leaf = f"B{budget}" if budget is not None else "cr0"
    parts = [ROOT, "results", f"{model}-vllm", tag, bench]
    if length:
        parts.append(str(length))
    parts += [subset, leaf, "**", "manifest.json"]
    for mf in glob.glob(os.path.join(*parts), recursive=True):
        if not os.path.exists(os.path.join(os.path.dirname(mf), "metrics.json")):
            return False
        d = json.load(open(mf))
        act = next((d[k] for k in _ACT_KEYS if isinstance(d.get(k), dict)), None)
        if act is None and isinstance(d.get("quest"), dict) \
                and "sparse_activation" in d["quest"]:
            q = d["quest"]
            act = {"frac": q.get("sparse_activation"),
                   "dense_decode_rows": (q.get("eligible_steps", 0)
                                         - q.get("sparse_steps", 0)),
                   "VALID": q.get("VALID"), "dense_reasons": q.get("dense_fallback_reasons")}
        if want_mns is not None:
            ek = d.get("engine_kwargs") or {}
            got = ek.get("max_num_seqs", d.get("max_num_seqs"))
            if got is not None and int(got) != int(want_mns):
                return False           # different config -> re-run, do not reuse
        if act is None:
            return not sparse          # dense refs legitimately have no block
        return bool(act.get("frac") == 1.0
                    and act.get("dense_decode_rows", -1) == 0
                    and act.get("VALID") and not act.get("dense_reasons"))
    return False


def run_cell(node: str, gpu: int, job: dict, args) -> tuple[bool, str]:
    cmd = [sys.executable, os.path.join(ROOT, "benchmarks", "run.py"),
           "--method", args.method, "--bench", job["bench"],
           "--subset", job["subset"], "--seed", str(args.seed),
           "--tag", args.tag, "--gpu", str(gpu)]
    if job.get("length"):
        cmd += ["--length", str(job["length"])]
    if job.get("budget") is not None:
        cmd += ["--budget", str(job["budget"])]
    if job.get("sample_n"):
        cmd += ["--sample-n", str(job["sample_n"])]   # seeded EXACT-N subset
    else:
        cmd += ["--fraction", str(job["fraction"])]
    if args.max_num_seqs is not None:
        cmd += ["--max-num-seqs", str(args.max_num_seqs)]
    remote = f"cd {shlex.quote(ROOT)} && " + " ".join(shlex.quote(c) for c in cmd)
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", f"{node}-ib", remote],
                       capture_output=True, text=True)
    os.makedirs(os.path.join(ROOT, ".sweep_logs"), exist_ok=True)
    with open(os.path.join(ROOT, ".sweep_logs", job["name"] + ".log"), "w") as fh:
        fh.write(r.stdout + "\n" + r.stderr)
    gate = "GATE FAIL" not in r.stdout
    m = re.findall(r"'(?:score|average)': ([0-9.]+)", r.stdout)
    return (r.returncode == 0 and gate), (m[-1] if m else "?")


def worker(node: str, gpu: int, q: "queue.Queue[dict]", args, stats: dict):
    while True:
        try:
            job = q.get_nowait()
        except queue.Empty:
            return
        try:
            if cell_ok(args.tag, job["model"], job["bench_leaf"], job["subset"],
                       job.get("budget"), job.get("length"), args.method != "fullkv",
                       want_mns=args.max_num_seqs):
                with _print_lock:
                    stats["skip"] += 1
                log(f"SKIP  {job['name']}")
                continue
            t0 = time.time()
            ok, score = run_cell(node, gpu, job, args)
            dt = int(time.time() - t0)
            with _print_lock:
                stats["ok" if ok else "fail"] += 1
                done = stats["ok"] + stats["fail"] + stats["skip"]
            log(f"{'OK  ' if ok else 'FAIL'} {job['name']:<34} score={score:<7} "
                f"{dt:>4}s {node}:gpu{gpu}   [{done}/{stats['total']}]")
        finally:
            q.task_done()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bench", default="longbenchv1,ruler")
    ap.add_argument("--budget", default="64,128,256,512,1024,2048",
                    help="comma list; empty for dense methods")
    ap.add_argument("--lengths", default="16384,32768")
    ap.add_argument("--lb-fraction", type=float, default=1.0)
    ap.add_argument("--ruler-fraction", type=float, default=0.1)
    ap.add_argument("--max-num-seqs", type=int, default=None)
    ap.add_argument("--sample-n", type=int, default=0,
                    help="InfiniteBench: seeded EXACT-N record subset "
                         "(base.sample_n). 50 for the paper line.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="llama3.1-8B")
    ap.add_argument("--gpus", default=None,
                    help="explicit node:gpu list, comma separated, e.g. "
                         "'b40x4-01:0,h200x8-01:1'. Overrides squeue discovery. "
                         "Use this to pin an arm to ONE architecture: sm_90a and "
                         "sm_120 resolve near-tie page selections differently, so "
                         "splitting one arm across both makes it internally "
                         "inconsistent in the same way mixed max_num_seqs did.")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    budgets = [int(b) for b in a.budget.split(",") if b] or [None]
    benches = [b for b in a.bench.split(",") if b]
    jobs = []
    for B in budgets:                        # budget-major: b=64 finishes first
        for bench in benches:
            if bench == "ruler":
                for L in (int(x) for x in a.lengths.split(",")):
                    for t in RULER_TASKS:
                        jobs.append(dict(bench="ruler", bench_leaf="ruler",
                                         subset=t, length=L, budget=B,
                                         fraction=a.ruler_fraction, model=a.model,
                                         name=f"ruler{L//1024}K-{t}-B{B}"))
            elif bench == "infinitebench":
                for t in INFINITEBENCH_TASKS:
                    jobs.append(dict(bench="infinitebench",
                                     bench_leaf="infinitebench", subset=t,
                                     length=None, budget=B, fraction=1.0,
                                     sample_n=a.sample_n, model=a.model,
                                     name=f"inf-{t}-" + (f"B{B}" if B else "cr0")))
            else:
                for s in LB_SUBSETS:
                    jobs.append(dict(bench=bench, bench_leaf="longbench",
                                     subset=s, length=None, budget=B,
                                     fraction=a.lb_fraction, model=a.model,
                                     name=f"lb-{s}-B{B}"))
    if a.gpus:
        gpus = [(x.split(":")[0], int(x.split(":")[1])) for x in a.gpus.split(",") if x]
        nodes = sorted({g[0] for g in gpus})
    else:
        nodes = alloc_nodes()
        gpus = free_gpus(nodes)
    log(f"allocation: {nodes}")
    log(f"usable GPUs: {len(gpus)} -> {gpus}")
    log(f"jobs: {len(jobs)} (budget-major)")
    if a.dry_run or not gpus:
        for j in jobs[:5]:
            log(f"  would run {j['name']}")
        return 0 if gpus else 1

    q: "queue.Queue[dict]" = queue.Queue()
    for j in jobs:
        q.put(j)
    stats = {"ok": 0, "fail": 0, "skip": 0, "total": len(jobs)}
    t0 = time.time()
    ths = [threading.Thread(target=worker, args=(n, g, q, a, stats), daemon=True)
           for n, g in gpus]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    log(f"DONE ok={stats['ok']} fail={stats['fail']} skip={stats['skip']} "
        f"in {(time.time()-t0)/60:.1f} min")
    return 1 if stats["fail"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
