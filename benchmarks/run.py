#!/usr/bin/env python3
"""benchmarks/run.py -- the ONE entrypoint to reproduce any accuracy cell.

    python benchmarks/run.py --method <m> --bench <b> [--budget B | --cr C] [opts]

Looks up benchmarks/registry.py, assembles the exact sm_120 container command
the sweep scripts build by hand, PRINTS it (the reproduction line), and runs it
inside scripts/container_exec.sh. Nothing about the env, the backend, or the
runner flags is implicit -- the printed command is copy-pasteable and self-
contained.

Examples
--------
  # LOCKS-Fast flagship (rki4 rank-8, fixed budget), LongBench-v1 hotpotqa, GPU 0
  python benchmarks/run.py --method locks --bench longbenchv1 \
      --subset hotpotqa --budget 256 --gpu 0

  # rki4 rank ablation (rank 4 / rank 2 -- just switch the method), GPU 1
  python benchmarks/run.py --method locks-r4 --bench longbenchv1 \
      --subset qasper --budget 256 --gpu 1

  # exact-LSE oracle, RULER 16K all tasks @ 128, 10% of records
  python benchmarks/run.py --method lse --bench ruler \
      --length 16384 --subset all --budget 128 --fraction 0.1 --gpu 2

  # dense FullKV reference for AIME25 (no budget)
  python benchmarks/run.py --method fullkv --bench aime25 --gpu 3

  # just show the command (no GPU touched):
  python benchmarks/run.py --method quest --bench longbenchv1 \
      --subset qasper --budget 512 --dry-run

Design: the method->plugin mapping is owned by
vllm/integration/runner_common.py::configure_env() (called by every runner from
--method). This script owns ONLY the container-env block + the sweep-script
extras + the runner flags, all read from registry.py. Results land at the
unchanged results/{model}-vllm/{tag}/... convention (leaf_dir is authoritative).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import registry as R   # noqa: E402


def _sub_root(value: str, root: str) -> str:
    return value.replace("<ROOT>", root)


def _lane_source(extra_env: list[str] | None) -> str:
    """"LOCKS_DEPLOYED" when a human opted down/forced, "" for the default."""
    for kv in (extra_env or []):
        if kv.split("=", 1)[0] in ("LOCKS_DEPLOYED", "LOCKS_LANES"):
            return "LOCKS_DEPLOYED"
    return ""


def build_env_block(method: R.Method, root: str, attn_backend: str | None,
                    extra_env: list[str] | None = None,
                    lane: dict | None = None) -> str:
    """The `export ...` lines that go inside `container_exec.sh bash -lc '...'`,
    reproducing the sm_120 recipe for this method's env-block family.

    ``extra_env`` (--env KEY=VAL, repeatable) is appended LAST so it can
    override anything above it. It exists because container_exec.sh runs
    `singularity exec --cleanenv`, which WIPES the host environment: a variable
    exported around this script never reaches the engine. That failure is
    SILENT -- the run completes and produces a plausible score for the
    unmodified configuration -- so a flag intended for the engine MUST travel
    inside this block, where it is also visible in the printed reproduction
    line.

    ``lane`` (locks methods only; registry.resolve_lane_set) is the DEPLOYED
    kernel set. It is emitted here rather than left to the container so that
    --dry-run shows the configuration that will actually run: the historical
    failure was precisely a flag set that no artifact of the run mentioned.
    It goes BEFORE ``extra_env`` so an explicit --env still wins, and it
    carries LOCKS_LANES so runner_common resolves from the SAME request and can
    only reduce further, never silently re-expand."""
    lines = [
        f"export HOME={R.HOME_DIR}; mkdir -p {R.HOME_DIR} {R.CACHE_ROOT}/triton",
    ]
    for k, v in R.BASE_ENV.items():
        if k == "HOME":
            continue
        lines.append(f"export {k}={shlex.quote(_sub_root(v, root))}")
    # LD_LIBRARY_PATH is a shell glob -- emit verbatim (do NOT quote the $()).
    lines.append(f"export LD_LIBRARY_PATH={R.LD_LIBRARY_PATH_SHELL}")

    if method.family == "locks":
        lines.append(R.LOCKS_MATERIALIZE)          # idempotent plugin materialization
    elif method.family == "dynkv":
        for k, v in R.DYNKV_ENV.items():           # v0 coverage-path extras
            lines.append(f"export {k}={shlex.quote(v)}")
    else:                                          # family "fa"
        if attn_backend:
            lines.append(f"export VLLM_ATTENTION_BACKEND={attn_backend}")

    # per-method sweep-script extras (KVCOMP_LSE_COMBINE, LOCKS_R8_RANK,
    # KVCOMP_DYN_SCORE, ...)
    for k, v in method.env.items():
        lines.append(f"export {k}={shlex.quote(v)}")

    # the DEPLOYED kernel set (production default; see registry.resolve_lane_set)
    if lane is not None:
        for line in R.lane_banner(lane, "run.py", _lane_source(extra_env)):
            lines.append("# " + line)
        lines.append(f"export LOCKS_LANES={lane['resolved']}")
        if lane["reductions"]:
            # the REASONS travel with the resolution: the engine stamps them
            # into the manifest, so a cell explains its own configuration
            # without the run.py log.
            lines.append("export LOCKS_LANES_WHY=" + shlex.quote(json.dumps(
                [dict(r) for r in lane["reductions"]], separators=(",", ":"))))
        for k, v in sorted(lane["env"].items()):
            lines.append(f"export {k}={shlex.quote(v)}")

    for kv in (extra_env or []):
        if "=" not in kv:
            raise SystemExit(f"--env expects KEY=VAL, got {kv!r}")
        k, v = kv.split("=", 1)
        lines.append(f"export {k}={shlex.quote(v)}")
    return "\n".join(lines)


def build_runner_cmd(method: R.Method, bench: R.Bench, args, root: str) -> list[str]:
    """The `python <runner> ...` argv (after the env block)."""
    pythonpath = _sub_root(R.PYTHONPATH_TMPL, root)
    backend = args.backend or method.backend
    # A method may override the runner for a given benchmark leaf (kvzip's
    # decode must activate a precomputed kept-set per record, which the standard
    # runner does not do). Default is the bench's own runner.
    runner = method.runner_by_leaf.get(bench.leaf, bench.runner)
    cmd = [
        f"PYTHONPATH={pythonpath}", "VLLM_LOGGING_LEVEL=WARNING",
        "python", runner,
        "--method", method.runner_method,
        "--tag", args.tag or method.result_tag,
        "--seed", str(args.seed),
        "--backend", backend,
    ]
    # bench defaults first, method flags second: a method-specific flag (e.g.
    # chunkkv's --gpu-memory-utilization) overrides the bench default under
    # argparse last-wins.
    cmd += list(bench.extra_args)
    cmd += [_sub_root(f, root) for f in method.flags]   # <ROOT> -> repo root
    # argparse last-wins, so appending overrides the bench default
    if getattr(args, "max_num_seqs", None) is not None:
        cmd += ["--max-num-seqs", str(args.max_num_seqs)]

    # model / hf-id (retrieval passes both; reasoning uses the runner default)
    if bench.pass_model or args.model or args.hf_id:
        model = args.model or bench.model
        cmd += ["--model", model]
        hf_id = args.hf_id or _sub_root(R.MODELS[model]["hf_id"], root)
        cmd += ["--hf-id", hf_id]

    # subset / length axis
    if bench.length_axis:                          # RULER
        if args.length is None:
            raise SystemExit(f"--length required for {bench.key} "
                             f"(choices: {list(bench.length_axis)})")
        cmd += ["--length", str(args.length), "--subset", args.subset or "all"]
    elif bench.leaf in ("reasoning", "swebench"):
        pass                    # subset fixed in extra_args (reasoning: --subset;
                                # swebench SCAFFOLD: --dataset) -- no --subset here
    else:                                           # LongBench
        if not args.subset:
            raise SystemExit(f"--subset required for {bench.key} "
                             f"(one of {list(bench.subsets)} or 'all')")
        cmd += ["--subset", args.subset]

    # budget axis
    if method.budget_style == "tokens":
        if args.budget is None:
            raise SystemExit(f"--budget required for method {method.key} "
                             f"(grid {list(R.BUDGET_GRID)})")
        cmd += ["--budget", str(args.budget)]
    elif method.budget_style == "coverage":
        if args.cr is None:
            raise SystemExit(f"--cr required for method {method.key} "
                             f"(coverage points {list(R.COVERAGE_GRID)})")
        cmd += ["--cr", str(args.cr), "--table", "kvunion"]
    # "dense" and "klsh": budget encoded in flags / disabled -- nothing to add.

    if getattr(args, "max_new_tokens", 0):
        cmd += ["--max-new-tokens", str(args.max_new_tokens)]
    if getattr(args, "avg_k", 0):
        cmd += ["--avg-k", str(args.avg_k)]
    if getattr(args, "block_size", 0):
        cmd += ["--block-size", str(args.block_size)]
    # record slice: --sample-n (seeded exact-N) wins over --limit wins over --fraction
    if getattr(args, "sample_n", None) is not None:
        cmd += ["--sample-n", str(args.sample_n)]
    elif args.limit is not None:
        cmd += ["--limit", str(args.limit)]
    else:
        frac = args.fraction if args.fraction is not None else bench.default_frac
        cmd += ["--fraction", str(frac)]
    return cmd


# --------------------------------------------------------------------------
# POST-RUN CORRECTNESS GATE
# --------------------------------------------------------------------------
# Running a cell is not the same as running a VALID cell. Before this gate,
# run.py returned the subprocess exit code, so a cell whose decode rows were
# 87% sparse / 13% silently served as FullKV exited 0 and landed on disk
# looking fine. That is exactly how ~1,350 locks cells and 5 lse cells became
# contaminated. A cell is VALID only if:
#   * metrics.json exists (rc==0 alone proves nothing), AND
#   * for a sparse method, its activation block reports frac == 1.0 with
#     dense_decode_rows == 0 and VALID true, AND
#   * for lse/locks, dense_layers == 0 (the runner default is 2, i.e. layers
#     0-1 run FullKV and inflate the arm toward the dense line).
# Dense references (fullkv) legitimately have no activation block; absence
# there is expected and is NOT treated as a failure.
# These keys are read from MANIFESTS ON DISK, so renaming one here silently
# de-references every manifest already written -- and a gate that cannot find
# the block PASSES the cell. The 2026-07-22 amass->locks rename was therefore
# applied to the DATA as well (133 manifests migrated, values untouched), so a
# single spelling is correct and no compat entry is needed. If a key is ever
# renamed again, migrate the manifests in the same change.
_ACT_KEYS = ("locks_activation", "lse_activation", "quest_activation",
             "shadowkv_activation", "rocketkv_activation", "rkv_activation", "triattention_activation", "lazyeviction_activation")

# Methods that MUST prove they ran sparse. For these a MISSING activation block
# is a FAILURE, not a pass. Several ports (chunkkv, rkv, hardkv,
# triattention, snapkv) carried the same max_query_len batch fallback that
# silently served decode rows as FullKV, and they stamp no accounting at all
# (shadowkv, rocketkv and kvzip were fixed 2026-07-22: batch-split + activation
# block; kvzip additionally had a SILENT full-attention path inside its decode
# for "no kept-set active", now the itemized `no_kept_set` gate) -- so "no block" used to mean "assumed clean", which is the
# exact inversion that let contaminated cells be reported as results.
# Absence of evidence is not evidence of sparsity.
_DENSE_METHODS = frozenset({"fullkv"})


def _is_sparse(method_key: str) -> bool:
    return method_key not in _DENSE_METHODS


def validate_cell(root: str, model: str, tag: str, since: float,
                  method_key: str = "") -> int:
    """0 if every manifest written by this run passes its gate, else 1."""
    import glob
    import json
    pat = os.path.join(root, "results", f"{model}-vllm", tag, "**", "manifest.json")
    fresh = [m for m in glob.glob(pat, recursive=True)
             if os.path.getmtime(m) >= since - 1.0]
    if not fresh:
        print(f"GATE FAIL: no manifest written under results/{model}-vllm/{tag}/ "
              f"-- the cell produced NO RESULT", flush=True)
        return 1
    bad = 0
    for mf in sorted(fresh):
        d = json.load(open(mf))
        cell = os.path.relpath(os.path.dirname(mf), root)
        if not os.path.exists(os.path.join(os.path.dirname(mf), "metrics.json")):
            print(f"GATE FAIL: {cell} has a manifest but NO metrics.json"); bad += 1
            continue
        act = next((d[k] for k in _ACT_KEYS if isinstance(d.get(k), dict)), None)
        # Quest stamps a differently-SHAPED block: man["quest"] with
        # sparse_activation / dense_fallback_reasons instead of frac /
        # dense_reasons. Normalise it rather than let the gate report "no
        # accounting" -- a wrong reason is nearly as bad as a wrong verdict.
        if act is None and isinstance(d.get("quest"), dict) \
                and "sparse_activation" in d["quest"]:
            q = d["quest"]
            act = {"frac": q.get("sparse_activation"),
                   "dense_decode_rows": (q.get("eligible_steps", 0)
                                         - q.get("sparse_steps", 0)),
                   "VALID": q.get("VALID"),
                   "dense_reasons": q.get("dense_fallback_reasons", {})}
        if act is None:
            if _is_sparse(method_key):
                print(f"GATE FAIL : {cell}  ->  method '{method_key}' is SPARSE but "
                      f"stamped NO activation block, so it CANNOT be shown that it "
                      f"did not silently fall back to FullKV. Add accounting to that "
                      f"port (mirror the lse/locks stamps in runner_common) before "
                      f"trusting this number.")
                bad += 1
            else:
                print(f"GATE ok   : {cell} (dense reference '{method_key}', "
                      f"no activation block expected)")
            continue
        why = []
        if act.get("frac") != 1.0:
            why.append(f"frac={act.get('frac')}")
        if act.get("dense_decode_rows", -1) != 0:
            why.append(f"dense_decode_rows={act.get('dense_decode_rows')}")
        if not act.get("VALID"):
            why.append("VALID=false")
        if act.get("dense_reasons"):
            why.append(f"dense_reasons={act.get('dense_reasons')}")
        for blk in ("lse", "locks"):
            if isinstance(d.get(blk), dict) and d[blk].get("dense_layers") not in (0, None):
                why.append(f"{blk}.dense_layers={d[blk]['dense_layers']}")
        if why:
            print(f"GATE FAIL : {cell}  ->  {', '.join(why)}"); bad += 1
        else:
            print(f"GATE PASS : {cell}  activation=1.0000 dense_rows=0")
    if bad:
        print(f"GATE FAIL: {bad} cell(s) INVALID -- treat as NO RESULT, do not "
              f"report these numbers", flush=True)
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Reproduce one accuracy cell (method x bench x budget) in vLLM.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--method", required=True, choices=sorted(R.METHODS),
                    help="selection method (see registry.METHODS)")
    ap.add_argument("--bench", required=True, choices=sorted(R.BENCHES),
                    help="benchmark (see registry.BENCHES)")
    ap.add_argument("--budget", type=int, default=None,
                    help=f"tokens per (layer, KV-head); grid {list(R.BUDGET_GRID)} "
                         "(fixed-budget methods)")
    ap.add_argument("--cr", type=float, default=None,
                    help=f"adaptive coverage 1-budget; {list(R.COVERAGE_GRID)} "
                         "(dynkv coverage methods, e.g. locks-quad)")
    ap.add_argument("--subset", default=None,
                    help="benchmark subset (LongBench) or 'all' (RULER)")
    ap.add_argument("--length", type=int, default=None,
                    help="RULER context length (4096/8192/16384/32768)")
    ap.add_argument("--model", default=None, help="override the default model key")
    ap.add_argument("--hf-id", default=None, help="override the HF id / model dir")
    ap.add_argument("--fraction", type=float, default=None,
                    help="fraction of records (default: per-bench)")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap to N records (wins over --fraction)")
    ap.add_argument("--sample-n", type=int, default=None,
                    help="deterministic seeded exact-N sample (wins over --limit; "
                         "InfiniteBench; reproducible + trackable via _sample_ids sidecar)")
    ap.add_argument("--max-new-tokens", type=int, default=0,
                    help="override the bench generation budget (appended AFTER "
                         "the bench extra_args -> argparse last-wins; for models "
                         "whose window is smaller than the bench default, e.g. "
                         "EXAONE-32K vs aime26's 38912)")
    ap.add_argument("--avg-k", type=int, default=0,
                    help="override the bench avg@k (appended AFTER the bench "
                         "extra_args -> argparse last-wins; user ruling "
                         "2026-07-27: aime26 LOCKS grid runs avg@1 seed0, "
                         "flagship FullKV anchors stay avg@4)")
    ap.add_argument("--block-size", type=int, default=0,
                    help="override the engine KV block_size = LOCKS page size "
                         "(appended AFTER the bench extra_args -> argparse "
                         "last-wins). rki4 supports page in {16,32,64}; 32/64 "
                         "run the six-slab (non-AOS) lane -- do NOT combine with "
                         "RKI4_MMA_AOS=1 (AOS records are p16-only).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None,
                    help="results tag (default: the method's canonical tag)")
    ap.add_argument("--backend", default=None,
                    help="vLLM backend v1/v0 (default: per-method)")
    ap.add_argument("--max-num-seqs", type=int, default=None,
                    help="override the bench default max_num_seqs. Used for the "
                         "batch-split GATE: a fixed method must give the SAME "
                         "answer at mns=1 (no mixed batches, so the fallback "
                         "cannot fire) as at mns>1.")
    ap.add_argument("--gpu", default=None,
                    help="CUDA_VISIBLE_DEVICES for this run (e.g. 0)")
    ap.add_argument("--attn-backend", default=R.FA_BACKEND,
                    help="family-'fa' attention backend (default FLASH_ATTN; "
                         "ignored for locks/dynkv). Pass '' to auto-select.")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VAL",
                    help="extra env exported INSIDE the container, repeatable. "
                         "Required for engine-facing flags: container_exec.sh "
                         "uses singularity --cleanenv, so host env does NOT "
                         "cross the boundary (it is dropped silently).")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the command and exit (no GPU touched)")
    args = ap.parse_args()

    root = os.environ.get("KVCOMP_ROOT") or os.path.abspath(
        os.path.join(os.path.dirname(__file__), ".."))

    method = R.resolve_method(args.method)
    bench = R.resolve_bench(args.bench)
    if method.stub:
        raise SystemExit(
            f"method {method.key!r} is a STUB (parent porting the backend): "
            f"{method.note}\nNot yet dispatchable through run.py.")

    # DEPLOYED KERNEL SET (locks only -- these flags are ours, and leaking one
    # into a baseline would corrupt the comparison the paper rests on, so the
    # gate is the runner method, exactly the condition configure_env uses).
    lane = None
    if method.runner_method == "locks":
        req = ""
        rank = method.env.get("LOCKS_RKI4_RANK", "")  # alias default; --env wins
        for kv in args.env:                    # an explicit --env still decides
            k = kv.split("=", 1)[0]
            if k in ("LOCKS_DEPLOYED", "LOCKS_LANES"):
                req = kv.split("=", 1)[1]
            elif k == "LOCKS_RKI4_RANK":
                rank = kv.split("=", 1)[1]
        model_key = args.model or bench.model
        lane = R.resolve_lane_set(
            requested=req, model_key=model_key,
            hf_id=args.hf_id or _sub_root(R.MODELS[model_key]["hf_id"], root),
            max_num_seqs=R.effective_max_num_seqs(bench, args.max_num_seqs),
            ctx_ceiling=R.bench_ctx_ceiling(bench, args.length), rank=rank,
            root=root)

    env_block = build_env_block(method, root, args.attn_backend or None,
                                args.env, lane)
    runner_cmd = build_runner_cmd(method, bench, args, root)
    script = env_block + "\n  " + " ".join(runner_cmd) + "\n"

    container = os.path.join(root, "scripts", "container_exec.sh")
    argv = [container, "bash", "-lc", script]

    # the reproduction line (self-contained; copy-pasteable)
    prefix = f"CUDA_VISIBLE_DEVICES={args.gpu} " if args.gpu is not None else ""
    tag = args.tag or method.result_tag
    cr = R.cr_dir_for(method, budget=args.budget, cr=args.cr)
    model = args.model or bench.model
    subset = args.subset or bench.subsets[0]
    print("=" * 78)
    print(f"# method={method.key} bench={bench.key} model={model} tag={tag} "
          f"backend={args.backend or method.backend}")
    print(f"# results -> results/{model}-vllm/{tag}/{bench.leaf}/{subset}/"
          f"{cr}/seed{args.seed}/...")
    if lane is not None:
        for line in R.lane_banner(lane, "run.py", _lane_source(args.env)):
            print("# " + line)
    print("=" * 78)
    print(prefix + " ".join(shlex.quote(a) for a in argv))
    print("=" * 78, flush=True)

    if args.dry_run:
        return 0

    run_env = dict(os.environ)
    run_env["KVCOMP_ROOT"] = root
    if args.gpu is not None:
        run_env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    import time
    t0 = time.time()
    rc = subprocess.run(argv, env=run_env).returncode
    if rc != 0:
        print(f"RUN FAIL: runner exited rc={rc} -- NO RESULT", flush=True)
        return rc
    print("=" * 78, flush=True)
    grc = validate_cell(root, model, tag, t0, method.key)
    print("=" * 78, flush=True)
    return grc


if __name__ == "__main__":
    raise SystemExit(main())
