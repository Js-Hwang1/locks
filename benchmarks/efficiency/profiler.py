#!/usr/bin/env python3
"""Per-kernel nsys decomposition of the steady-state decode step (the only
profiler).

    python benchmarks/efficiency/profiler.py --arm dense-fa3 --gpu 2 --ctx 16k,64k,256k
    python benchmarks/efficiency/profiler.py --arm locks --rank 8 --gpu 3 --ctx 1m

Companion to e2e.py and importing its arm/env definitions, so a profile is
always OF the exact configuration the e2e cell measured (same engine args,
same deployed LOCKS env). Answers what the latency table cannot:
  1. WHICH kernel each backend actually dispatches (the kernel name in the
     emitted table is the dispatch proof: FA3 vs FA2 vs FlashInfer).
  2. What fraction of a decode step is ATTENTION vs everything else -- the
     Amdahl ceiling on any attention-side speedup -- and, for the locks arm,
     the score / select / sparse-decode side-work decomposition.

Per ctx: one containerized engine run under nsys with a cudaProfilerApi-fenced
window of exactly --steps steady-state decode steps (--cuda-graph-trace=node,
or the CUDA graph hides every kernel; prefill/warm are OUTSIDE the capture).
Artifacts per (arm, tp, ctx, bs) under results/nsys/:
  <tag>.nsys-rep / <tag>.sqlite            raw (timeline queries)
  <tag>_cuda_gpu_kern_sum.csv              per-kernel GPU-time table
  <tag>_decomp.json                        classified per-step decomposition

GATES (a violated gate refuses the artifact rather than publishing it):
  sentinel   locks arm must print "[locks] ACTIVE" from the engine process
  lockstep   every fenced step must emit exactly B tokens
  PROFILE_OK the inner run must complete its window and say so
  non-empty  a capture whose kern_sum has zero rows is refused, never cached

SCOPE NOTES: busy_ms_per_step is a sum over every captured device and stream.
At --tp>1 it is a multi-GPU sum (exposed_gap is meaningless and set to None);
for arms with side streams (locks) busy can exceed wall, and a negative
exposed gap MEANS overlap, not an error.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e2e import (ROOT, MODEL_DEFAULT, LADDER_DEFAULT, parse_ctx, arm_dir,  # noqa: E402
                 arm_setup, run_in_container, sentinel_ok, cell_timeout,
                 build_prompts, model_max_len)

# Kernel-name classification, first match wins (checked lowercase). LOCKS
# classes precede the generic ones; "attention" precedes "gemm" so FA3's
# splitkv/combine kernels are not caught by "splitk". Unmatched -> "other",
# and the per-ctx top-kernel table makes any misclassification visible.
CLASSES = [
    ("locks_score", ("r8i4", "locks_score", "score_")),
    ("locks_select", ("sel_", "nrmtopb", "topb", "pmax", "tauc", "finish", "gpmax")),
    ("locks_sparse_decode", ("sparse_decode", "locks_decode", "sd_fused",
                             "merge_splits")),
    ("kv_write", ("reshape_and_cache", "concat_and_cache")),   # ..._flash: before attention
    ("attention", ("flash", "fmha", "attn", "attention", "mha_", "batchdecode",
                   "batchprefill", "paged", "merge_states", "unified", "sdpa")),
    ("gemm", ("nvjet", "cutlass", "xmma", "gemm", "wgmma", "matmul", "splitk")),
    ("norm_rope_act", ("rms_norm", "layernorm", "layer_norm", "rotary", "rope",
                       "act_and_mul", "silu", "gelu")),
    ("sampler_logits", ("logits", "sampl", "softmax", "argmax", "topk", "gumbel")),
    ("comm", ("nccl", "allreduce", "all_reduce", "custom_ar", "cross_device")),
    ("elementwise", ("elementwise", "vectorized", "copy_", "cat_", "fill_",
                     "index_", "indexselect", "embedding", "triu", "arange",
                     "flip", "reduce")),
]


def classify(name: str) -> str:
    low = name.lower()
    for cls, pats in CLASSES:
        if any(p in low for p in pats):
            return cls
    return "other"


# ================================================================ inner
def inner_main(a):
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    import torch
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    mnbt = 8192
    est_prefill = -(-a.batch * a.ctx // mnbt) + a.batch
    n_out = a.steps + est_prefill + 96
    max_len = min(a.ctx + n_out + 8, model_max_len(a.model))
    ctx_eff = max_len - n_out - 8

    llm = LLM(model=a.model, tensor_parallel_size=a.tp, enforce_eager=False,
              disable_custom_all_reduce=(a.tp > 1), trust_remote_code=True,
              max_model_len=max_len, max_num_seqs=a.batch,
              max_num_batched_tokens=min(mnbt, max_len), block_size=16,
              gpu_memory_utilization=a.gpu_util, enable_prefix_caching=False,
              disable_log_stats=True, seed=0, attention_backend=a.backend,
              attention_config=({"flash_attn_version": a.fa_version}
                                if a.fa_version else None))
    engine = llm.llm_engine

    cc = engine.vllm_config.cache_config
    cap = getattr(cc, "kv_cache_size_tokens", None) or ((cc.num_gpu_blocks or 0) * 16)
    need = a.batch * (ctx_eff + n_out)
    _m = 1.0 if a.arm == "locks-mem" else 0.98   # mem pool is demand-planned (+1%+64)
    if cap and need > cap * _m:
        print(f"PROFILE_SKIP kv_capacity need={need} cap={cap} ctx={ctx_eff}")
        return

    sp = SamplingParams(temperature=0.0, max_tokens=n_out, ignore_eos=True,
                        detokenize=False, output_kind=RequestOutputKind.DELTA)

    def prefill(rids, prompts):
        for rid, ids in zip(rids, prompts):
            engine.add_request(rid, TokensPrompt(prompt_token_ids=ids), sp)
        got = dict.fromkeys(rids, 0)
        while min(got.values()) == 0:
            for o in engine.step():
                got[o.request_id] += len(o.outputs[0].token_ids)

    def drain_abort(rids):
        engine.abort_request(rids)
        while engine.has_unfinished_requests():
            engine.step()

    # warm: one prefill (JIT, autotune, graph paths) + clock-ramp decode until
    # the SM clock is steady (same criterion as e2e; a profile taken on the
    # ramp publishes skewed absolute ms/step)
    from e2e import GpuMonitor
    mon = GpuMonitor().start()
    wrids = [f"w{j}" for j in range(a.batch)]
    prefill(wrids, build_prompts(tok, ctx_eff, a.batch, 999))
    wstat = mon.wait_steady(lambda: [engine.step() for _ in range(8)])
    drain_abort(wrids)
    mon.stop()

    # measurement request; its prefill stays OUTSIDE the capture
    rids = [f"p{j}" for j in range(a.batch)]
    prefill(rids, build_prompts(tok, ctx_eff, a.batch, 0))

    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    t0 = time.perf_counter()
    step_tok = []
    for _ in range(a.steps):
        with torch.cuda.nvtx.range("decode_step"):
            outs = engine.step()
        step_tok.append(sum(len(o.outputs[0].token_ids) for o in outs))
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    torch.cuda.cudart().cudaProfilerStop()
    drain_abort(rids)

    if min(step_tok) != a.batch or max(step_tok) != a.batch:
        print(f"PROFILE_LOCKSTEP_FAIL ctx={ctx_eff} batch={a.batch} step_tok={step_tok}")
        raise SystemExit(4)
    print(f"PROFILE_OK backend={a.backend} ctx={ctx_eff} batch={a.batch} "
          f"steps={a.steps} warm_steady={wstat['steady']} "
          f"wall_ms_per_step={wall / a.steps * 1e3:.4f}", flush=True)


# ================================================================ outer
def read_kern_csv(path):
    """[(total_ns, instances, name)] from an nsys kern_sum/mem_time_sum CSV."""
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            name = r.get("Name") or r.get("Operation")
            ns = r.get("Total Time (ns)")
            if name and ns:
                rows.append((int(float(ns)), int(float(r.get("Instances")
                                                       or r.get("Count") or 0)), name))
    return rows


def decompose(tag, ndir, steps, wall_ms):
    """None = refusal (missing/empty capture); callers must not cache it."""
    kpath = os.path.join(ndir, f"{tag}_cuda_gpu_kern_sum.csv")
    if not os.path.exists(kpath):
        return None
    kern = read_kern_csv(kpath)
    if not kern:
        return None
    mem_csv = os.path.join(ndir, f"{tag}_cuda_gpu_mem_time_sum.csv")
    mem = read_kern_csv(mem_csv) if os.path.exists(mem_csv) else []

    classes: dict[str, float] = {}
    named = []
    for ns, inst, name in kern:
        cls = classify(name)
        classes[cls] = classes.get(cls, 0.0) + ns
        named.append((ns, inst, cls, name))
    mem_ns = sum(ns for ns, _, _ in mem)
    if mem_ns:
        classes["memops"] = mem_ns
    busy_ms = sum(classes.values()) / steps / 1e6
    att_ms = classes.get("attention", 0.0) / steps / 1e6
    named.sort(reverse=True)
    return dict(
        tag=tag, steps=steps, wall_ms_per_step=wall_ms,
        busy_ms_per_step=round(busy_ms, 4),
        attention_ms_per_step=round(att_ms, 4),
        non_attention_ms_per_step=round(busy_ms - att_ms, 4),
        attention_pct_of_busy=round(100 * att_ms / busy_ms, 2) if busy_ms else 0.0,
        exposed_gap_ms_per_step=round(wall_ms - busy_ms, 4) if wall_ms else None,
        classes_ms_per_step={k: round(v / steps / 1e6, 4)
                             for k, v in sorted(classes.items(),
                                                key=lambda kv: -kv[1])},
        top_kernels=[dict(ms_per_step=round(ns / steps / 1e6, 4), instances=inst,
                          cls=cls, name=name[:160])
                     for ns, inst, cls, name in named[:15]],
    )


def outer_main(a):
    ctxs = parse_ctx(a.ctx)
    ad = arm_dir(a.arm, a.rank)
    ndir = os.path.join(ROOT, a.out)
    os.makedirs(ndir, exist_ok=True)
    if a.redecomp:
        # reclassify existing captures (CSV -> decomp) without re-measuring;
        # used after a CLASSES fix so cached decomps stay consistent
        for C in ctxs:
            tag = f"{ad}_tp{a.tp}_ctx{C}_bs{a.batch}"
            dj = os.path.join(ndir, tag) + "_decomp.json"
            if not os.path.exists(dj):
                continue
            old = json.load(open(dj))
            d = decompose(tag, ndir, old["steps"], old["wall_ms_per_step"])
            if d is None:
                continue
            d |= {k: old[k] for k in ("arm", "ctx", "bs", "tp", "model", "host",
                                      "t_wall_utc") if k in old}
            if old.get("tp", 1) > 1:
                d["exposed_gap_ms_per_step"] = None
                d["busy_scope"] = "sum_over_all_devices"
            d["redecomp_utc"] = time.time()
            json.dump(d, open(dj, "w"), indent=1)
            print(f"[redecomp] {tag}")
        return
    ladder = []
    for C in ctxs:
        tag = f"{ad}_tp{a.tp}_ctx{C}_bs{a.batch}"
        base = os.path.join(ndir, tag)
        dj = base + "_decomp.json"
        if os.path.exists(dj + ".SKIP"):
            print(f"[skip] {tag} (kv-capacity marker)")
            continue
        if os.path.exists(dj) and not a.refresh:
            try:
                ladder.append(json.load(open(dj)))
                # FRESHNESS TRAP (bit us 2026-07-19): this skip silently
                # returned a PRE-LAND decomp after three kernel lands, i.e.
                # a profile of code that no longer exists. Always print the
                # artifact's age so a stale hit is visible, and use --refresh
                # (or a fresh --out root) after ANY land.
                import time as _t
                age_h = (_t.time() - os.path.getmtime(dj)) / 3600.0
                print(f"[skip] {tag} (decomp exists, age {age_h:.1f}h -- "
                      f"pass --refresh if the tree changed since)")
                continue
            except json.JSONDecodeError:
                os.remove(dj)
                print(f"[warn] corrupt decomp removed, re-measuring {tag}")
        be, fav, env, util = arm_setup(a.arm, C, a.rank, a.tp, f"prof_tp{a.tp}", a.gpu)
        env |= dict(kv.split("=", 1) for kv in a.env)
        inner = ["python", "benchmarks/efficiency/profiler.py", "--inner",
                 "--arm", a.arm, "--model", a.model, "--backend", be,
                 "--fa-version", str(fav), "--ctx", str(C), "--batch", str(a.batch),
                 "--tp", str(a.tp), "--steps", str(a.steps), "--gpu-util", str(util)]
        argv = ["nsys", "profile", "--force-overwrite=true",
                "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                "--trace=cuda,nvtx", "--cuda-graph-trace=node",
                "--sample=none", "--cpuctxsw=none", "-o", base] + inner
        log = os.path.join(ndir, "logs", f"{tag}.log")
        print(f"=== profile {tag} ===", flush=True)
        rc = run_in_container(argv, env, a.gpu, log, cell_timeout(C), a.pin,
                              bare=a.bare)
        txt = open(log, errors="replace").read()
        if "PROFILE_SKIP" in txt:
            open(dj + ".SKIP", "w").write("kv_capacity")
            print(f"  skip (kv capacity), see {log}")
            continue
        okm = re.search(r"PROFILE_OK .*wall_ms_per_step=([0-9.]+)", txt)
        if rc != 0 or not okm or not sentinel_ok(a.arm, log, env):
            for ext in (".nsys-rep", ".sqlite"):
                if os.path.exists(base + ext):
                    os.remove(base + ext)
            print(f"  FAIL rc={rc} ok={bool(okm)} "
                  f"sentinel={sentinel_ok(a.arm, log, env)} -- artifacts refused, see {log}")
            print("".join(txt.splitlines(keepends=True)[-5:]), flush=True)
            continue
        wall_ms = float(okm.group(1))
        # --force-overwrite is LOAD-BEARING: without it nsys stats SKIPS
        # existing CSV outputs ("SKIPPED: output file exists"), so a fresh
        # capture silently pairs with a STALE kern_sum and the decomp lies
        # (the 21c shadow trap's second face; fired 2026-07-19 on the K7
        # post-land profile: fresh sqlite had _k5c, decomp showed _k5b).
        rc = run_in_container(
            ["nsys", "stats", "--force-export=true", "--force-overwrite=true",
             "--report", "cuda_gpu_kern_sum", "--report", "cuda_gpu_mem_time_sum",
             "--format", "csv", "--output", base, base + ".nsys-rep"],
            {}, a.gpu, log + ".stats", 900, bare=a.bare)
        if rc != 0:
            print(f"  stats export FAILED rc={rc}, see {log}.stats")
            continue
        d = decompose(tag, ndir, a.steps, wall_ms)
        if d is None:
            print(f"  EMPTY capture -- decomp refused (raw artifacts kept), see {log}")
            continue
        if a.tp > 1:
            d["exposed_gap_ms_per_step"] = None
            d["busy_scope"] = "sum_over_all_devices"
        d |= dict(arm=a.arm, ctx=C, bs=a.batch, tp=a.tp, model=a.model,
                  host=os.uname().nodename, t_wall_utc=time.time())
        json.dump(d, open(dj, "w"), indent=1)
        ladder.append(d)
        print(f"  wall {wall_ms:.3f} ms/step | busy {d['busy_ms_per_step']} | "
              f"attn {d['attention_ms_per_step']} ({d['attention_pct_of_busy']}%) | "
              f"non-attn {d['non_attention_ms_per_step']}", flush=True)
        for k in d["top_kernels"][:6]:
            print(f"    {k['ms_per_step']:>8.4f} ms/step  [{k['cls']:>14}] "
                  f"{k['name'][:90]}", flush=True)

    if ladder:
        print(f"\n[profiler] {ad} tp{a.tp} bs{a.batch} ladder (ms/step):")
        print(f"  {'ctx':>6} {'wall':>8} {'busy':>8} {'attn':>8} "
              f"{'non-attn':>9} {'attn%':>6}")
        for d in ladder:
            print(f"  {d.get('ctx', 0) // 1024:>5}K {d.get('wall_ms_per_step', 0):>8.3f} "
                  f"{d.get('busy_ms_per_step', 0):>8.3f} "
                  f"{d.get('attention_ms_per_step', 0):>8.3f} "
                  f"{d.get('non_attention_ms_per_step', 0):>9.3f} "
                  f"{d.get('attention_pct_of_busy', 0):>6.2f}", flush=True)
    print(f"PROFILER_{ad.upper()}_DONE")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["dense-fa3", "dense-fi", "locks", "locks-mem"])
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--ctx", default=LADDER_DEFAULT)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--rank", type=int, default=8, choices=[2, 4, 8])
    ap.add_argument("--steps", type=int, default=20, help="fenced decode steps")
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--out", default="results/nsys")
    ap.add_argument("--pin", default=None, help="taskset core range; give "
                    "concurrent lanes disjoint ranges")
    ap.add_argument("--refresh", action="store_true",
                    help="re-measure even if a decomp exists (MANDATORY after "
                         "any land: the skip path returns pre-land artifacts)")
    ap.add_argument("--redecomp", action="store_true",
                    help="recompute decomp JSONs from existing CSVs (no capture)")
    ap.add_argument("--env", action="append", default=[], metavar="K=V",
                    help="extra env for the engine (A/B arms; overrides "
                         "arm_setup, mirrors e2e.py -- pair profiles must use "
                         "non-canonical --out roots)")
    ap.add_argument("--bare", action="store_true",
                    help="no container: direct exec (GH200 venv boxes)")
    # inner-only
    ap.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--backend", help=argparse.SUPPRESS)
    ap.add_argument("--fa-version", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--gpu-util", type=float, default=0.90, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.inner:
        a.ctx = int(a.ctx)
        inner_main(a)
    else:
        if not a.arm:
            ap.error("--arm is required")
        outer_main(a)


if __name__ == "__main__":
    main()
