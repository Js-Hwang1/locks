"""K6 serving-latency harness for the DynKV v1 backend (vLLM 0.24).

Measures, per config, on the SAME engine args (only the KVCOMP_DYN_* env
differs; fullkv = plugin disabled -> stock FlashAttention on the identical
engine build):

  * TTFT            (submit -> first token, streaming client)
  * TPOT mean/p50/p99 (inter-token gaps of the decode stream, per token)
  * tokens/s        (generated tokens / wall of the measured wave)
  * torch.cuda.max_memory_allocated  (per worker, via collective_rpc)
  * vLLM's reported KV-cache usage   (SchedulerStats.kv_cache_usage peak via
                                      a custom stat logger, + block counts)

Methodology: engine per config in a FRESH subprocess (env-clean, no CUDA/
allocator carry-over), same engine args by construction; warmup requests
(one per prompt length) run first and are excluded; peak-memory stats are
reset after warmup. Requests are synthetic random-token prompts (seeded,
identical across configs), 256 greedy decode tokens each (ignore_eos), one
wave of N requests per prompt length submitted at once.

Configs:
  fullkv      KVCOMP_DYN_DISABLE=1
  dyn-topp95  KVCOMP_DYN_TABLE=topp  KVCOMP_DYN_TOPP=0.95
  dyn-fix10   KVCOMP_DYN_TABLE=qhead KVCOMP_DYN_BUDGET=0.10

Usage (inside the container env, see CLAUDE.md):
  python vllm/integration/bench_serve.py                      # all 3 configs
  python vllm/integration/bench_serve.py --configs fullkv,dyn-topp95 \
      --lens 8192 --n-per-len 4 --max-num-seqs 4
Results: JSON + table under results/qwen3-4B-vllm/bench/.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "results" / "qwen3-4B-vllm" / "bench"

CONFIG_ENVS = {
    "fullkv": {"KVCOMP_DYN_DISABLE": "1"},
    "dyn-topp95": {"KVCOMP_DYN_TABLE": "topp", "KVCOMP_DYN_TOPP": "0.95"},
    "dyn-fix10": {"KVCOMP_DYN_TABLE": "qhead", "KVCOMP_DYN_BUDGET": "0.10"},
}


def _percentile(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    return s[min(int(round(p * (len(s) - 1))), len(s) - 1)]


def _summ(xs: list[float]) -> dict:
    if not xs:
        return {"mean": None, "p50": None, "p99": None, "n": 0}
    return {"mean": statistics.fmean(xs), "p50": _percentile(xs, 0.50),
            "p99": _percentile(xs, 0.99), "n": len(xs)}


# --- worker-side probes (cloudpickled through collective_rpc) --------------
def _worker_peak_mem(worker):
    import torch
    return int(torch.cuda.max_memory_allocated())


def _worker_reset_peak_mem(worker):
    import torch
    torch.cuda.reset_peak_memory_stats()
    return True


def _make_prompts(seed: int, lens: list[int], n_per_len: int,
                  vocab: int = 150000) -> dict[int, list[list[int]]]:
    rng = random.Random(seed)
    lo, hi = 1000, vocab - 1000
    return {L: [[rng.randrange(lo, hi) for _ in range(L)]
                for _ in range(n_per_len)] for L in lens}


async def _stream_one(engine, prompt_ids, max_tokens, rid):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens,
                            ignore_eos=True)
    t_submit = time.perf_counter()
    ttft = None
    t_prev = None
    n_prev = 0
    tpot: list[float] = []
    async for out in engine.generate(
            TokensPrompt(prompt_token_ids=prompt_ids), params, rid):
        t = time.perf_counter()
        n = len(out.outputs[0].token_ids)
        new = n - n_prev
        if new <= 0:
            continue
        if ttft is None:
            ttft = t - t_submit
        else:
            tpot.extend([(t - t_prev) / new] * new)
        t_prev = t
        n_prev = n
    return {"ttft_s": ttft, "tpot_s": tpot, "gen_tokens": n_prev}


async def _run_config(args) -> dict:
    config = args.config
    for k in list(os.environ):
        # V1_LOOP and DRAM* are harness-level A/B toggles (v1 loop vs v2
        # batched; DRAM values-cold tier on/off), not configs: preserve them.
        if (k.startswith("KVCOMP_DYN_") and k != "KVCOMP_DYN_V1_LOOP"
                and not k.startswith("KVCOMP_DYN_DRAM")):
            del os.environ[k]
    os.environ.update(CONFIG_ENVS[config])
    os.environ.setdefault("KVCOMP_DYN_WINDOW_PAGES", str(args.window_pages))
    # collective_rpc with a callable (the peak-memory probes) needs
    # cloudpickle over ZMQ, which 0.24 gates behind this flag.
    os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_longbench_vllm import ensure_plugin
    ensure_plugin(backend="v1")

    import vllm
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    lens = [int(x) for x in args.lens.split(",")]
    max_model_len = max(lens) + args.max_tokens + 64

    # vLLM KV-cache usage via a custom stat logger (interface is not stable;
    # degrade gracefully).
    kv_peak = {"usage": 0.0}
    stat_loggers = None
    try:
        from vllm.v1.metrics.loggers import StatLoggerBase

        class _KVUsage(StatLoggerBase):
            def __init__(self, vllm_config, engine_index: int = 0):
                pass

            def record(self, scheduler_stats, iteration_stats,
                       mm_cache_stats=None, engine_idx: int = 0):
                if scheduler_stats is not None:
                    kv_peak["usage"] = max(kv_peak["usage"],
                                           scheduler_stats.kv_cache_usage)

            def log_engine_initialized(self):
                pass

        stat_loggers = [lambda cfg, idx=0: _KVUsage(cfg, idx)]
    except Exception as e:
        print(f"[bench] kv-usage logger unavailable: {e}", flush=True)

    engine_kwargs = dict(
        model=args.model,
        gpu_memory_utilization=0.85,
        max_model_len=max_model_len,
        max_num_seqs=args.max_num_seqs,
        block_size=args.block_size,
        enforce_eager=args.enforce_eager,
        enable_prefix_caching=False,
        disable_log_stats=False,
    )
    if args.num_gpu_blocks_override:
        engine_kwargs["num_gpu_blocks_override"] = args.num_gpu_blocks_override
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**engine_kwargs),
                                       stat_loggers=stat_loggers)

    prompts = _make_prompts(args.seed, lens, args.n_per_len)
    warmup = _make_prompts(args.seed + 1, lens, 1)

    # --- warmup (excluded): one request per length ---------------------
    for L in lens:
        await _stream_one(engine, warmup[L][0], args.warmup_tokens,
                          f"warmup-{config}-{L}")
    try:
        await engine.collective_rpc(_worker_reset_peak_mem)
    except Exception as e:
        print(f"[bench] reset_peak_mem rpc failed: {e}", flush=True)

    # --- measured waves: N requests per length, submitted at once ------
    per_len: dict[str, dict] = {}
    t_total0 = time.perf_counter()
    total_gen = 0
    for L in lens:
        t0 = time.perf_counter()
        recs = await asyncio.gather(*[
            _stream_one(engine, ids, args.max_tokens, f"{config}-{L}-{i}")
            for i, ids in enumerate(prompts[L])])
        wall = time.perf_counter() - t0
        gen = sum(r["gen_tokens"] for r in recs)
        total_gen += gen
        tpot_all = [x for r in recs for x in r["tpot_s"]]
        per_len[str(L)] = {
            "n_requests": len(recs),
            "wall_s": wall,
            "gen_tokens": gen,
            "gen_tokens_per_s": gen / wall,
            "ttft_s": _summ([r["ttft_s"] for r in recs]),
            "tpot_ms": _summ([x * 1e3 for x in tpot_all]),
        }
    total_wall = time.perf_counter() - t_total0

    peak_mem = None
    try:
        peak_mem = await engine.collective_rpc(_worker_peak_mem)
    except Exception as e:
        print(f"[bench] peak_mem rpc failed: {e}", flush=True)

    num_blocks = None
    try:
        num_blocks = engine.vllm_config.cache_config.num_gpu_blocks
    except Exception:
        pass
    kv = {
        "kv_cache_usage_peak_frac": kv_peak["usage"] or None,
        "num_gpu_blocks": num_blocks,
        "kv_blocks_peak": (round(kv_peak["usage"] * num_blocks)
                           if (kv_peak["usage"] and num_blocks) else None),
        "block_size": args.block_size,
    }
    result = {
        "config": config,
        "engine": {"vllm": vllm.__version__, **engine_kwargs},
        "dyn_env": {k: v for k, v in os.environ.items()
                    if k.startswith("KVCOMP_DYN_")},
        "n_per_len": args.n_per_len,
        "max_tokens": args.max_tokens,
        "per_len": per_len,
        "total": {"wall_s": total_wall, "gen_tokens": total_gen,
                  "gen_tokens_per_s": total_gen / total_wall},
        "memory": {"max_memory_allocated_bytes": peak_mem,
                   "max_memory_allocated_gib":
                       [round(x / 2**30, 3) for x in peak_mem]
                       if peak_mem else None},
        "kv_cache": kv,
    }
    engine.shutdown()
    return result


def _print_table(results: list[dict]) -> None:
    hdr = (f"{'config':<12} {'len':>6} {'TTFT ms':>9} {'TPOT mean':>10} "
           f"{'TPOT p50':>9} {'TPOT p99':>9} {'tok/s':>8} "
           f"{'peakGiB':>8} {'kv%':>6}")
    print("\n" + hdr)
    print("-" * len(hdr))
    for res in results:
        mem = res["memory"]["max_memory_allocated_gib"]
        mem = mem[0] if mem else float("nan")
        kvf = res["kv_cache"]["kv_cache_usage_peak_frac"]
        kvs = f"{kvf * 100:.1f}" if kvf else "-"
        for L, d in res["per_len"].items():
            print(f"{res['config']:<12} {L:>6} "
                  f"{(d['ttft_s']['mean'] or 0) * 1e3:>9.1f} "
                  f"{d['tpot_ms']['mean'] or 0:>10.2f} "
                  f"{d['tpot_ms']['p50'] or 0:>9.2f} "
                  f"{d['tpot_ms']['p99'] or 0:>9.2f} "
                  f"{d['gen_tokens_per_s']:>8.1f} "
                  f"{mem:>8.3f} {kvs:>6}")
    print()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=sorted(CONFIG_ENVS),
                    help="run ONE config in this process (child mode)")
    ap.add_argument("--configs", default="fullkv,dyn-topp95,dyn-fix10",
                    help="comma list; each runs in a fresh subprocess")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--lens", default="8192,16384,32768")
    ap.add_argument("--n-per-len", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--warmup-tokens", type=int, default=32)
    ap.add_argument("--max-num-seqs", type=int, default=4)
    ap.add_argument("--block-size", type=int, default=32)
    ap.add_argument("--num-gpu-blocks-override", type=int, default=0,
                    help="bound the engine block pool (0 = engine decides); "
                         "use with KVCOMP_DYN_DRAM=1 to bound the pinned "
                         "pool, and for apples-to-apples KV accounting")
    ap.add_argument("--window-pages", type=int, default=16)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json-out", default="",
                    help="child mode: where to dump this config's JSON")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.config:  # child: one engine, one config
        res = asyncio.run(_run_config(args))
        out = Path(args.json_out) if args.json_out else (
            OUT_DIR / f"bench_{args.config}_{args.lens.replace(',', '-')}.json")
        out.write_text(json.dumps(res, indent=2))
        _print_table([res])
        print(f"[bench] {args.config} -> {out}", flush=True)
        return

    # parent: fan out one subprocess per config (env-clean, same args)
    results = []
    ts = time.strftime("%Y%m%d-%H%M%S")
    for config in args.configs.split(","):
        config = config.strip()
        assert config in CONFIG_ENVS, config
        out = OUT_DIR / f"bench_{ts}_{config}.json"
        cmd = [sys.executable, str(Path(__file__).resolve()),
               "--config", config, "--json-out", str(out),
               "--model", args.model, "--lens", args.lens,
               "--n-per-len", str(args.n_per_len),
               "--max-tokens", str(args.max_tokens),
               "--warmup-tokens", str(args.warmup_tokens),
               "--max-num-seqs", str(args.max_num_seqs),
               "--block-size", str(args.block_size),
               "--num-gpu-blocks-override", str(args.num_gpu_blocks_override),
               "--window-pages", str(args.window_pages),
               "--seed", str(args.seed)]
        if args.enforce_eager:
            cmd.append("--enforce-eager")
        print(f"[bench] === {config} ===", flush=True)
        subprocess.run(cmd, check=True)
        results.append(json.loads(out.read_text()))

    summary = OUT_DIR / f"bench_{ts}_summary.json"
    summary.write_text(json.dumps(results, indent=2))
    _print_table(results)
    print(f"[bench] summary -> {summary}", flush=True)


if __name__ == "__main__":
    main()
