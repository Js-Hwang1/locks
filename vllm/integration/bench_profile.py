"""Per-kernel decode-step profile for the DynKV backend (K6 companion).

Drives the SYNC V1 engine step loop directly so the profiled window is
EXACTLY N pure-decode steps at a fixed batch size (no prefill pollution, no
streaming client noise): add B requests with L-token random prompts, step
until everyone has a few tokens (warmup, graphs already captured), then
profile N steps with torch.profiler (CUPTI sees kernels inside CUDA-graph
replays) and print:

  * wall/step (CUDA-event timed, separate from the profiler run)
  * top kernels by total CUDA time over the window, with per-step µs
  * Σ kernel time vs wall (the difference = launch gaps + host + sync)

Usage (container env block, one config per run):
  KVCOMP_DYN_TABLE=topp KVCOMP_DYN_TOPP=0.95 KVCOMP_DYN_WINDOW_PAGES=16 \
    python vllm/integration/bench_profile.py --len 32768 --batch 4
  KVCOMP_DYN_DISABLE=1 python ... (fullkv line)
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--len", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup-steps", type=int, default=12)
    ap.add_argument("--block-size", type=int, default=32)
    ap.add_argument("--top", type=int, default=28)
    args = ap.parse_args()

    from run_longbench_vllm import ensure_plugin
    ensure_plugin(backend="v1")

    import torch
    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model, gpu_memory_utilization=0.85,
              max_model_len=args.len + 256 + 64, max_num_seqs=args.batch,
              block_size=args.block_size, enforce_eager=False,
              enable_prefix_caching=False)
    eng = llm.llm_engine

    rng = random.Random(0)
    from vllm.inputs import TokensPrompt
    params = SamplingParams(temperature=0.0, max_tokens=4096,
                            ignore_eos=True)
    for i in range(args.batch):
        ids = [rng.randrange(1000, 149000) for _ in range(args.len)]
        eng.add_request(f"req{i}", TokensPrompt(prompt_token_ids=ids), params)

    # run through prefill + a few decode steps (graphs are pre-captured at
    # engine init; this warms the decode path itself)
    def all_decoding(outs) -> bool:
        return False

    n_out = 0
    while True:
        outs = eng.step()
        done_prefill = all(
            len(o.outputs[0].token_ids) >= 2 for o in outs if o.outputs)
        if outs and done_prefill and len(outs) == args.batch:
            break
    for _ in range(args.warmup_steps):
        eng.step()

    # ---- wall/step via CUDA events around eng.step() ----
    torch.cuda.synchronize()
    walls = []
    for _ in range(args.steps):
        t0 = time.perf_counter()
        eng.step()
        torch.cuda.synchronize()
        walls.append((time.perf_counter() - t0) * 1e3)
    wall = sum(walls) / len(walls)

    # ---- profiled window ----
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 record_shapes=False) as prof:
        for _ in range(args.steps):
            eng.step()
        torch.cuda.synchronize()

    evs = prof.key_averages()
    rows = []
    total_cuda = 0.0
    for e in evs:
        t = e.self_device_time_total     # us over the whole window
        if t and t > 0 and e.key not in ("cudaLaunchKernel",):
            if getattr(e, "device_type", None) is not None:
                pass
            rows.append((t, e.key, e.count))
    # keep only device kernels (heuristic: self device time > 0)
    rows.sort(reverse=True)
    total_cuda = sum(t for t, _, _ in rows)

    dyn_env = {k: v for k, v in os.environ.items()
               if k.startswith(("KVCOMP_DYN_", "KVCOMP_SCREEN",
                                "KVCOMP_MULT", "KVCOMP_KBITS"))}
    print(f"\n== decode-step profile: len={args.len} bs={args.batch} "
          f"steps={args.steps} env={dyn_env} ==")
    print(f"wall/step: {wall:.3f} ms  (min {min(walls):.3f}, "
          f"max {max(walls):.3f})")
    print(f"sum(device kernel time)/step: {total_cuda / args.steps / 1e3:.3f}"
          f" ms -> gaps+host/step ~ "
          f"{wall - total_cuda / args.steps / 1e3:.3f} ms")
    print(f"{'us/step':>9} {'count/step':>11}  kernel")
    print("-" * 100)
    for t, k, c in rows[:args.top]:
        print(f"{t / args.steps:>9.1f} {c / args.steps:>11.1f}  {k[:80]}")


if __name__ == "__main__":
    main()
