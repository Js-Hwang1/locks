"""Correctness + microbenchmark for the dynamic block-sparse KV kernels.

Correctness: each Triton kernel vs its fp32 PyTorch reference on random bf16
data (GQA shapes of qwen3-4B: H=32, KV=8, d=128, B=32).

Benchmark: T = 51,200 context; budgets 10% / 5% / 1% of blocks; measures the
full per-step per-layer pipeline (envelope -> shortlist -> exact rescore ->
topk -> sparse attention with remainder slot) vs dense flash-attn decode.

Run: scripts/container_exec.sh python vllm/test_kernels.py
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kernels import (block_rescore_exact, block_rescore_exact_ref,
                     block_score_envelope, block_score_envelope_ref,
                     sparse_paged_decode, sparse_paged_decode_ref)

H, KV, D, B = 32, 8, 128, 32
DEV = "cuda"


def check(name, a, b, tol):
    err = (a.float() - b.float()).abs().max().item()
    ok = "OK " if err < tol else "FAIL"
    print(f"[{ok}] {name}: max_abs_err={err:.2e} (tol {tol})")
    return err < tol


def correctness():
    torch.manual_seed(0)
    T, S, nb = 4096, 96, 4096 // B
    q = torch.randn(H, D, device=DEV, dtype=torch.bfloat16) * 0.7
    K = torch.randn(KV, T, D, device=DEV, dtype=torch.bfloat16) * 0.7
    V = torch.randn(KV, T, D, device=DEV, dtype=torch.bfloat16)
    Ks = torch.randn(KV, S, D, device=DEV, dtype=torch.bfloat16) * 0.7
    Vs = torch.randn(KV, S, D, device=DEV, dtype=torch.bfloat16)
    Kb = K.view(KV, nb, B, D)
    lo, hi = Kb.min(2).values.contiguous(), Kb.max(2).values.contiguous()

    s1 = block_score_envelope(q, lo, hi)
    s1r = block_score_envelope_ref(q, lo, hi)
    ok = check("block_score_envelope", s1, s1r, 5e-2)

    cand = s1.topk(64, dim=-1).indices
    s2 = block_rescore_exact(q, K, cand, B)
    s2r = block_rescore_exact_ref(q, K, cand, B)
    ok &= check("block_rescore_exact", s2, s2r, 5e-2)

    table = torch.stack([s2r[h * (H // KV)].topk(13).indices for h in range(KV)]).int()
    brem = torch.randn(KV, device=DEV).abs() + 2.0
    vrem = torch.randn(KV, D, device=DEV) * 0.3
    o = sparse_paged_decode(q, K, V, Ks, Vs, table, beta_rem=brem, v_rem=vrem)
    orf = sparse_paged_decode_ref(q, K, V, Ks, Vs, table, beta_rem=brem, v_rem=vrem)
    ok &= check("sparse_paged_decode(+rem)", o, orf, 5e-2)
    o2 = sparse_paged_decode(q, K, V, Ks, Vs, table)
    o2r = sparse_paged_decode_ref(q, K, V, Ks, Vs, table)
    ok &= check("sparse_paged_decode", o2, o2r, 5e-2)
    return ok


def bench():
    try:
        from flash_attn import flash_attn_func
    except Exception:
        flash_attn_func = None
    T, S = 51200, 128
    nb = T // B
    q = torch.randn(H, D, device=DEV, dtype=torch.bfloat16) * 0.7
    K = torch.randn(KV, T, D, device=DEV, dtype=torch.bfloat16) * 0.7
    V = torch.randn(KV, T, D, device=DEV, dtype=torch.bfloat16)
    Ks = torch.randn(KV, S, D, device=DEV, dtype=torch.bfloat16) * 0.7
    Vs = torch.randn(KV, S, D, device=DEV, dtype=torch.bfloat16)
    Kb = K.view(KV, nb, B, D)
    lo, hi = Kb.min(2).values.contiguous(), Kb.max(2).values.contiguous()
    brem = torch.ones(KV, device=DEV) * 3.0
    vrem = torch.randn(KV, D, device=DEV) * 0.3

    def step(budget, mult=4):
        b = max(1, math.ceil(budget * nb))
        s1 = block_score_envelope(q, lo, hi)
        cand = s1.topk(min(nb, mult * b), dim=-1).indices
        s2 = block_rescore_exact(q, K, cand, B)
        best = s2.topk(b, dim=-1).indices
        blocks = cand.gather(1, best)                       # (H, b) -> per-KV union
        table = blocks.view(KV, -1, b)[:, 0].contiguous().int()
        return sparse_paged_decode(q, K, V, Ks, Vs, table, beta_rem=brem, v_rem=vrem)

    for budget in (0.10, 0.05, 0.01):
        step(budget)  # warmup + compile
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            step(budget)
        torch.cuda.synchronize()
        us = (time.perf_counter() - t0) / 20 * 1e6
        print(f"budget {budget:.2f}: full pipeline {us:8.1f} us/layer/step "
              f"-> x36 layers = {us * 36 / 1000:6.2f} ms/step")

    if flash_attn_func is not None:
        qf = q.view(1, 1, H, D)
        kf = K.permute(1, 0, 2).unsqueeze(0)                # (1, T, KV, d)
        vf = V.permute(1, 0, 2).unsqueeze(0)
        flash_attn_func(qf, kf, vf, causal=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            flash_attn_func(qf, kf, vf, causal=False)
        torch.cuda.synchronize()
        us = (time.perf_counter() - t0) / 20 * 1e6
        print(f"dense flash decode reference: {us:8.1f} us/layer/step "
              f"-> x36 layers = {us * 36 / 1000:6.2f} ms/step")


if __name__ == "__main__":
    ok = correctness()
    print()
    bench()
    sys.exit(0 if ok else 1)
