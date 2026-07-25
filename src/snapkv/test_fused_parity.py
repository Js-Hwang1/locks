"""Parity: fused snapkv decode (token kernel) == eager snapkv decode (gather+
softmax), same frozen prompt selection. GPU. Run: python src/snapkv/test_fused_parity.py"""
from __future__ import annotations

import math
import types

import torch

import snapkv.decode as D
from snapkv.config import SnapKVConfig


def _paged(k, v, bs):
    n_kv, S, d = k.shape
    nb = (S + bs - 1) // bs
    kc = torch.zeros(nb, bs, n_kv, d, device=k.device, dtype=k.dtype)
    vc = torch.zeros(nb, bs, n_kv, d, device=k.device, dtype=v.dtype)
    for t in range(S):
        kc[t // bs, t % bs] = k[:, t]; vc[t // bs, t % bs] = v[:, t]
    return torch.stack([kc, vc], 1), torch.arange(nb, device=k.device).view(1, nb).to(torch.int32)


def _seeded_state(cfg, q_prompt, n_qh):
    """Fresh state pre-seeded with the trailing-window prompt queries."""
    st = D.SnapKVSeqState(fb1=1)
    W = cfg.window_size
    st.win_q = q_prompt[-W:].transpose(0, 1).contiguous()   # (n_qh, W, d)
    return st


def _run(budget, P, n_kv=8, groups=4, d=128, page=16, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    H = n_kv * groups
    cfg = SnapKVConfig(budget=budget, window_size=32)
    S = P + 1                                            # one decode token
    k = torch.randn(n_kv, S, d, device=dev, dtype=torch.bfloat16)
    v = torch.randn(n_kv, S, d, device=dev, dtype=torch.bfloat16)
    q_prompt = torch.randn(P, H, d, device=dev, dtype=torch.bfloat16)
    q_dec = torch.randn(1, H, d, device=dev, dtype=torch.bfloat16)
    kv_cache, bt = _paged(k, v, page)
    m = types.SimpleNamespace(seq_lens=torch.tensor([S], device=dev), block_table=bt)
    scale = 1.0 / math.sqrt(d)

    outs = {}
    for flag in (True, False):
        saved = D._HAS_KERNEL
        D._HAS_KERNEL = flag
        state = {int(bt[0, 0]): _seeded_state(cfg, q_prompt, H)}
        out = torch.zeros(1, H, d, device=dev, dtype=torch.bfloat16)
        D.snapkv_sparse_decode(state, q_dec, kv_cache, m, out, scale, cfg)
        D._HAS_KERNEL = saved
        outs[flag] = out[0].float()
    return (outs[True] - outs[False]).abs().max().item()


def main():
    worst = 0.0
    for c in [dict(budget=1024, P=8000), dict(budget=256, P=4096),
              dict(budget=64, P=2048), dict(budget=2048, P=20000)]:
        e = _run(**c)
        worst = max(worst, e)
        print(f"  budget={c['budget']:>4} P={c['P']:>5} : max|fused-eager| = {e:.3e}")
    assert worst < 3e-2, f"fused snapkv deviates: {worst}"
    print(f"fused snapkv == eager snapkv OK (worst {worst:.3e})")


if __name__ == "__main__":
    main()
