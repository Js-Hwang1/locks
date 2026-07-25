"""Parity: fused quest decode (Triton kernel) == eager quest decode (gather+SDPA),
same envelope selection. GPU. Run: python src/quest/test_fused_parity.py"""
from __future__ import annotations

import math
import types

import torch

import quest.decode as D
from quest.config import QuestConfig


def _paged(k, v, bs):
    n_kv, S, d = k.shape
    nb = (S + bs - 1) // bs
    kc = torch.zeros(nb, bs, n_kv, d, device=k.device, dtype=k.dtype)
    vc = torch.zeros(nb, bs, n_kv, d, device=k.device, dtype=v.dtype)
    for t in range(S):
        kc[t // bs, t % bs] = k[:, t]; vc[t // bs, t % bs] = v[:, t]
    return torch.stack([kc, vc], 1), torch.arange(nb, device=k.device).view(1, nb).to(torch.int32)


def _run(budget, S, n_kv=8, groups=4, d=128, P=16, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    H = n_kv * groups
    cfg = QuestConfig(budget=budget, page=P, min_pages=1, dense_layers=0)
    k = torch.randn(n_kv, S, d, device=dev, dtype=torch.bfloat16)
    v = torch.randn(n_kv, S, d, device=dev, dtype=torch.bfloat16)
    q = torch.randn(H, d, device=dev, dtype=torch.bfloat16)
    kv_cache, bt = _paged(k, v, P)
    m = types.SimpleNamespace(seq_lens=torch.tensor([S], device=dev), block_table=bt)
    scale = 1.0 / math.sqrt(d)

    out_f = torch.zeros(1, H, d, device=dev, dtype=torch.bfloat16)
    out_e = torch.zeros(1, H, d, device=dev, dtype=torch.bfloat16)
    saved = D._HAS_KERNEL
    D._HAS_KERNEL = True
    D.quest_sparse_decode(D.QuestEnvelopeCache(), q.view(1, H, d), kv_cache,
                          bt, m.seq_lens, out_f, scale, cfg)
    D._HAS_KERNEL = False
    D.quest_sparse_decode(D.QuestEnvelopeCache(), q.view(1, H, d), kv_cache,
                          bt, m.seq_lens, out_e, scale, cfg)
    D._HAS_KERNEL = saved
    return (out_f[0].float() - out_e[0].float()).abs().max().item()


def main():
    worst = 0.0
    for c in [dict(budget=1024, S=38900), dict(budget=256, S=8000),
              dict(budget=64, S=4096), dict(budget=2048, S=20000)]:
        e = _run(**c)
        worst = max(worst, e)
        print(f"  budget={c['budget']:>4} S={c['S']:>5} : max|fused-eager| = {e:.3e}")
    assert worst < 3e-2, f"fused quest deviates: {worst}"
    print(f"fused quest == eager quest OK (worst {worst:.3e})")


if __name__ == "__main__":
    main()
