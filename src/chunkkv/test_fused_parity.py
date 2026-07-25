"""Parity: fused chunkkv decode (token kernel) == eager chunkkv decode (gather+
softmax), same frozen chunk selection. GPU. Run: python src/chunkkv/test_fused_parity.py"""
from __future__ import annotations

import math
import types

import torch

import chunkkv.decode as D
from chunkkv.config import ChunkKVConfig


def _paged(k, v, bs):
    n_kv, S, d = k.shape
    nb = (S + bs - 1) // bs
    kc = torch.zeros(nb, bs, n_kv, d, device=k.device, dtype=k.dtype)
    vc = torch.zeros(nb, bs, n_kv, d, device=k.device, dtype=v.dtype)
    for t in range(S):
        kc[t // bs, t % bs] = k[:, t]; vc[t // bs, t % bs] = v[:, t]
    return torch.stack([kc, vc], 1), torch.arange(nb, device=k.device).view(1, nb).to(torch.int32)


def _seeded_state(cfg, q_prompt):
    st = D.ChunkKVSeqState(fb1=1)
    st.win_q = q_prompt[-cfg.window_size:].transpose(0, 1).contiguous()  # (n_qh, W, d)
    return st


def _run(budget, P, chunk=20, n_kv=8, groups=4, d=128, page=16, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    H = n_kv * groups
    cfg = ChunkKVConfig(budget=budget, chunk_length=chunk)
    S = P + 1                                            # one decode token
    k = torch.randn(n_kv, S, d, device=dev, dtype=torch.bfloat16)
    v = torch.randn(n_kv, S, d, device=dev, dtype=torch.bfloat16)
    q_prompt = torch.randn(P, H, d, device=dev, dtype=torch.bfloat16)
    q_dec = torch.randn(1, H, d, device=dev, dtype=torch.bfloat16)
    kv_cache, bt = _paged(k, v, page)
    m = types.SimpleNamespace(seq_lens=torch.tensor([S], device=dev), block_table=bt)
    scale = 1.0 / math.sqrt(d)

    outs, kepts = {}, {}
    for flag in (True, False):
        saved = D._HAS_KERNEL
        D._HAS_KERNEL = flag
        state = {int(bt[0, 0]): _seeded_state(cfg, q_prompt)}
        out = torch.zeros(1, H, d, device=dev, dtype=torch.bfloat16)
        D.chunkkv_sparse_decode(state, q_dec, kv_cache, m, out, scale, cfg)
        D._HAS_KERNEL = saved
        outs[flag] = out[0].float()
        kepts[flag] = state[int(bt[0, 0])].kept_prompt
    assert torch.equal(kepts[True], kepts[False]), "kept sets differ"
    return (outs[True] - outs[False]).abs().max().item(), int(kepts[True].numel())


def main():
    worst = 0.0
    for c in [dict(budget=1024, P=8000), dict(budget=256, P=4096),
              dict(budget=64, P=2048), dict(budget=2048, P=20000),
              dict(budget=512, P=8000, chunk=10)]:
        e, kept = _run(**c)
        worst = max(worst, e)
        print(f"  budget={c['budget']:>4} P={c['P']:>5} C={c.get('chunk', 20):>2} "
              f"kept={kept:>4} : max|fused-eager| = {e:.3e}")
    assert worst < 3e-2, f"fused chunkkv deviates: {worst}"
    print(f"fused chunkkv == eager chunkkv OK (worst {worst:.3e})")


if __name__ == "__main__":
    main()
