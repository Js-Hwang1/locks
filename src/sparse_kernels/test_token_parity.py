"""Parity: fused per-q-head TOKEN-indexed sparse attention (arbitrary token
positions, snapkv/rkv) == eager gather+softmax over the same token set. GPU.
Run: python src/sparse_kernels/test_token_parity.py"""
from __future__ import annotations

import math

import torch

from sparse_kernels.qh_decode import sparse_qh_token_decode


def _paged(k, v, bs):
    n_kv, S, d = k.shape
    nb = (S + bs - 1) // bs
    kc = torch.zeros(nb, bs, n_kv, d, device=k.device, dtype=k.dtype)
    vc = torch.zeros(nb, bs, n_kv, d, device=k.device, dtype=v.dtype)
    for t in range(S):
        kc[t // bs, t % bs] = k[:, t]
        vc[t // bs, t % bs] = v[:, t]
    return kc, vc, torch.arange(nb, device=k.device).to(torch.int32)


def _eager(q, kc, vc, bt, tok_table, cnt, scale, P):
    """Reference: per-q-head gather of the kept token positions + masked softmax."""
    H, d = q.shape
    n_kv = kc.shape[2]
    G = H // n_kv
    out = torch.zeros(H, d, device=q.device, dtype=torch.float32)
    for h in range(H):
        kh = h // G
        c = int(cnt[h])
        pos = tok_table[h, :c].to(torch.long)
        blk = bt[pos // P].to(torch.long)
        off = pos % P
        K = kc[blk, off, kh].float()                      # (c, d)
        V = vc[blk, off, kh].float()
        s = (q[h].float()[None, :] * K).sum(-1) * scale   # (c,)
        p = torch.softmax(s, dim=-1)
        out[h] = (p[:, None] * V).sum(0)
    return out


def _run(cnt_val, S, n_kv=8, groups=4, d=128, P=16, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    H = n_kv * groups
    k = torch.randn(n_kv, S, d, device=dev, dtype=torch.bfloat16)
    v = torch.randn(n_kv, S, d, device=dev, dtype=torch.bfloat16)
    q = torch.randn(H, d, device=dev, dtype=torch.bfloat16)
    kc, vc, bt = _paged(k, v, P)
    scale = 1.0 / math.sqrt(d)

    # arbitrary distinct token positions per head (unsorted, scattered)
    c = min(cnt_val, S)
    tok = torch.empty(H, c, device=dev, dtype=torch.int32)
    for h in range(H):
        tok[h] = torch.randperm(S, device=dev)[:c].to(torch.int32)
    cnt = torch.full((H,), c, device=dev, dtype=torch.int32)

    out_f = torch.zeros(H, d, device=dev, dtype=torch.float32)
    sparse_qh_token_decode(q, kc, vc, bt, tok, cnt, scale, out_f)
    out_e = _eager(q, kc, vc, bt, tok, cnt, scale, P)
    return (out_f - out_e).abs().max().item()


def main():
    worst = 0.0
    for c in [dict(cnt_val=1024, S=38900), dict(cnt_val=256, S=8000),
              dict(cnt_val=64, S=4096), dict(cnt_val=2048, S=20000),
              dict(cnt_val=17, S=64)]:
        e = _run(**c)
        worst = max(worst, e)
        print(f"  cnt={c['cnt_val']:>4} S={c['S']:>5} : max|fused-eager| = {e:.3e}")
    assert worst < 3e-2, f"fused token attn deviates: {worst}"
    print(f"fused token attn == eager OK (worst {worst:.3e})")


if __name__ == "__main__":
    main()
