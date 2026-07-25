"""Batched (R>1) parity for the TOKEN kernel: sparse_qh_token_decode_batched (one
launch, per-row block tables + per-row token counts) == eager per-row gather+
softmax. GPU. Run: python src/sparse_kernels/test_token_batched.py"""
from __future__ import annotations

import math

import torch

from sparse_kernels.qh_decode import sparse_qh_token_decode_batched


def _paged_multi(Ks, Vs, P):
    R = len(Ks); n_kv, _, d = Ks[0].shape
    dev = Ks[0].device
    npages = [(K.shape[1] + P - 1) // P for K in Ks]
    nb = sum(npages); maxb = max(npages)
    kc = torch.zeros(nb, P, n_kv, d, device=dev, dtype=Ks[0].dtype)
    vc = torch.zeros(nb, P, n_kv, d, device=dev, dtype=Ks[0].dtype)
    bt = torch.zeros(R, maxb, device=dev, dtype=torch.int32)
    blk = 0
    for r in range(R):
        S = Ks[r].shape[1]
        for pg in range(npages[r]):
            bt[r, pg] = blk
            lo, hi = pg * P, min(pg * P + P, S)
            kc[blk, :hi - lo] = Ks[r][:, lo:hi].permute(1, 0, 2)
            vc[blk, :hi - lo] = Vs[r][:, lo:hi].permute(1, 0, 2)
            blk += 1
    return kc, vc, bt


def _eager_row(q_h, kc, vc, bt_r, pos, kh, scale, P):
    blk = bt_r[pos // P].to(torch.long); off = pos % P
    K = kc[blk, off, kh].float(); V = vc[blk, off, kh].float()
    s = (q_h.float()[None, :] * K).sum(-1) * scale
    p = torch.softmax(s, dim=-1)
    return (p[:, None] * V).sum(0)


def run(Ss, cnts, n_kv=8, groups=4, d=128, P=16, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"; H = n_kv * groups; R = len(Ss)
    Ks = [torch.randn(n_kv, S, d, device=dev, dtype=torch.bfloat16) for S in Ss]
    Vs = [torch.randn(n_kv, S, d, device=dev, dtype=torch.bfloat16) for S in Ss]
    q = torch.randn(R, H, d, device=dev, dtype=torch.bfloat16)
    kc, vc, bt = _paged_multi(Ks, Vs, P)
    scale = 1.0 / math.sqrt(d)
    cap = max(cnts)
    tok = torch.zeros(R, H, cap, device=dev, dtype=torch.int32)
    tcnt = torch.zeros(R, H, device=dev, dtype=torch.int32)
    for r in range(R):
        c = min(cnts[r], Ss[r])
        for h in range(H):
            tok[r, h, :c] = torch.randperm(Ss[r], device=dev)[:c].to(torch.int32)
        tcnt[r] = c
    out_f = torch.zeros(R, H, d, device=dev, dtype=torch.bfloat16)
    sparse_qh_token_decode_batched(q, kc, vc, bt, tok, tcnt, scale, out_f)
    worst = 0.0
    for r in range(R):
        for h in range(H):
            c = int(tcnt[r, h]); kh = h // groups
            oe = _eager_row(q[r, h], kc, vc, bt[r], tok[r, h, :c].to(torch.long), kh, scale, P)
            worst = max(worst, (out_f[r, h].float() - oe).abs().max().item())
    return worst


def main():
    cases = [([38900, 8000, 300], [1024, 256, 64]),
             ([16000, 4096, 128, 33], [512, 512, 128, 33]),
             ([20000, 20000], [1024, 64])]
    worst = 0.0
    for Ss, cnts in cases:
        e = run(Ss, cnts); worst = max(worst, e)
        print(f"  R={len(Ss)} S={Ss} cnts={cnts} : {e:.2e}")
    print(f"token batched OK (worst {worst:.2e})")
    assert worst < 3e-2, "token batched deviates"


if __name__ == "__main__":
    main()
