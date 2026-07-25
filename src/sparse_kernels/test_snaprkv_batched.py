"""Batched (R>1, mixed prompt lengths) end-to-end parity for snapkv and rkv:
the batched fused decode (collect kept sets -> pad -> one token-kernel launch)
must equal the eager per-row path. GPU. Run: python src/sparse_kernels/test_snaprkv_batched.py"""
from __future__ import annotations

import math
import types

import torch

import snapkv.decode as SD
import rkv.decode as RD
from snapkv.config import SnapKVConfig
from rkv.config import RKVConfig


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
    return torch.stack([kc, vc], 1), bt, torch.tensor([K.shape[1] for K in Ks], device=dev)


def _run_snap(Ps, budget, n_kv=8, groups=4, d=128, P=16, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"; H = n_kv * groups; R = len(Ps)
    W = 32
    Ss = [p + 1 for p in Ps]                              # one decode token each
    Ks = [torch.randn(n_kv, S, d, device=dev, dtype=torch.bfloat16) for S in Ss]
    Vs = [torch.randn(n_kv, S, d, device=dev, dtype=torch.bfloat16) for S in Ss]
    qprompt = [torch.randn(p, H, d, device=dev, dtype=torch.bfloat16) for p in Ps]
    qdec = torch.randn(R, H, d, device=dev, dtype=torch.bfloat16)
    kv_cache, bt, seq = _paged_multi(Ks, Vs, P)
    cfg = SnapKVConfig(budget=budget, window_size=W)
    scale = 1.0 / math.sqrt(d)
    m = types.SimpleNamespace(seq_lens=seq, block_table=bt)

    def build_state():
        st = {}
        for r in range(R):
            s = SD.SnapKVSeqState(fb1=int(bt[r, 1]) if bt.shape[1] > 1 else -1)
            s.win_q = qprompt[r][-W:].transpose(0, 1).contiguous()
            st[int(bt[r, 0])] = s
        return st

    outs = {}
    for flag in (True, False):
        sv = SD._HAS_KERNEL; SD._HAS_KERNEL = flag
        out = torch.zeros(R, H, d, device=dev, dtype=torch.bfloat16)
        SD.snapkv_sparse_decode(build_state(), qdec, kv_cache, m, out, scale, cfg)
        SD._HAS_KERNEL = sv
        outs[flag] = out.float()
    return (outs[True] - outs[False]).abs().max().item()


def _run_rkv(Ps, budget, n_kv=8, groups=4, d=128, P=16, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"; H = n_kv * groups; R = len(Ps); W = 8
    Ss = [p + 1 for p in Ps]
    Ks = [torch.randn(n_kv, S, d, device=dev, dtype=torch.bfloat16) for S in Ss]
    Vs = [torch.randn(n_kv, S, d, device=dev, dtype=torch.bfloat16) for S in Ss]
    qprompt = [torch.randn(p, H, d, device=dev, dtype=torch.bfloat16) for p in Ps]
    qdec = torch.randn(R, H, d, device=dev, dtype=torch.bfloat16)
    kv_cache, bt, seq = _paged_multi(Ks, Vs, P)
    cfg = RKVConfig(budget=budget, buffer=64, window_size=W)
    scale = 1.0 / math.sqrt(d)
    m = types.SimpleNamespace(seq_lens=seq, block_table=bt)

    def build_state():
        st = {}
        for r in range(R):
            s = RD.RKVSeqState(fb1=int(bt[r, 1]) if bt.shape[1] > 1 else -1)
            w = qprompt[r][-W:].transpose(0, 1).contiguous()
            s.win_q = w; s.win_len = w.shape[1]; s.seeded = True
            st[int(bt[r, 0])] = s
        return st

    outs = {}
    for flag in (True, False):
        sv = RD._HAS_KERNEL; RD._HAS_KERNEL = flag
        out = torch.zeros(R, H, d, device=dev, dtype=torch.bfloat16)
        RD.rkv_sparse_decode(build_state(), qdec, kv_cache, m, out, scale, cfg)
        RD._HAS_KERNEL = sv
        outs[flag] = out.float()
    return (outs[True] - outs[False]).abs().max().item()


def main():
    cases = [([8000, 4096, 300], 512), ([16000, 2048], 256), ([300, 5000, 128, 64], 128)]
    ws = wr = 0.0
    for Ps, b in cases:
        es = _run_snap(Ps, b); ws = max(ws, es)
        er = _run_rkv(Ps, b); wr = max(wr, er)
        print(f"  R={len(Ps)} P={Ps} b={b:>4} : snapkv {es:.2e} | rkv {er:.2e}")
    print(f"snapkv batched OK (worst {ws:.2e}); rkv batched OK (worst {wr:.2e})")
    assert ws < 3e-2 and wr < 3e-2, "snap/rkv batched deviates"


if __name__ == "__main__":
    main()
