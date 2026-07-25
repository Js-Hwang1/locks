"""Decode-latency probe: per-call latency of the BATCHED fused decode vs the
eager path at the real MNS=16 regime (R=16 rows, S=16384, budget=512). This is
the per-layer sparse-attention cost; multiply by n_layers for the per-token add.
GPU. Run: python src/sparse_kernels/probe_decode_speed.py"""
from __future__ import annotations

import math
import types

import torch

import lse.decode as LD
import quest.decode as QD
from lse.config import LSEConfig
from quest.config import QuestConfig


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


def _time(fn, reps=40, warm=8):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
          for _ in range(reps)]
    for a, b in ev:
        a.record(); fn(); b.record()
    torch.cuda.synchronize()
    ts = sorted(a.elapsed_time(b) for a, b in ev)
    return ts[len(ts) // 2]


def main():
    dev = "cuda"; R, S, P = 16, 16384, 16
    n_kv, groups, d = 8, 4, 128; H = n_kv * groups
    budget = 512
    torch.manual_seed(0)
    Ks = [torch.randn(n_kv, S, d, device=dev, dtype=torch.bfloat16) for _ in range(R)]
    Vs = [torch.randn(n_kv, S, d, device=dev, dtype=torch.bfloat16) for _ in range(R)]
    q = torch.randn(R, H, d, device=dev, dtype=torch.bfloat16)
    kv_cache, bt, seq = _paged_multi(Ks, Vs, P)
    scale = 1.0 / math.sqrt(d)
    out = torch.zeros(R, H, d, device=dev, dtype=torch.bfloat16)

    print(f"regime: R={R} S={S} budget={budget} H={H} (per-layer decode-attention call)")
    qcache = QD.QuestEnvelopeCache()                      # PERSISTENT (steady state)
    qcfg = QuestConfig(budget=budget, page=P, min_pages=1, dense_layers=0)
    for name, D, call in [
        ("lse", LD, lambda: LD.lse_sparse_decode(
            q, kv_cache, types.SimpleNamespace(seq_lens=seq, block_table=bt), out, scale,
            LSEConfig(budget=budget, page=P))),
        ("quest", QD, lambda: QD.quest_sparse_decode(
            qcache, q, kv_cache, bt, seq, out, scale, qcfg)),
    ]:
        sv = D._HAS_KERNEL
        D._HAS_KERNEL = True;  tf = _time(call)
        D._HAS_KERNEL = False; te = _time(call)
        D._HAS_KERNEL = sv
        print(f"  {name:6s}: batched-fused {tf:7.3f} ms | eager {te:8.3f} ms | "
              f"speedup {te / tf:5.2f}x")


if __name__ == "__main__":
    main()
