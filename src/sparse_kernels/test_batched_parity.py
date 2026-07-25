"""Batched (R>1, mixed sequence lengths) parity: the BATCHED fused decode path
(one kernel launch over all rows) must equal the eager per-row path for lse and
quest. Different seq lengths per row is the case batching must get right. GPU.
Run: python src/sparse_kernels/test_batched_parity.py"""
from __future__ import annotations

import math
import types

import torch

import lse.decode as LD
import quest.decode as QD
from lse.config import LSEConfig
from quest.config import QuestConfig


def _paged_multi(Ks, Vs, P):
    """Ks/Vs: list of (n_kv,S_r,d). -> kv_cache (nb,2,P,n_kv,d), block_table
    (R,maxb) int32 with DISJOINT physical blocks per row, seq_lens (R,)."""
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
    kv_cache = torch.stack([kc, vc], 1)
    seq = torch.tensor([K.shape[1] for K in Ks], device=dev)
    return kv_cache, bt, seq


def _fused_vs_eager(decode_call, D, kv_cache, bt, seq, q, H, d):
    dev = q.device
    outs = {}
    for flag in (True, False):
        saved = D._HAS_KERNEL
        D._HAS_KERNEL = flag
        out = torch.zeros(seq.shape[0], H, d, device=dev, dtype=torch.bfloat16)
        m = types.SimpleNamespace(seq_lens=seq, block_table=bt)
        decode_call(q, kv_cache, m, out)
        D._HAS_KERNEL = saved
        outs[flag] = out.float()
    return (outs[True] - outs[False]).abs().max().item()


def _mk(Ss, n_kv=8, groups=4, d=128, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    H = n_kv * groups
    Ks = [torch.randn(n_kv, S, d, device=dev, dtype=torch.bfloat16) for S in Ss]
    Vs = [torch.randn(n_kv, S, d, device=dev, dtype=torch.bfloat16) for S in Ss]
    q = torch.randn(len(Ss), H, d, device=dev, dtype=torch.bfloat16)
    return Ks, Vs, q, H, d


def run_lse(Ss, budget, P=16):
    Ks, Vs, q, H, d = _mk(Ss)
    kv_cache, bt, seq = _paged_multi(Ks, Vs, P)
    cfg = LSEConfig(budget=budget, page=P)
    scale = 1.0 / math.sqrt(d)
    call = lambda q_, kv, m, out: LD.lse_sparse_decode(q_, kv, m, out, scale, cfg)
    return _fused_vs_eager(call, LD, kv_cache, bt, seq, q, H, d)


def run_quest(Ss, budget, P=16):
    Ks, Vs, q, H, d = _mk(Ss)
    kv_cache, bt, seq = _paged_multi(Ks, Vs, P)
    cfg = QuestConfig(budget=budget, page=P, min_pages=1, dense_layers=0)
    scale = 1.0 / math.sqrt(d)
    call = lambda q_, kv, m, out: QD.quest_sparse_decode(
        QD.QuestEnvelopeCache(), q_, kv, m.block_table, m.seq_lens, out, scale, cfg)
    return _fused_vs_eager(call, QD, kv_cache, bt, seq, q, H, d)


def main():
    cases = [([38900, 8000, 300], 512), ([16000, 4096, 128, 33], 256),
             ([20000, 20000], 1024), ([300, 64], 64), ([5000, 200, 5000], 128)]
    worst_l = worst_q = 0.0
    for Ss, b in cases:
        el = run_lse(Ss, b); worst_l = max(worst_l, el)
        eq = run_quest(Ss, b); worst_q = max(worst_q, eq)
        print(f"  R={len(Ss)} S={Ss} b={b:>4} : lse {el:.2e} | quest {eq:.2e}")
    print(f"lse batched OK (worst {worst_l:.2e}); quest batched OK (worst {worst_q:.2e})")
    assert worst_l < 3e-2 and worst_q < 3e-2, "batched deviates"


if __name__ == "__main__":
    main()
