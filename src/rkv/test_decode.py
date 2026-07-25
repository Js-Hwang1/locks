"""CPU sanity for the R-KV paged decode: (a) large budget (no compaction) ==
full attention; (b) small budget keeps cache <= budget+buffer and stays finite.
Run: python src/rkv/test_decode.py
"""
from __future__ import annotations

import math
import types

import torch

from rkv.config import RKVConfig
from rkv.decode import RKVSeqState, rkv_sparse_decode


def _paged(k, v, bs):
    n_kv, S, d = k.shape
    nb = (S + bs - 1) // bs + 4
    kc = torch.zeros(nb, bs, n_kv, d); vc = torch.zeros(nb, bs, n_kv, d)
    for t in range(S):
        kc[t // bs, t % bs] = k[:, t]; vc[t // bs, t % bs] = v[:, t]
    return torch.stack([kc, vc], 1), torch.arange(nb).view(1, nb)


def _full_attn(q, k, v, groups):
    n_kv, S, d = k.shape
    kv = torch.arange(q.shape[0]) // groups
    lg = torch.einsum("hd,hsd->hs", q.float(), k.float()[kv]) / math.sqrt(d)
    return torch.einsum("hs,hsd->hd", lg.softmax(-1), v.float()[kv])


def main():
    torch.manual_seed(0)
    n_kv, groups, d, bs = 2, 4, 64, 16
    H = n_kv * groups

    # (a) budget huge -> never compacts -> must equal full attention, every step
    cfg = RKVConfig(budget=100000, buffer=64, window_size=8)
    state = {}
    Kbuf = torch.randn(n_kv, 40, d); Vbuf = torch.randn(n_kv, 40, d)
    worst = 0.0
    for step in range(6):
        S = 34 + step                       # growing context
        k = Kbuf[:, :S]; v = Vbuf[:, :S]
        kv_cache, bt = _paged(k, v, bs)
        q = torch.randn(H, d)
        out = torch.zeros(1, H, d)
        m = types.SimpleNamespace(seq_lens=torch.tensor([S]), block_table=bt)
        rkv_sparse_decode(state, q.view(1, H, d), kv_cache, m, out, 1/math.sqrt(d), cfg)
        ref = _full_attn(q, k, v, groups)
        worst = max(worst, (out[0] - ref).abs().max().item())
    assert worst < 1e-4, f"(a) large-budget != full attention: {worst}"
    print(f"(a) large-budget == full attention over 6 steps: max|d|={worst:.2e}")

    # (b) small budget -> kept clamped to <= budget+buffer; output finite
    cfg = RKVConfig(budget=32, buffer=16, window_size=8, kernel_size=7)
    state = {}
    S0 = 200
    Kbuf = torch.randn(n_kv, S0 + 40, d); Vbuf = torch.randn(n_kv, S0 + 40, d)
    maxkept = 0
    for step in range(40):
        S = S0 + step
        k = Kbuf[:, :S]; v = Vbuf[:, :S]
        kv_cache, bt = _paged(k, v, bs)
        q = torch.randn(H, d)
        out = torch.zeros(1, H, d)
        m = types.SimpleNamespace(seq_lens=torch.tensor([S]), block_table=bt)
        rkv_sparse_decode(state, q.view(1, H, d), kv_cache, m, out, 1/math.sqrt(d), cfg)
        kept = next(iter(state.values())).kept.shape[1]
        maxkept = max(maxkept, kept)
        assert kept <= cfg.budget + cfg.buffer, f"kept {kept} > region"
        assert torch.isfinite(out).all(), "non-finite output"
    print(f"(b) small-budget kept<=region over 40 steps: maxkept={maxkept} "
          f"(region={cfg.budget + cfg.buffer}); output finite")
    print("R-KV decode sanity OK")


if __name__ == "__main__":
    main()
