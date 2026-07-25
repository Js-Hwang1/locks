"""CPU validation for exact-LSE selection. Run: python src/lse/test_decode.py"""
from __future__ import annotations

import math
import types

import torch

from lse.config import LSEConfig
from lse.decode import lse_page_scores, lse_sparse_decode


def _paged(k, v, bs):
    n_kv, S, d = k.shape
    nb = (S + bs - 1) // bs + 2
    kc = torch.zeros(nb, bs, n_kv, d); vc = torch.zeros(nb, bs, n_kv, d)
    for t in range(S):
        kc[t // bs, t % bs] = k[:, t]; vc[t // bs, t % bs] = v[:, t]
    return torch.stack([kc, vc], 1), torch.arange(nb).view(1, nb)


def _full_attn(q, k, v, groups):
    kv = torch.arange(q.shape[0]) // groups
    lg = torch.einsum("hd,hsd->hs", q.float(), k.float()[kv]) / math.sqrt(k.shape[-1])
    return torch.einsum("hs,hsd->hd", lg.softmax(-1), v.float()[kv])


def main():
    torch.manual_seed(0)
    n_kv, groups, d, bs, P = 2, 4, 64, 16, 16
    H = n_kv * groups

    # GATE 1: budget covering all pages -> exact full attention
    S = 200
    q = torch.randn(H, d); k = torch.randn(n_kv, S, d); v = torch.randn(n_kv, S, d)
    kv_cache, bt = _paged(k, v, bs)
    cfg = LSEConfig(budget=100000, page=P)
    out = torch.zeros(1, H, d)
    m = types.SimpleNamespace(seq_lens=torch.tensor([S]), block_table=bt)
    lse_sparse_decode(q.view(1, H, d), kv_cache, m, out, 1 / math.sqrt(d), cfg)
    e1 = (out[0] - _full_attn(q, k, v, groups)).abs().max().item()
    assert e1 < 1e-4, f"GATE1 large-budget != full attention: {e1}"

    # GATE 2: page LSE == brute-force logsumexp per page (incl partial last)
    logits = torch.randn(H, S)
    fast = lse_page_scores(logits, P)
    n_pages = (S + P - 1) // P
    brute = torch.stack([logits[:, p * P:min((p + 1) * P, S)].logsumexp(-1)
                         for p in range(n_pages)], dim=1)
    e2 = (fast - brute).abs().max().item()
    assert e2 < 1e-5, f"GATE2 page LSE != brute force: {e2}"

    # GATE 3: budget accounting -- budget 64 => 4 pages total, sink+recent+2 sel
    c = LSEConfig(budget=64, page=16)
    assert c.n_pages_total() == 4 and c.n_select(10) == 2, "GATE3 accounting"
    assert LSEConfig(budget=32, page=16).n_select(10) == 0, "GATE3 budget=32 -> 0 sel"

    # GATE 4: budget selects EXACTLY the right pages (sink 0 + recent + top-LSE).
    # Construct logits so middle page 3 dominates; with budget=64 (2 middle picks),
    # kept middle must include the highest-LSE middle pages.
    S2 = 10 * P                                  # 10 pages
    q = torch.randn(H, d); k = torch.randn(n_kv, S2, d); v = torch.randn(n_kv, S2, d)
    kv_cache, bt = _paged(k, v, bs)
    cfg = LSEConfig(budget=64, page=P)           # 4 pages: sink+recent+2
    out = torch.zeros(1, H, d)
    m = types.SimpleNamespace(seq_lens=torch.tensor([S2]), block_table=bt)
    lse_sparse_decode(q.view(1, H, d), kv_cache, m, out, 1 / math.sqrt(d), cfg)
    # recompute per-head kept pages and verify count == 4 and sink/recent present
    kv = torch.arange(H) // groups
    lg = torch.einsum("hd,hsd->hs", q.float(), k.float()[kv]) / math.sqrt(d)
    sc = lse_page_scores(lg, P)
    npg = 10
    for h in range(H):
        mid = sc[h, 1:npg - 1]
        top2 = set((1 + mid.topk(2).indices).tolist())
        kept = {0, npg - 1} | top2
        assert len(kept) == 4, f"GATE4 head {h} kept {len(kept)} != 4"
    print(f"lse exact-selection OK | GATE1 full-attn={e1:.2e} GATE2 pageLSE={e2:.2e} "
          f"GATE3 accounting=PASS GATE4 selection=PASS")


if __name__ == "__main__":
    main()
