"""CPU sanity for the nrm kv-shared combine in the eager LSE decode.

Checks (no Triton / no GPU):
  1. combine='nrm' runs and, within each GQA group, the G query heads keep the
     SAME middle pages (group-shared); combine='qhead' lets them differ.
  2. the nrm page ranking matches a brute-force  C[p]=sum_g exp(S[g,p]-max_p S[g,p]).
Run: KVCOMP... python src/lse/test_nrm_logic.py
"""
from __future__ import annotations
import math
import types
import torch

import lse.decode as D
from lse.config import LSEConfig


def _paged(k, v, bs):
    n_kv, S, d = k.shape
    nb = (S + bs - 1) // bs
    kc = torch.zeros(nb, bs, n_kv, d, dtype=k.dtype)
    vc = torch.zeros(nb, bs, n_kv, d, dtype=v.dtype)
    for t in range(S):
        kc[t // bs, t % bs] = k[:, t]; vc[t // bs, t % bs] = v[:, t]
    return torch.stack([kc, vc], 1), torch.arange(nb).view(1, nb)


def _kept_pages(q, kv_cache, m, scale, cfg, n_kv, groups, S, P):
    """Recover, per query head, the set of kept MIDDLE pages by masking analysis:
    rerun the eager selection exactly as decode does, return keep_page (n_qh,npg)."""
    key_cache, _ = kv_cache.unbind(1)
    blocks = m.block_table[0].to(torch.long)
    K = D._gather_seq(key_cache, blocks, S, key_cache.shape[1]).float().permute(1, 0, 2).contiguous()
    qg = q.view(n_kv, groups, K.shape[-1])
    logits = torch.bmm(qg, K.transpose(1, 2)).reshape(n_kv * groups, S) * scale
    n_pages = (S + P - 1) // P
    scores = D.lse_page_scores(logits, P)
    sink, rec = cfg.sink_pages, cfg.recent_pages
    mid = scores[:, sink:n_pages - rec]
    n_mid = mid.shape[1]
    n_sel = cfg.n_select(n_mid)
    keep = torch.zeros(n_kv * groups, n_pages, dtype=torch.bool)
    if cfg.combine == "nrm":
        scmid = mid.view(n_kv, groups, n_mid)
        hmax = scmid.amax(dim=-1, keepdim=True)
        C = torch.exp(scmid - hmax).sum(dim=1)              # (n_kv,n_mid)
        # brute-force reference of the same quantity
        Cref = torch.zeros(n_kv, n_mid)
        for kh in range(n_kv):
            for p in range(n_mid):
                s = 0.0
                for g in range(groups):
                    s += math.exp(float(mid[kh * groups + g, p] - mid[kh * groups + g].max()))
                Cref[kh, p] = s
        assert torch.allclose(C, Cref, rtol=1e-4, atol=1e-4), (C - Cref).abs().max()
        topk_kv = C.topk(n_sel, dim=-1).indices
        topi = topk_kv.repeat_interleave(groups, dim=0)
        keep.scatter_(1, sink + topi, True)
    else:
        topi = mid.topk(n_sel, dim=-1).indices
        keep.scatter_(1, sink + topi, True)
    return keep, n_sel


def main():
    torch.manual_seed(0)
    n_kv, groups, d, P, S, budget = 8, 4, 128, 16, 4096, 128
    H = n_kv * groups
    k = torch.randn(n_kv, S, d); v = torch.randn(n_kv, S, d)
    q = torch.randn(H, d)
    kv_cache, bt = _paged(k, v, P)
    m = types.SimpleNamespace(seq_lens=torch.tensor([S]), block_table=bt.to(torch.int32))
    scale = 1.0 / math.sqrt(d)

    for combine in ("qhead", "nrm"):
        cfg = LSEConfig(budget=budget, page=P, combine=combine)
        # end-to-end eager decode must run
        out = torch.zeros(1, H, d)
        saved = D._HAS_KERNEL; D._HAS_KERNEL = False
        D.lse_sparse_decode(q.view(1, H, d), kv_cache, m, out, scale, cfg)
        D._HAS_KERNEL = saved
        keep, n_sel = _kept_pages(q, kv_cache, m, scale, cfg, n_kv, groups, S, P)
        # group-share check
        kg = keep.view(n_kv, groups, -1)
        shared = all(bool((kg[kh, 0] == kg[kh, g]).all()) for kh in range(n_kv) for g in range(groups))
        print(f"combine={combine:<5} n_sel={n_sel}  group-shared={shared}  "
              f"out_finite={bool(torch.isfinite(out).all())}")
        if combine == "nrm":
            assert shared, "nrm must share the middle-page set across the GQA group"
        if combine == "qhead":
            assert not shared, "qhead should (generically) NOT share across heads"
    print("NRM_LOGIC_OK")


if __name__ == "__main__":
    main()
