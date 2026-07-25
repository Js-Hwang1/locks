"""MLA page selection -- the single entry the LOCKS MLA backend forwards to.

MLA (DeepSeek V2/V3/V3.2) keeps ONE latent KV head; the page score is a
max-union over ALL query heads of the exact logit
``(q_c . C8 + q_rope . k_rope) * scale`` over a LOCAL rank-``rank`` summary of the
page's latent block (``mla_score_torch`` / ``mla_score_triton``). This mirrors the
GQA ``select_pages`` adapter (score -> top-b keep mask) but on the latent cache.
"""
from __future__ import annotations

import torch

from .mla_score_torch import mla_page_score_ref, topb_middle

try:  # the Triton kernel imports triton at module load; keep import-safe
    from .mla_score_triton import mla_page_score_triton
except Exception:  # pragma: no cover
    mla_page_score_triton = None

NEG = float("-inf")


def build_page_summary(kv_c, n_cache, page, rank):
    """Rank-``rank`` local reconstruction ``C8 [n_cache, page, Lkv]`` of the
    prompt's latent block (per-page truncated SVD). ``n_cache`` = the number of
    FULL prompt pages; generated/partial pages are scored as the recent window."""
    Lkv = kv_c.shape[1]
    if n_cache <= 0:
        return kv_c.new_zeros(0, page, Lkv)
    blk = kv_c[:n_cache * page].view(n_cache, page, Lkv)
    U, S, Vh = torch.linalg.svd(blk, full_matrices=False)
    r = min(rank, S.shape[-1])
    return (U[:, :, :r] * S[:, None, :r]) @ Vh[:, :r, :]


def mla_page_score(q_c, q_rope, C8, k_rope, valid, scale, use_triton=False):
    """Per-page LOCKS score over the cached pages. Torch ref by default (the
    eager decode is already O(L); the fused Triton kernel is the latency path
    and is gated ranking-identical to the ref)."""
    if use_triton and mla_page_score_triton is not None:
        return mla_page_score_triton(q_c, q_rope, C8, k_rope, valid, scale)
    return mla_page_score_ref(q_c, q_rope, C8, k_rope, valid, scale)


def mla_select_pages(q_c, q_rope, C8, k_rope, valid, scale, n_pages,
                     budget_pages, n_sink, n_recent, use_triton=False):
    """Return keep bool[n_pages]. Cached prompt pages are scored via the local
    summary; uncached (recent/generated) pages get -inf and are kept by the
    recent-window force in ``topb_middle``."""
    n_cache = C8.shape[0]
    page_score = q_c.new_full((n_pages,), NEG)
    if n_cache > 0:
        page_score[:n_cache] = mla_page_score(
            q_c, q_rope, C8, k_rope, valid, scale, use_triton=use_triton)
    return topb_middle(page_score, budget_pages, n_sink, n_recent)
