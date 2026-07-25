"""ParisKV decode-time selection in pure torch (per KV-head, re-selected every step).

Faithful to the ACTIVE fused path in baselines/ParisKV/cache_hub/polar_cache.py:
  collision_based_topk_batch -> get_cache_cnt_fused (6-tier weighted collision,
  collision_fused/collision.cu) -> _coarse_filter_truncate (radix top-k by count)
  -> get_candidate_cache_with_rabitq_rerank (4-bit RaBitQ approx inner product,
  rerank.cu) -> torch.topk(final_topk).

The 6-tier collision is reproduced from the prefix-sum + per-tier-threshold logic
of convert_to_bits/update_cache_cnt_kernel: a cluster's vote = number of tiers
whose cumulative key-count threshold exceeds the count of keys ranked (by q.c)
strictly before it; a key's collision count = sum over subspaces of its cluster's
vote (range [0, 6*B]=[0,96]). The RaBitQ estimator is the rerank.cu formula,
byte-identical to rerank.py::rerank_rabitq_ref's torch reduction. See test_parity.py.
"""
from __future__ import annotations

import math

import torch

from .encode import B, M, unpack_4bit

TIER_RATIOS = (0.05, 0.15, 0.30, 0.50, 0.75, 1.0)


def adaptive_ratios(retrieval_len: int) -> tuple[float, float]:
    """(candidate_ratio, collision_ratio) length-adaptive table, EXACTLY
    polar_cache._get_adaptive_ratios (lines 1113-1124)."""
    if retrieval_len < 5000:
        return 0.5, 0.5
    if retrieval_len < 10000:
        return 0.25, 0.3
    if retrieval_len < 30000:
        return 0.2, 0.25
    if retrieval_len < 100000:
        return 0.1, 0.2
    return 0.1, 0.2


@torch.no_grad()
def collision_counts(q_blocks: torch.Tensor, v_omega: torch.Tensor,
                     codebook: torch.Tensor, counts: torch.Tensor,
                     kv_len: int, collision_ratio: float) -> torch.Tensor:
    """6-tier weighted collision count per key.

    q_blocks [n_kv, B, m]; v_omega [256, m]; codebook [n_kv, B, L] uint8;
    counts (cluster_key_counts) [n_kv, B, 256] int32. Returns [n_kv, L] int32.
    """
    scores = torch.matmul(q_blocks, v_omega.t())                       # [n_kv, B, 256]
    order = scores.argsort(dim=-1, descending=True)                    # cluster id at each rank
    counts_sorted = torch.gather(counts.to(torch.int64), -1, order)    # counts in rank order
    before = torch.cumsum(counts_sorted, dim=-1) - counts_sorted       # keys ranked before (excl.)

    tier_counts = [int(math.ceil(kv_len * collision_ratio * r)) for r in TIER_RATIOS]
    vote_rank = torch.zeros_like(before)                               # [n_kv, B, 256]
    for tc in tier_counts:
        vote_rank += (before < tc).to(torch.int64)
    # scatter vote (indexed by rank) back to cluster-id order
    vote_by_cluster = torch.empty_like(vote_rank)
    vote_by_cluster.scatter_(-1, order, vote_rank)                     # [n_kv, B, 256]

    per_sub = torch.gather(vote_by_cluster, -1, codebook.to(torch.int64))  # [n_kv, B, L]
    return per_sub.sum(dim=1).to(torch.int32)                          # [n_kv, L]


@torch.no_grad()
def rabitq_rerank(coarse_idx: torch.Tensor, q_blocks: torch.Tensor, q_norm: torch.Tensor,
                  weight: torch.Tensor, code4: torch.Tensor,
                  centers: torch.Tensor) -> torch.Tensor:
    """4-bit RaBitQ approximate inner-product score for the coarse candidates.

    coarse_idx [n_kv, cand] (int64, positions into L); q_blocks [n_kv, B, m];
    q_norm [n_kv]; weight [n_kv, B, L] (any dtype); code4 [n_kv, B, L, m//2] uint8;
    centers [8]. Returns approx_scores [n_kv, cand] fp32. Byte-identical reduction
    to rerank.py::rerank_rabitq_ref (and the rerank.cu formula, in fp32)."""
    nkv, cand = coarse_idx.shape
    idx_w = coarse_idx.unsqueeze(1).expand(nkv, B, cand)               # [n_kv, B, cand]
    cand_weight = torch.gather(weight.to(torch.float32), 2, idx_w)     # [n_kv, B, cand]
    idx_c = coarse_idx.unsqueeze(1).unsqueeze(-1).expand(nkv, B, cand, code4.shape[-1])
    cand4 = torch.gather(code4, 2, idx_c)                              # [n_kv, B, cand, m//2]

    s_sign, t_codes = unpack_4bit(cand4, m=M)                          # [n_kv, B, cand, m]
    v4b = centers[t_codes] * s_sign.to(torch.float32)                 # [n_kv, B, cand, m]
    per_block = (q_blocks.unsqueeze(2) * v4b).sum(dim=-1)             # [n_kv, B, cand]
    cosine = (per_block * cand_weight).sum(dim=1)                     # [n_kv, cand]
    return cosine * q_norm.unsqueeze(-1)                             # [n_kv, cand]


@torch.no_grad()
def select(q_blocks: torch.Tensor, q_norm: torch.Tensor, v_omega: torch.Tensor,
           codebook: torch.Tensor, weight: torch.Tensor, code4: torch.Tensor,
           counts: torch.Tensor, centers: torch.Tensor, final_topk: int) -> torch.Tensor:
    """Full ParisKV per-kv-head selection. Returns selected positions [n_kv, k]
    (int64, in [0, L)) -- the retrieval-zone-relative top-k indices."""
    n_kv, _, kv_len = codebook.shape
    cand_ratio, coll_ratio = adaptive_ratios(kv_len)

    cache_cnt = collision_counts(q_blocks, v_omega, codebook, counts, kv_len, coll_ratio)

    cand_len = max(1, int(math.ceil(kv_len * cand_ratio)))
    cand_len = min(cand_len, kv_len)
    _, coarse_idx = torch.topk(cache_cnt, k=cand_len, dim=-1)          # [n_kv, cand]

    k = min(final_topk, cand_len)
    if cand_len <= k:                                                  # no rerank needed
        return coarse_idx[:, :k].to(torch.int64)

    approx = rabitq_rerank(coarse_idx.to(torch.int64), q_blocks, q_norm,
                           weight, code4, centers)
    _, rr = torch.topk(approx, k=k, dim=-1)                            # [n_kv, k]
    return torch.gather(coarse_idx.to(torch.int64), 1, rr)            # [n_kv, k]
