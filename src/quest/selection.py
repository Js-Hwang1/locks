"""Quest page-selection math core (pure torch; the correctness oracle).

A self-contained, byte-for-byte port of the OFFICIAL Quest evaluation kernel
``baselines/Quest/evaluation/quest_attention.py`` and the verified reference
``packaging/kvpress_quest/quest_press.py`` (build_page_envelope /
quest_page_scores / quest_num_pages / quest_select).  The parity unit test
asserts this module is bitwise-identical to quest_press, so the vLLM backend and
the reference share ONE selection definition.

Envelope score identity (used for the memory-lean exact computation):
  hat_s_{g,p} = sum_d max(q_{g,d} M_{p,d}, q_{g,d} m_{p,d})
             = <relu(q_g), M_p> + <min(q_g,0), m_p>,
  M_p / m_p = per-page channel max / min over the page's POST-RoPE keys.  This
  equals the official sign-trick |q|.chunkmax(sign(q).k).  It is NOT scaled by
  sqrt(d) (ranking-invariant; the official repo scales only the real attn
  weights).

Nothing here imports from src/locks; Quest is fully independent.
"""
from __future__ import annotations

from typing import Optional

import torch


def build_page_envelope(keys: torch.Tensor, page_size: int):
    """Per-page channel-wise min/max KEY envelope.

    keys : (N, L, d) post-RoPE keys (N = flattened units).  A partial final page
    reduces over only its real tokens (pad with -inf for max / +inf for min so
    padding never wins the extreme), matching quest_attention.py:146-179.

    Returns (m, M), each (N, n_pages, d) with n_pages = ceil(L / page_size).
    """
    n, l, d = keys.shape
    n_pages = (l + page_size - 1) // page_size
    pad = n_pages * page_size - l
    kf = keys.float()
    if pad:
        k_for_max = torch.cat([kf, kf.new_full((n, pad, d), float("-inf"))], dim=1)
        k_for_min = torch.cat([kf, kf.new_full((n, pad, d), float("inf"))], dim=1)
    else:
        k_for_max = k_for_min = kf
    M = k_for_max.reshape(n, n_pages, page_size, d).amax(dim=2)
    m = k_for_min.reshape(n, n_pages, page_size, d).amin(dim=2)
    return m, M


def quest_page_scores(q: torch.Tensor, m: torch.Tensor, M: torch.Tensor):
    """Quest per-page upper-bound (criticality) score, per query head.

    q : (N, G, d) post-RoPE queries (G query heads per unit).
    m, M : (N, P, d) per-page channel min / max.
    Returns scores : (N, G, P).
    """
    qf = q.float()
    return (torch.einsum("ngd,npd->ngp", qf.clamp_min(0.0), M)
            + torch.einsum("ngd,npd->ngp", qf.clamp_max(0.0), m))


def quest_num_pages(seq_len: int, token_budget: int, page_size: int,
                    min_pages: int, n_pages: int,
                    budget_pages: Optional[int] = None) -> int:
    """Number of pages Quest selects (K).

    budget_pages (fixed K) overrides the token budget.  Otherwise
    K = min(max(min_pages, min(seq_len, token_budget) // page_size), n_pages),
    matching quest_attention.py:206 + :56 exactly.
    """
    if budget_pages is not None:
        return min(max(int(min_pages), int(budget_pages)), n_pages)
    eff = min(int(seq_len), int(token_budget))
    return min(max(int(min_pages), eff // page_size), n_pages)


def quest_select(scores: torch.Tensor, k: int):
    """Top-K page selection per (unit, query head).

    scores : (N, G, P).  Returns keep : (N, G, P) bool (True = selected).
    Reduced to page granularity (the official code's broadcast-to-tokens +
    amax + top-K round-trip is an identity at page granularity).
    """
    n, g, p = scores.shape
    keep = torch.zeros(n, g, p, dtype=torch.bool, device=scores.device)
    k = max(1, min(int(k), p))
    keep.scatter_(-1, scores.topk(k, dim=-1).indices, True)
    return keep


def quest_keep_pages(Kreal: torch.Tensor, q: torch.Tensor, budget: int,
                     budget_pages: Optional[int], page: int, min_pages: int):
    """Per-(unit, query head) Quest page keep-mask over a real (unpadded)
    post-RoPE key sequence.  Convenience wrapper used by the parity unit test.

    Kreal : (N, L, d) post-RoPE keys (real tokens only, incl. the current).
    q     : (N, G, d) post-RoPE queries.
    Returns (keep : (N, G, n_pages) bool, k_pages : int).
    """
    n, l, d = Kreal.shape
    n_pages = (l + page - 1) // page
    m, M = build_page_envelope(Kreal, page)
    scores = quest_page_scores(q, m, M)
    k = quest_num_pages(l, budget, page, min_pages, n_pages, budget_pages)
    return quest_select(scores, k), k
