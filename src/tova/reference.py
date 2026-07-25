"""Ground-truth TOVA omission step, pure torch (engine-independent).

Faithful reimplementation of TOVACache.reduce (baselines/TOVA/src/tova_cache.py,
lines 31-51) -- the LOAD-BEARING omission rule. Validated BITWISE against the
unmodified official reduce in test_parity.py (the official file is imported by
path, never copied). Two entry points:

  * ``tova_select`` / ``tova_gather``  -- the exact reduce() logic, taking the
    already-softmaxed attention weights the official reduce receives.
  * ``tova_score_from_cache``          -- the equivalent score computed directly
    from the resident (query, key) each decode step (what the vLLM backend uses,
    since the paged sparse kernel never materialises a full attention matrix).
    softmax-per-head then mean-over-heads == official attn[:,:,-1,:].mean(dim=1).

See ours_doc/TOVA_VALIDITY_2026-07-23.md for the line-by-line correspondence.
"""
from __future__ import annotations

import math
from typing import Optional

import torch


def tova_select(attn_weights: torch.Tensor, cache_size: int) -> Optional[torch.Tensor]:
    """Kept indices (bsz, cache_size), sorted ascending; None if no eviction.

    Bitwise mirror of tova_cache.py:38-46. ``attn_weights`` is the ALREADY-softmaxed
    attention (bsz, n_qh, q_len, num_keys) -- exactly what the official reduce is
    handed (llama_custom.py:91-113). The score for each key is the mean over ALL
    query heads of the LAST query row's attention weight (dim=1 over n_qh, row -1
    over q_len); we keep the top ``cache_size`` and sort the survivors' positions.
    """
    bsz, n_qh, q_len, num_keys = attn_weights.shape
    if num_keys <= cache_size:                     # tova_cache.py:41-42 (no-op)
        return None
    mean_attn = torch.mean(attn_weights[:, :, -1, :], dim=1)    # (bsz, num_keys)
    ind = torch.topk(mean_attn, k=cache_size, dim=-1).indices   # (bsz, cache_size)
    ind = torch.sort(ind).values                                # tova_cache.py:46
    return ind


def tova_gather(cache: torch.Tensor, ind: torch.Tensor) -> torch.Tensor:
    """Gather a (bsz, n_kv, num_keys, d) cache to the kept indices, sharing the
    SAME index set across every KV head. Bitwise mirror of tova_cache.py:47-51
    (``expand_ind`` over ``num_kv_heads`` then ``torch.gather`` on dim=2)."""
    bsz, n_kv, _num_keys, d = cache.shape
    expand_ind = ind.unsqueeze(1).unsqueeze(-1).expand(bsz, n_kv, ind.size(-1), d)
    return torch.gather(cache, dim=2, index=expand_ind)


def tova_score_from_cache(query: torch.Tensor, key_perhead: torch.Tensor,
                          scale: float) -> torch.Tensor:
    """TOVA omission score for a single (last) query over a resident key set.

    ``query`` (n_qh, d) -- the current/last query; ``key_perhead`` (n_qh, L, d) --
    the resident keys already expanded to per-query-head (each q-head reading its
    GQA group's KV-head slice, matching the official ``repeat_kv`` before the
    matmul, llama_custom.py:72-75). Returns (L,) = mean over query heads of the
    per-head softmax attention. This equals the official
    ``attn_weights[:, :, -1, :].mean(dim=1)`` for a q_len==1 decode step with no
    additive mask (all resident keys are causal), so top-C over this score selects
    exactly the tokens the official reduce keeps. ``scale`` == 1/sqrt(head_dim).
    """
    logits = torch.einsum("hd,hld->hl", query.float(), key_perhead.float()) * scale
    probs = torch.softmax(logits, dim=-1)          # per head, over the resident set
    return probs.mean(dim=0)                        # (L,) mean over ALL query heads


@torch.no_grad()
def tova_reference_reduce(key: torch.Tensor, value: torch.Tensor,
                          attn_weights: torch.Tensor, cache_size: int):
    """Convenience: full faithful reduce over (key, value) caches shaped
    (bsz, n_kv, num_keys, d) using the softmaxed ``attn_weights`` -- returns
    (key_c, value_c, ind) or the inputs unchanged (ind=None) when num_keys<=C.
    Mirrors the whole tova_cache.py:reduce end-to-end."""
    ind = tova_select(attn_weights, cache_size)
    if ind is None:
        return key, value, None
    return tova_gather(key, ind), tova_gather(value, ind), ind


def _sanity() -> None:
    """Self-check (no official import): select + gather shapes and no-op branch."""
    torch.manual_seed(0)
    bsz, n_qh, n_kv, num_keys, d, C = 1, 8, 2, 40, 16, 10
    aw = torch.softmax(torch.randn(bsz, n_qh, 1, num_keys), dim=-1)
    key = torch.randn(bsz, n_kv, num_keys, d)
    val = torch.randn(bsz, n_kv, num_keys, d)
    kc, vc, ind = tova_reference_reduce(key, val, aw, C)
    assert kc.shape == (bsz, n_kv, C, d) and ind.shape == (bsz, C)
    assert (ind[:, 1:] >= ind[:, :-1]).all(), "kept indices must be sorted asc"
    # no-op when num_keys <= C
    aw2 = torch.softmax(torch.randn(bsz, n_qh, 1, C), dim=-1)
    _, _, ind2 = tova_reference_reduce(key[:, :, :C], val[:, :, :C], aw2, C)
    assert ind2 is None
    # decode scorer == official aggregation on the same weights
    q = torch.randn(n_qh, d)
    kph = torch.randn(n_qh, num_keys, d)
    s = tova_score_from_cache(q, kph, 1.0 / math.sqrt(d))
    aw3 = torch.softmax(torch.einsum("hd,hld->hl", q, kph) / math.sqrt(d), dim=-1)
    assert torch.allclose(s, aw3.mean(0), atol=1e-6)
    print("tova.reference self-check OK")


if __name__ == "__main__":
    _sanity()
