"""Ground-truth LazyEviction decode step, pure torch (engine-independent).

Faithful op-for-op reimplementation of the official decode-time eviction:
  * model/temp_cacheobs.py :: TempCache.record_recurrence
  * model/kv_utils.py      :: Window_LAZYKVCluster.update_kv_in_decoding
(Halo-949/LazyEviction @051d663). Validated BITWISE against the unmodified official
code in test_parity.py (the official code is run from baselines/LazyEviction, never
copied into this module). See ours_doc/LAZYEVICTION_VALIDITY_2026-07-23.md.

Tensor convention matches the official EXACTLY: K/V/Q are [B, H, k_len, d] where H
is the number of QUERY heads (the official calls repeat_kv BEFORE caching, so
eviction is PER QUERY HEAD, kv_utils.py via qwen_model.py:65-66,86-90). The
recurrence arrays layer_last_recurrent / layer_max_period are [B, H, k_len] and are
grown / compacted in lockstep with the resident K/V, preserving the official's array
ORDER ([selected-by-importance ...] ++ [obs_size most-recent]).

CRITICAL faithfulness note (the trap that caught the sibling R-KV / TriAttention
ports): the CURRENT decode step attends the FULL PRE-eviction resident set (the
grown cache A_t = C_t ++ new-token); the eviction only shapes the cache for the NEXT
step. This holds across all six official code paths (qwen/llama x eager/sdpa/fa2):
past_key_value.update returns the full A_t into ``key_states`` (line 79), the
compressed set is written to a DIFFERENT variable/slot (lines 89-90), and the
step's attention (or the returned attn_weights) is computed over A_t. update_kv_in_
decoding therefore returns attn_weights over A_t too, which is what record_recurrence
consumes -- one softmax, used for both the output and the recurrence update.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


class LazyEvictRef:
    """Single-(layer, sequence) faithful LazyEviction eviction state.

    Mirrors one Window_LAZYKVCluster + the per-layer slice of the global TempCache.
    ``obs_size`` (== the eval-time ``decoding_recent_size``) is BOTH the eviction
    cadence and the always-kept recent window; the class default obs_size=3 is a
    dead default overridden in the official eval path (evaluation.py:99-100) and is
    NOT used here -- ``obs_size`` is mandatory."""

    def __init__(self, max_kv_capacity: int, obs_size: int, alpha: float):
        self.max_kv_capacity = int(max_kv_capacity)
        self.obs_size = int(obs_size)
        self.alpha = float(alpha)
        self.last_recurrent = None      # [B, H, L] float (query dtype)
        self.max_period = None          # [B, H, L] float (query dtype)

    # ---- model/temp_cacheobs.py :: TempCache.record_recurrence -------------- #
    def record_recurrence(self, weights: torch.Tensor, obs_count: int) -> None:
        """weights: [B, H, 1, k_len] softmax attention probabilities (query dtype)."""
        bsz, num_heads, _, k_len = weights.shape
        if self.last_recurrent is None:
            self.last_recurrent = torch.zeros_like(weights).squeeze(2)   # [B,H,k_len]
            self.max_period = torch.zeros_like(weights).squeeze(2)
        else:
            padding = (obs_count - 1) * torch.ones(
                (bsz, num_heads, 1), dtype=torch.int32, device=weights.device)
            padding_period = torch.zeros(
                (bsz, num_heads, 1), dtype=torch.int32, device=weights.device)
            self.last_recurrent = torch.cat([self.last_recurrent, padding], dim=2)
            self.max_period = torch.cat([self.max_period, padding_period], dim=2)
        old_last_recurrent = self.last_recurrent.clone()
        important_mask = weights.squeeze(2) >= self.alpha                # [B,H,k_len]
        self.last_recurrent[important_mask] = obs_count
        period = self.last_recurrent - old_last_recurrent
        self.max_period = torch.maximum(self.max_period, period)

    # ---- MRI-centric importance (kv_utils.py:72-73) ------------------------- #
    def importance_scores(self, obs_count: int) -> torch.Tensor:
        zero = torch.tensor(0.0, dtype=self.max_period.dtype,
                            device=self.max_period.device)
        s = torch.where(self.max_period == 0, zero,
                        2 / (1 + torch.exp((self.max_period - 1))))
        return 2 / (1 + torch.exp(
            1 + (obs_count - self.last_recurrent) / (self.max_period + 1e-5))) + s

    # ---- model/kv_utils.py :: update_kv_in_decoding ------------------------- #
    @torch.no_grad()
    def update_kv_in_decoding(self, key_states: torch.Tensor,
                              query_states: torch.Tensor,
                              value_states: torch.Tensor, obs_count: int):
        """Return (key_c, value_c, attn_weights). key/value/query: [B,H,k_len,d]
        (query k_len must be 1). Attn_weights are over the FULL pre-eviction set."""
        assert query_states.shape[-2] == 1
        bsz, num_heads, k_len, head_dim = key_states.shape
        kv_capacity = self.max_kv_capacity
        obs_size = self.obs_size

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) \
            / math.sqrt(head_dim)
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32) \
            .to(query_states.dtype)

        self.record_recurrence(attn_weights, obs_count)

        # No eviction until the cache exceeds capacity, and only every obs_size steps
        # (the "lagged" observation window). Returns the FULL cache in both cases.
        if k_len <= kv_capacity:
            return key_states, value_states, attn_weights
        if obs_count % obs_size != 0:
            return key_states, value_states, attn_weights

        importance_scores = self.importance_scores(obs_count)
        non_recent_len = kv_capacity - obs_size
        imp_scores_non_recent = importance_scores[:, :, :-obs_size]
        _, top_indices = imp_scores_non_recent.topk(non_recent_len, dim=-1)

        max_period_cur = self.max_period[:, :, -obs_size:]
        last_recurrent_cur = self.last_recurrent[:, :, -obs_size:]
        max_period_compress = self.max_period.gather(dim=2, index=top_indices)
        last_recurrent_compress = self.last_recurrent.gather(dim=2, index=top_indices)
        self.max_period = torch.cat([max_period_compress, max_period_cur], dim=2)
        self.last_recurrent = torch.cat(
            [last_recurrent_compress, last_recurrent_cur], dim=2)

        indices = top_indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        k_selected = key_states.gather(dim=2, index=indices)
        v_selected = value_states.gather(dim=2, index=indices)
        k_cur = key_states[:, :, -obs_size:, :]
        v_cur = value_states[:, :, -obs_size:, :]
        key_states = torch.cat([k_selected, k_cur], dim=2)
        value_states = torch.cat([v_selected, v_cur], dim=2)
        return key_states, value_states, attn_weights


@torch.no_grad()
def lazy_evict_positions(last_recurrent: torch.Tensor, max_period: torch.Tensor,
                         abs_pos: torch.Tensor, obs_count: int,
                         kv_capacity: int, obs_size: int):
    """Position-space eviction used by the paged-cache decode (decode.py).

    Given the CURRENT (post-record_recurrence) per-head arrays and the parallel
    absolute-position array ``abs_pos`` (all [H, L], same order as the official's
    resident array), apply the SAME top-(capacity-obs_size)+recent compaction and
    return the compacted (last_recurrent, max_period, abs_pos). Byte-identical index
    math to LazyEvictRef.update_kv_in_decoding; the only difference is that positions
    are gathered instead of K/V rows (the paged cache is never physically moved)."""
    importance = _importance_scores_2d(last_recurrent, max_period, obs_count)
    non_recent_len = kv_capacity - obs_size
    imp_non_recent = importance[:, :-obs_size]                       # [H, L-obs]
    _, top_indices = imp_non_recent.topk(non_recent_len, dim=-1)     # [H, cap-obs]

    mp_cur = max_period[:, -obs_size:]
    lr_cur = last_recurrent[:, -obs_size:]
    ap_cur = abs_pos[:, -obs_size:]
    mp_c = max_period.gather(dim=1, index=top_indices)
    lr_c = last_recurrent.gather(dim=1, index=top_indices)
    ap_c = abs_pos.gather(dim=1, index=top_indices)
    return (torch.cat([lr_c, lr_cur], dim=1),
            torch.cat([mp_c, mp_cur], dim=1),
            torch.cat([ap_c, ap_cur], dim=1))


def _importance_scores_2d(last_recurrent: torch.Tensor, max_period: torch.Tensor,
                          obs_count: int) -> torch.Tensor:
    """[H, L] importance -- identical formula to LazyEvictRef.importance_scores."""
    zero = torch.tensor(0.0, dtype=max_period.dtype, device=max_period.device)
    s = torch.where(max_period == 0, zero, 2 / (1 + torch.exp((max_period - 1))))
    return 2 / (1 + torch.exp(
        1 + (obs_count - last_recurrent) / (max_period + 1e-5))) + s
