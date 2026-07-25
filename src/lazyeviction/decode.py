"""LazyEviction decode over the vLLM paged KV cache (per query-head).

Faithful paged-cache adaptation of reference.LazyEvictRef (which is BITWISE-gated
against the official code). Per (layer, sequence) we track, PER QUERY HEAD, the
resident absolute-position array ``abs_pos`` [H, L] plus the parallel recurrence
arrays ``last_recurrent`` / ``max_period`` [H, L], all in the official's resident
ORDER. The physical paged cache is never moved (retention >= physical eviction in
fidelity to the selection; same contract as src/rkv, src/triattention); we attend
only the resident logical positions.

The CURRENT decode step attends the FULL PRE-eviction resident set A_t = C_t ++
{new token} (see reference.py header): the softmax over A_t is used BOTH for the
attention output AND for the recurrence update (one softmax, exactly as the official
computes it once and reuses it). Eviction then compacts A_t -> C_{t+1} for the NEXT
step. Recurrence is recorded EVERY decode step (from step 1, before any eviction),
so there is NO dense short-circuit while S <= budget -- the lazy path attends the
full cache and records, matching update_kv_in_decoding's record-before-gate order.

State keyed by the sequence's first two physical blocks (stable for its life; a
recycled pair reads as a new sequence). Achieved attended / resident tokens per head
accumulate at layer 0 (read by runner_common.base_manifest for the achieved axis).
"""
from __future__ import annotations

from typing import Dict, Optional

import torch

from .config import LazyEvictConfig
from .reference import lazy_evict_positions


# --------------------------------------------------------------------------- #
# Achieved-budget accounting (read by runner_common.base_manifest)             #
# --------------------------------------------------------------------------- #
_WL = {"attended_sum": 0, "resident_sum": 0, "n_steps": 0, "n_evict": 0}


def reset_workload() -> None:
    for k in _WL:
        _WL[k] = 0


def get_workload() -> Optional[dict]:
    n = _WL["n_steps"]
    if n == 0:
        return None
    return {
        "attended_per_head_mean": round(_WL["attended_sum"] / n, 2),
        "resident_per_head_mean": round(_WL["resident_sum"] / n, 2),
        "evict_steps": _WL["n_evict"],
        "decode_steps": n,
        "granularity": "per_layer_perqueryhead",
        "_note": "attended_per_head_mean = size of the PRE-eviction resident set A_t "
                 "actually attended each step (oscillates budget..budget+window as "
                 "the cache grows between evictions, then trims to budget); "
                 "resident_per_head_mean = post-eviction cache size (~budget).",
    }


class LazySeqState:
    __slots__ = ("fb1", "prompt_boundary", "last_recurrent", "max_period", "abs_pos")

    def __init__(self, fb1: int):
        self.fb1 = fb1
        self.prompt_boundary: Optional[int] = None
        self.last_recurrent: Optional[torch.Tensor] = None   # [H, L]
        self.max_period: Optional[torch.Tensor] = None       # [H, L]
        self.abs_pos: Optional[torch.Tensor] = None          # [H, L] long


@torch.no_grad()
def lazy_sparse_decode(state: Dict[int, LazySeqState], query: torch.Tensor,
                       kv_cache: torch.Tensor, m, output: torch.Tensor,
                       scale: float, cfg: LazyEvictConfig, layer_idx: int,
                       prune: bool = True) -> None:
    """Overwrite output (R, n_qh, d) with LazyEviction decode outputs per row.

    ``prune`` bounds resident state to the rows in this call. Under a batch-split
    (mixed prefill+decode step) only the DECODE rows are passed here; the caller
    passes ``prune=False`` and prunes against the FULL batch itself."""
    key_cache, value_cache = kv_cache.unbind(1)          # (nb, block, n_kv, d)
    nb, block_size, n_kv, d = key_cache.shape
    R = m.seq_lens.shape[0]
    n_qh = query.shape[1]
    groups = n_qh // n_kv
    dev = query.device
    qdtype = query.dtype
    kv_of_h = (torch.arange(n_qh, device=dev) // groups).view(n_qh, 1)
    block_table = m.block_table
    seq_list = m.seq_lens[:R].tolist()

    capacity = cfg.budget
    obs_size = cfg.resolved_window
    alpha = cfg.alpha

    for r in range(R):
        S = int(seq_list[r])
        blocks = block_table[r].to(torch.long)
        fb0 = int(blocks[0])
        fb1 = int(blocks[1]) if blocks.numel() > 1 else -1
        st = state.get(fb0)
        # New / recycled / preempted-and-recomputed (seq_len fell back to <= the
        # stored prompt boundary): reinitialize. Recurrence history cannot be
        # reconstructed after a preemption, so we restart the observation window.
        if (st is None or st.fb1 != fb1
                or (st.prompt_boundary is not None and st.prompt_boundary >= S)):
            st = LazySeqState(fb1)
            st.prompt_boundary = S - 1                    # first pure-decode step
            state[fb0] = st
        obs_count = S - st.prompt_boundary                # 1-based decode step index

        qh = query[r]                                     # [n_qh, d]

        # --- grow the resident set to A_t (append the just-generated token) ----
        if st.abs_pos is None:
            # first decode step: record_recurrence initializes zeros over ALL of A_1
            abs_pos = torch.arange(S, device=dev, dtype=torch.long) \
                .unsqueeze(0).expand(n_qh, S).contiguous()
            lr = torch.zeros(n_qh, S, dtype=qdtype, device=dev)
            mp = torch.zeros(n_qh, S, dtype=qdtype, device=dev)
        else:
            new_col = torch.full((n_qh, 1), S - 1, device=dev, dtype=torch.long)
            abs_pos = torch.cat([st.abs_pos, new_col], dim=1)          # [H, L+1]
            pad_lr = torch.full((n_qh, 1), float(obs_count - 1),
                                dtype=qdtype, device=dev)              # record_recurrence padding
            pad_mp = torch.zeros((n_qh, 1), dtype=qdtype, device=dev)
            lr = torch.cat([st.last_recurrent, pad_lr], dim=1)
            mp = torch.cat([st.max_period, pad_mp], dim=1)
        L = abs_pos.shape[1]                              # |A_t|

        # --- gather K/V over A_t and softmax (over the FULL pre-eviction set) ---
        blk = blocks[abs_pos // block_size]               # [H, L]
        off = abs_pos % block_size
        Kh = key_cache[blk, off, kv_of_h]                 # [H, L, d] model dtype
        Vh = value_cache[blk, off, kv_of_h]               # [H, L, d] model dtype
        # Compute the logits in the MODEL dtype: the official forms attn_weights as a
        # model-dtype matmul (qwen_model.py:92 / kv_utils.py:59) BEFORE the fp32
        # softmax, and the alpha threshold sees the resulting (fp16-rounded)
        # probability -- matching that dtype keeps the SELECTION faithful. The output
        # is accumulated in fp32 (decode-numerics; matches the sibling ports).
        logits = torch.einsum("hd,hld->hl", qh, Kh) * scale
        probs = torch.softmax(logits.float(), dim=-1)     # softmax dtype=float32
        out = torch.einsum("hl,hld->hd", probs, Vh.float())
        output[r, :n_qh].copy_(out.to(output.dtype))

        # --- record_recurrence: threshold the model-dtype-rounded probs (exactly
        #     as the official does: softmax fp32 -> .to(query dtype) -> >= alpha) --
        probs_q = probs.to(qdtype)
        old_lr = lr.clone()
        important = probs_q >= alpha
        lr[important] = obs_count
        period = lr - old_lr
        mp = torch.maximum(mp, period)

        # --- eviction shapes the cache for the NEXT step ----------------------
        evicted = False
        if L > capacity and obs_count % obs_size == 0:
            lr, mp, abs_pos = lazy_evict_positions(
                lr, mp, abs_pos, obs_count, capacity, obs_size)
            evicted = True
        st.last_recurrent = lr
        st.max_period = mp
        st.abs_pos = abs_pos

        if layer_idx == 0:
            _WL["n_steps"] += 1
            _WL["attended_sum"] += L
            _WL["resident_sum"] += abs_pos.shape[1]
            _WL["n_evict"] += int(evicted)

    if prune:
        active = {int(block_table[r, 0]) for r in range(R)}
        for k in [k for k in state if k not in active]:
            del state[k]
