"""TriAttention sparse decode over the vLLM paged KV cache.

Per sequence, per layer, at each native-cadence boundary (every update_interval =
divide_length generated tokens) we read the retrieval zone [sink, local_start)
directly from the paged cache (K_rot, post-RoPE), mean-nothing -- TriAttention's
score does NOT use the live query, only the CALIBRATED per-(layer, KV-head) query
center (src/triattention/stats.py) -- run the faithful trigonometric selection
(src/triattention/select.py) with round_start = current position, and cache the
selected per-KV-head positions. Every decode step we attend
  sink [0, sink) + cached selected(final_topk) + local+buffer [local_start, S)
through our per-q-head sparse token kernel (sparse_qh_token_decode_batched).

The local_start advances in chunks of update_interval, staying `local` behind the
last interval boundary (the ParisKV / native grow-then-recompress cadence): between
boundaries no generated token is dropped (they sit in [local_start, S)); at a
boundary the whole decode region is re-scored and the top-final_topk kept. Native
periodically EVICTS the un-kept tokens; we retain the full cache and re-score, which
is at least as faithful to the trig score.

If the sequence is short (S <= sink+local+final_topk, i.e. cache <= budget: native's
"nothing to compress" branch) or the retrieval zone is empty, the step falls back to
DENSE attention over the whole cache (TTFT/short-seq parity); the dense-step
fraction is logged. State keyed by the sequence's first two physical blocks (mirrors
src/pariskv / src/snapkv). Achieved attended tokens/KV-head + dense fraction
accumulate at layer 0 and are read by runner_common.base_manifest.
"""
from __future__ import annotations

import os
from typing import Dict, Optional

import torch

from .config import TriattnConfig
from .stats import TriattnStats
from .select import select_perhead_max

# one-shot real-K dump for the end-to-end selection-parity audit (env-guarded)
_DUMP_DONE = False

try:
    from sparse_kernels.qh_decode import sparse_qh_token_decode_batched
    _HAS_KERNEL = True
except Exception:                       # noqa: BLE001 (CPU tests / no triton)
    _HAS_KERNEL = False


# --------------------------------------------------------------------------- #
# Achieved-budget accounting (read by runner_common.base_manifest)             #
# --------------------------------------------------------------------------- #
_WL = {"attended_sparse": 0, "n_sparse": 0, "n_dense": 0, "topk_sum": 0}


def reset_workload() -> None:
    for k in _WL:
        _WL[k] = 0


def get_workload() -> Optional[dict]:
    n = _WL["n_sparse"] + _WL["n_dense"]
    if n == 0:
        return None
    return {
        "attended_per_head_mean": round(_WL["attended_sparse"] / max(1, _WL["n_sparse"]), 2),
        "selected_per_head_mean": round(_WL["topk_sum"] / max(1, _WL["n_sparse"]), 2),
        "dense_step_frac": round(_WL["n_dense"] / n, 5),
        "decode_steps": n,
        "granularity": "per_layer_perhead",
        "_note": "attended_per_head_mean = prompt(all) + selected(budget-prompt) + "
                 "grow-region over SPARSE steps (published HF reasoning method: whole "
                 "prompt always kept); dense steps attend the full cache (dense_step_frac).",
    }


# --------------------------------------------------------------------------- #
# Per-(layer, sequence) selection state                                        #
# --------------------------------------------------------------------------- #
class SeqSel:
    __slots__ = ("fb1", "prompt_len", "sel_abs", "sel_local_start")

    def __init__(self, fb1: int):
        self.fb1 = fb1
        self.prompt_len: Optional[int] = None
        self.sel_abs: Optional[torch.Tensor] = None   # [n_kv, k] absolute positions
        self.sel_local_start: int = -1                # local_start used at last re-select


def _gather_keys(key_cache: torch.Tensor, blocks: torch.Tensor, a: int, b: int,
                 block_size: int) -> torch.Tensor:
    """Read logical positions [a, b) from the paged cache -> [n_kv, b-a, d]."""
    pos = torch.arange(a, b, device=key_cache.device)
    blk = blocks[pos // block_size]
    off = pos % block_size
    return key_cache[blk, off].permute(1, 0, 2).contiguous()   # (n_kv, L, d)


@torch.no_grad()
def triattn_sparse_decode(state: Dict[int, SeqSel], stats: TriattnStats,
                          query: torch.Tensor, kv_cache: torch.Tensor, m,
                          output: torch.Tensor, scale: float,
                          cfg: TriattnConfig, layer_idx: int,
                          prune: bool = True) -> None:
    key_cache, value_cache = kv_cache.unbind(1)            # (nb, block, n_kv, d)
    nb, block_size, n_kv, d = key_cache.shape
    R = m.seq_lens.shape[0]
    n_qh = query.shape[1]
    groups = n_qh // n_kv
    dev = query.device
    block_table = m.block_table
    seq_list = m.seq_lens[:R].tolist()

    budget = cfg.budget
    interval = cfg.update_interval
    # FIX-4 (faithfulness): stay DENSE exactly as long as the official HF reasoning
    # method (compress only once cache >= budget + divide_length), then keep budget.
    dense_threshold = max(cfg.full_attn_threshold, budget + interval)

    st_layer = stats.stats_for_layer(layer_idx)
    omega, offsets, fss = stats.omega, stats.offsets, stats.freq_scale_sq
    rope_style = stats.rope_style

    tok_rows = []            # per row: (n_kv, setlen) int64 absolute token positions
    for r in range(R):
        S = int(seq_list[r])
        blocks = block_table[r].to(torch.long)
        fb0 = int(blocks[0]); fb1 = int(blocks[1]) if blocks.numel() > 1 else -1
        st = state.get(fb0)
        if st is None or st.fb1 != fb1 or (st.prompt_len is not None and st.prompt_len >= S):
            st = SeqSel(fb1)
            st.prompt_len = S - 1                          # prompt boundary at first pure-decode step
            state[fb0] = st
        P = st.prompt_len
        # FIX-2 (count_prompt_tokens): the official spends the budget as
        # prompt_len + (budget - prompt_len). The whole prompt [0,P) is ALWAYS kept
        # (allow_prefill_compression=False); only DECODE tokens compete, and the
        # freely-selected count is budget - prompt_len (dynamic per sequence).
        kdyn = max(1, budget - P)
        g = S - P
        kk = g // interval
        # FIX-1/FIX-3: selection zone is the SETTLED decode region [P, local_start);
        # no sink pin, no recent-window pin -- the prompt is the protection. The grow
        # region [local_start, S) is kept until the next interval boundary.
        local_start = min(P + kk * interval, S)

        # FIX-4: dense while cache <= budget+interval (native "nothing to compress").
        use_dense = S <= dense_threshold
        if not use_dense and local_start - P < 1:
            use_dense = True
        if use_dense:
            allpos = torch.arange(S, device=dev, dtype=torch.long)
            tok_rows.append(allpos.unsqueeze(0).expand(n_kv, S))
            if layer_idx == 0:
                _WL["n_dense"] += 1
            continue

        # --- re-select at each interval boundary (local_start advanced) ---
        if st.sel_abs is None or local_start > st.sel_local_start:
            keys = _gather_keys(key_cache, blocks, P, local_start, block_size)  # zone [P, local_start)

            global _DUMP_DONE
            _dp = os.environ.get("KVCOMP_TRIATT_DUMP")
            if _dp and not _DUMP_DONE and r == 0 and \
                    layer_idx == int(os.environ.get("KVCOMP_TRIATT_DUMP_LAYER", "16")):
                torch.save({"keys": keys.detach().cpu(), "round_start": float(S),
                            "prompt_len": P, "final_topk": kdyn, "layer": layer_idx,
                            "Lz": int(keys.shape[1]), "S": int(S)}, _dp)
                _DUMP_DONE = True
                print(f"[triattention] DUMPED real K layer={layer_idx} "
                      f"Lz={keys.shape[1]} -> {_dp}", flush=True)

            sel = select_perhead_max(keys, st_layer, omega, offsets, fss, float(S),
                         kdyn, rope_style=rope_style, aggregation=cfg.aggregation,
                         normalize=cfg.normalize, disable_mlr=cfg.disable_mlr,
                         disable_trig=cfg.disable_trig)                 # [n_kv, k] in [0,Lz)
            st.sel_abs = (sel + P).to(torch.long)          # zone starts at P (decode region)
            st.sel_local_start = local_start

        sel_abs = st.sel_abs
        ksel = sel_abs.shape[1]
        # FIX-1: always keep the FULL prompt [0,P), the selected decode tokens, and
        # the grow region [local_start, S). All three are disjoint by construction.
        prompt_pos = torch.arange(0, P, device=dev, dtype=torch.long)
        local_pos = torch.arange(local_start, S, device=dev, dtype=torch.long)
        prompt_e = prompt_pos.unsqueeze(0).expand(n_kv, P)
        local_e = local_pos.unsqueeze(0).expand(n_kv, local_pos.shape[0])
        kv_set = torch.cat([prompt_e, sel_abs, local_e], dim=1)        # [n_kv, setlen]
        tok_rows.append(kv_set)
        if layer_idx == 0:
            _WL["n_sparse"] += 1
            _WL["attended_sparse"] += kv_set.shape[1]
            _WL["topk_sum"] += ksel

    # --- batch all rows into one token-kernel launch ---
    cap = max(t.shape[1] for t in tok_rows)
    tok = torch.zeros(R, n_qh, cap, device=dev, dtype=torch.int32)
    cnt = torch.zeros(R, n_qh, device=dev, dtype=torch.int32)
    for r, kv_set in enumerate(tok_rows):
        setlen = kv_set.shape[1]
        qset = kv_set.repeat_interleave(groups, dim=0)                 # [n_qh, setlen]
        tok[r, :, :setlen] = qset.to(torch.int32)
        cnt[r, :] = setlen

    if _HAS_KERNEL and query.is_cuda:
        sparse_qh_token_decode_batched(
            query[:R, :n_qh].contiguous(), key_cache, value_cache,
            block_table[:R].to(torch.int32), tok, cnt, scale, output[:R, :n_qh])
    else:
        _eager_token_decode(query, key_cache, value_cache, block_table, tok, cnt,
                            scale, output, R, n_qh, n_kv, block_size)

    # bound resident state to this call's rows; a batch-split passes prune=False
    # (only decode rows here) and prunes against the FULL batch itself.
    if prune:
        active = {int(block_table[r, 0]) for r in range(R)}
        for kk in [kk for kk in state if kk not in active]:
            del state[kk]


def _eager_token_decode(query, key_cache, value_cache, block_table, tok, cnt,
                        scale, output, R, n_qh, n_kv, block_size):
    """CPU / no-triton reference (parity tests only)."""
    groups = n_qh // n_kv
    for r in range(R):
        blocks = block_table[r].to(torch.long)
        for h in range(n_qh):
            kv = h // groups
            L = int(cnt[r, h])
            pos = tok[r, h, :L].to(torch.long)
            blk = blocks[pos // block_size]
            off = pos % block_size
            Kk = key_cache[blk, off, kv].float()
            Vk = value_cache[blk, off, kv].float()
            logits = (query[r, h].float() * Kk).sum(-1) * scale
            probs = torch.softmax(logits, dim=-1)
            output[r, h].copy_((probs.unsqueeze(-1) * Vk).sum(0).to(output.dtype))
