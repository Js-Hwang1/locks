"""TOVA attention-based eviction over the vLLM paged KV cache.

Faithful REPLAY of TOVACache.reduce (baselines/TOVA/src/tova_cache.py). We keep
the full paged cache physically (like every other accuracy-baseline port here:
src/rkv, src/triattention) but track, per (layer, sequence), the LOGICAL kept-set
TOVA would hold -- a single set SHARED across all KV heads (tova_cache.py:47) -- so
each decode step attends EXACTLY the tokens TOVA keeps, with TOVA's score.

The eviction is greedy and PATH-DEPENDENT (an omitted token never returns), which
is TOVA's defining property, so we replay it step by step rather than re-scoring
the full cache (that would be a different method). Ordering matches the official
forward (llama_custom.py): attention is computed over the resident set
(kept_{t-1} u {new token} = C+1 in steady state) FIRST, then the eviction to C is
applied AFTER for the next step (tova_cache.py:reduce runs at line 113, post
attn_output). So the ATTENDED set each step is the C+1 candidate; the top-C kept
set is only for the following step.

The omission SCORE is the current query's attention over the resident set (mean
over all query heads of the per-head softmax): computed directly from the resident
cache each step (reference.tova_score_from_cache), never a full L x L matrix. The
one O(L) touch is the ONE-TIME prefill reduction -- TOVA's very first reduce ranks
the WHOLE prompt [0,P) by the LAST PROMPT token's query (tova_cache.py:44 with
q_len==P); we reproduce it from a SEEDED last-prompt query (tova_seed_last_query,
the window==1 analogue of src/rkv rkv_seed_window).

State keyed by the sequence's first two physical blocks (mirrors src/rkv /
src/triattention). See ours_doc/TOVA_VALIDITY_2026-07-23.md.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch

from .config import TOVAConfig
from .reference import tova_score_from_cache

try:                                    # fused Triton token attention (GPU)
    from sparse_kernels.qh_decode import sparse_qh_token_decode_batched
    _HAS_KERNEL = True
except Exception:                       # noqa: BLE001 (CPU tests / no triton)
    _HAS_KERNEL = False

# Faithfulness guard: the prefill reduce (P>C) MUST use the seeded last-prompt
# query. If the seed is ever missing we fall back to the decode query (a DIFFERENT
# ranking of the prompt) -- announce loudly ONCE so a run can never silently use
# the degraded path. With the batch-split seeding every prefill step this stays 0.
_WARNED_UNSEEDED = False


# --------------------------------------------------------------------------- #
# Achieved-budget accounting (read by runner_common.base_manifest)             #
# --------------------------------------------------------------------------- #
_WL = {"attended_sum": 0, "n_steps": 0, "kept_sum": 0}


def reset_workload() -> None:
    for k in _WL:
        _WL[k] = 0


def get_workload() -> Optional[dict]:
    n = _WL["n_steps"]
    if n == 0:
        return None
    return {
        "attended_per_head_mean": round(_WL["attended_sum"] / n, 2),
        "kept_per_head_mean": round(_WL["kept_sum"] / n, 2),
        "decode_steps": n,
        "granularity": "per_layer_shared_across_kv_heads",
        "_note": "TOVA keeps ONE index set per (layer,seq), shared across all KV "
                 "heads (tova_cache.py:47). attended_per_head_mean = resident "
                 "kept_{t-1} u {new} = C+1 in steady state; the eviction to C "
                 "(kept_per_head_mean) applies AFTER attention, for the next step.",
    }


class TOVASeqState:
    __slots__ = ("fb1", "kept", "q_last", "seeded", "prompt_len", "max_pos")

    def __init__(self, fb1: int):
        self.fb1 = fb1
        self.kept: Optional[torch.Tensor] = None   # (L,) sorted kept positions (<=C)
        self.q_last: Optional[torch.Tensor] = None  # (n_qh, d) last prompt query
        self.seeded: bool = False
        self.prompt_len: Optional[int] = None       # P (positions [0,P) are prompt)
        self.max_pos: int = -1                       # highest position in `kept`


def _gather_shared(cache: torch.Tensor, blocks: torch.Tensor,
                   positions: torch.Tensor, block_size: int) -> torch.Tensor:
    """Read logical ``positions`` (L,) from a paged cache (nb, block, n_kv, d),
    the SAME positions for every KV head -> (n_kv, L, d)."""
    blk = blocks[positions // block_size]
    off = positions % block_size
    return cache[blk, off].permute(1, 0, 2).contiguous()        # (n_kv, L, d)


@torch.no_grad()
def tova_seed_last_query(state: Dict[int, TOVASeqState], query: torch.Tensor,
                         m, cfg: TOVAConfig) -> None:
    """At a prefill step, capture each sequence's LAST prompt query (position P-1),
    so the first decode step can reproduce TOVA's prefill reduce over [0,P) (which
    ranks the whole prompt by the last prompt token's attention, tova_cache.py:44,
    q_len==P). The window==1 analogue of src/rkv rkv_seed_window; a chunked prefill
    overwrites this each chunk, so the FINAL chunk's last query (== q_{P-1}) wins.
    ``query`` is (num_tokens, n_qh, d)."""
    qsl = getattr(m, "query_start_loc", None)
    bt = m.block_table
    if qsl is None:
        return
    qsl = qsl.tolist()
    for r in range(len(qsl) - 1):
        s, e = qsl[r], qsl[r + 1]
        if e - s <= 1:                 # decode row (or co-scheduled decode): skip
            continue
        fb0 = int(bt[r, 0])
        fb1 = int(bt[r, 1]) if bt.shape[1] > 1 else -1
        st = state.get(fb0)
        if st is None or st.fb1 != fb1:
            st = TOVASeqState(fb1)
            state[fb0] = st
        st.q_last = query[e - 1].clone()            # (n_qh, d) last prompt query
        st.seeded = True


@torch.no_grad()
def tova_sparse_decode(state: Dict[int, TOVASeqState], query: torch.Tensor,
                       kv_cache: torch.Tensor, m, output: torch.Tensor,
                       scale: float, cfg: TOVAConfig, layer_idx: int = 0,
                       prune: bool = True) -> None:
    """Overwrite ``output`` (R, n_qh, d) with TOVA sparse-decode outputs per row.

    ``prune`` bounds resident state to this call's rows; a batch-split passes
    prune=False (only decode rows here) and prunes the FULL batch itself."""
    key_cache, value_cache = kv_cache.unbind(1)          # (nb, block, n_kv, d)
    nb, block_size, n_kv, d = key_cache.shape
    R = m.seq_lens.shape[0]
    n_qh = query.shape[1]
    groups = n_qh // n_kv
    dev = query.device
    kv_of_h = torch.arange(n_qh, device=dev) // groups   # (n_qh,) q-head -> kv-head
    C = cfg.budget
    block_table = m.block_table
    seq_list = m.seq_lens[:R].tolist()

    tok_rows = []            # per row: (L_r,) attended (candidate) positions, shared
    for r in range(R):
        S = int(seq_list[r])
        blocks = block_table[r].to(torch.long)
        fb0 = int(blocks[0])
        fb1 = int(blocks[1]) if blocks.numel() > 1 else -1
        st = state.get(fb0)
        # new sequence, or a preempted+recomputed one (seq_len dropped below max_pos)
        if st is None or st.fb1 != fb1 or (st.prompt_len is not None
                                           and st.prompt_len >= S):
            fresh = TOVASeqState(fb1)
            if st is not None and st.fb1 == fb1:
                fresh.q_last, fresh.seeded = st.q_last, st.seeded  # keep the seed
            st = fresh
            state[fb0] = st

        q_cur = query[r]                                 # (n_qh, d)

        if st.kept is None:
            # ---- first pure-decode step: reproduce TOVA's prefill reduce -------
            P = S - 1                                     # prompt [0,P); new pos S-1
            st.prompt_len = P
            if P > C:
                allpos = torch.arange(P, device=dev)
                Kpre = _gather_shared(key_cache, blocks, allpos, block_size)   # (n_kv,P,d)
                Kpre_qh = Kpre[kv_of_h]                   # (n_qh,P,d)
                if st.q_last is not None:
                    q_pref = st.q_last                    # faithful: last prompt query
                else:                                     # seed missing (should not happen)
                    q_pref = q_cur                        # degrade to the decode query
                    global _WARNED_UNSEEDED
                    if not _WARNED_UNSEEDED:
                        _WARNED_UNSEEDED = True
                        print("[tova] WARNING: prefill reduce (P>C) ran WITHOUT a "
                              "seeded last-prompt query -- using the decode query "
                              "(DEGRADED, non-faithful ranking of the prompt). "
                              "Check that prefill seeding fired.", flush=True)
                score_pref = tova_score_from_cache(q_pref, Kpre_qh, scale)     # (P,)
                K0 = torch.topk(score_pref, C).indices    # positions in [0,P)
            else:
                K0 = torch.arange(P, device=dev)          # whole prompt kept
            new = torch.tensor([S - 1], device=dev)
            candidate, _ = torch.cat([K0, new]).sort()
        else:
            # ---- subsequent step: append positions since last step (gap-robust) --
            new = torch.arange(st.max_pos + 1, S, device=dev)
            if new.numel():
                candidate = torch.cat([st.kept, new]).sort().values
            else:
                candidate = st.kept
        st.max_pos = S - 1
        Lc = candidate.numel()

        # ATTEND over the resident candidate set (C+1 in steady state), then EVICT.
        tok_rows.append(candidate)

        if Lc > C:
            Kc = _gather_shared(key_cache, blocks, candidate, block_size)      # (n_kv,Lc,d)
            Kc_qh = Kc[kv_of_h]                           # (n_qh,Lc,d)
            score = tova_score_from_cache(q_cur, Kc_qh, scale)                 # (Lc,)
            keep = torch.topk(score, C).indices           # into candidate
            kept, _ = candidate[keep].sort()
        else:
            kept = candidate
        st.kept = kept

        if layer_idx == 0 and r == 0:  # one layer/row is enough for a rate
            _WL["n_steps"] += 1
            _WL["attended_sum"] += Lc
            _WL["kept_sum"] += kept.numel()

    # --- attention over each row's candidate set, one batched kernel launch;
    #     the kept-set is SHARED across KV heads, so every q-head reads the same
    #     positions (repeat_interleave is a no-op broadcast). Eager fallback for
    #     CPU / no-triton (parity tests). --------------------------------------
    if _HAS_KERNEL and query.is_cuda:
        cap = max(t.numel() for t in tok_rows)
        tok = torch.zeros(R, n_qh, cap, device=dev, dtype=torch.int32)
        cnt = torch.zeros(R, n_qh, device=dev, dtype=torch.int32)
        for r, cand in enumerate(tok_rows):
            L = cand.numel()
            tok[r, :, :L] = cand.to(torch.int32).unsqueeze(0).expand(n_qh, L)
            cnt[r, :] = L
        sparse_qh_token_decode_batched(query[:R, :n_qh].contiguous(), key_cache,
                                       value_cache, block_table[:R].to(torch.int32),
                                       tok, cnt, scale, output[:R, :n_qh])
    else:
        for r in range(R):
            blocks = block_table[r].to(torch.long)
            cand = tok_rows[r]
            Kc = _gather_shared(key_cache, blocks, cand, block_size)          # (n_kv,L,d)
            Vc = _gather_shared(value_cache, blocks, cand, block_size)
            Kc_qh = Kc[kv_of_h].float()                  # (n_qh,L,d)
            Vc_qh = Vc[kv_of_h].float()
            logits = torch.einsum("hd,hld->hl", query[r].float(), Kc_qh) * scale
            probs = torch.softmax(logits, dim=-1)
            out = torch.einsum("hl,hld->hd", probs, Vc_qh)
            output[r, :n_qh].copy_(out.to(output.dtype))

    # bound resident state to the active batch (avoid the finished-seq leak)
    if prune:
        active = {int(block_table[r, 0]) for r in range(R)}
        for k in [k for k in state if k not in active]:
            del state[k]
