"""R-KV buffered streaming eviction over the vLLM paged KV cache.

Faithful to R-KV's vLLM-fork cadence (physical cache clamped to budget+buffer;
compact to budget when full) with the bitwise-validated scoring in reference.py.
Per (layer, sequence) we track, per kv-head, the KEPT logical positions
(oscillating budget..budget+buffer) plus a rolling last-`window` query buffer
seeded from the trailing prompt queries. Decode gathers ONLY the kept K/V and
attends them -- genuinely sparse (budget-sized), so it is a real speedup vs FullKV
and speed-comparable to Quest's gather-and-attend decode.

State keyed by the sequence's first two physical blocks (stable for its life; a
recycled pair reads as a new sequence). See ours_doc/RKV_SPEC.md.
"""
from __future__ import annotations

import math
from typing import Dict

import torch

from .config import RKVConfig
from .reference import rkv_scores

try:                                    # fused Triton token attention (GPU)
    from sparse_kernels.qh_decode import sparse_qh_token_decode_batched
    _HAS_KERNEL = True
except Exception:                       # noqa: BLE001 (CPU tests / no triton)
    _HAS_KERNEL = False


class RKVSeqState:
    __slots__ = ("fb1", "kept", "win_q", "win_len", "seeded", "max_pos")

    def __init__(self, fb1):
        self.fb1 = fb1
        self.kept = None       # (n_kv, L) long: kept logical positions (sorted asc)
        self.win_q = None      # (n_qh, window, d) rolling last-window queries
        self.win_len = 0
        self.seeded = False
        self.max_pos = -1      # highest logical position already in `kept`


def _gather_pos(cache: torch.Tensor, blocks: torch.Tensor, pos: torch.Tensor,
                block_size: int) -> torch.Tensor:
    """cache (nb, block, n_kv, d); pos (n_kv, L) logical -> (n_kv, L, d)."""
    n_kv = pos.shape[0]
    blk = blocks[pos // block_size]                    # (n_kv, L)
    off = pos % block_size
    h = torch.arange(n_kv, device=cache.device).view(n_kv, 1)
    return cache[blk, off, h]                           # (n_kv, L, d)


def _gather_qh_pos(cache: torch.Tensor, blocks: torch.Tensor, pos: torch.Tensor,
                   block_size: int) -> torch.Tensor:
    """cache (nb, block, n_kv, d); pos (n_qh, L) logical per q-head -> (n_qh, L, d),
    each q-head reading its own kv-head slice (eager CPU fallback only)."""
    n_qh = pos.shape[0]
    n_kv = cache.shape[2]
    kv_of_h = (torch.arange(n_qh, device=cache.device) // (n_qh // n_kv)).view(-1, 1)
    blk = blocks[pos // block_size]                    # (n_qh, L)
    off = pos % block_size
    return cache[blk, off, kv_of_h]                     # (n_qh, L, d)


@torch.no_grad()
def rkv_seed_window(state: Dict[int, RKVSeqState], query: torch.Tensor,
                    m, cfg: RKVConfig) -> None:
    """At a prefill step, seed each sequence's window with its trailing `window`
    prompt queries (official seed_window). query: (num_tokens, n_qh, d)."""
    qsl = getattr(m, "query_start_loc", None)
    bt = m.block_table
    if qsl is None:
        return
    qsl = qsl.tolist()
    W = cfg.window_size
    for r in range(len(qsl) - 1):
        s, e = qsl[r], qsl[r + 1]
        # Seed PREFILL rows only. A row contributing a single query (e-s==1) is a
        # decode row (or a co-scheduled decode row in a mixed step); seeding it
        # would CLOBBER its rolling observation window built up during decode
        # (decode.py rolls win_q at each step). Decode rows keep their own window.
        if e - s <= 1:
            continue
        fb0 = int(bt[r, 0])
        fb1 = int(bt[r, 1]) if bt.shape[1] > 1 else -1
        st = state.get(fb0)
        if st is None or st.fb1 != fb1:
            st = RKVSeqState(fb1)
            state[fb0] = st
        w = query[max(s, e - W):e].transpose(0, 1).contiguous()   # (n_qh, n<=W, d)
        n = w.shape[1]
        st.win_q = w
        st.win_len = n
        st.seeded = True


@torch.no_grad()
def rkv_sparse_decode(state: Dict[int, RKVSeqState], query: torch.Tensor,
                      kv_cache: torch.Tensor, m, output: torch.Tensor,
                      scale: float, cfg: RKVConfig, prune: bool = True) -> None:
    """Overwrite output (R, n_qh, d) with R-KV sparse-decode outputs (per row).

    ``prune`` bounds resident state to the rows in this call. Under a batch-split
    (mixed prefill+decode step) only the DECODE rows are passed here, so pruning
    to them would drop the just-seeded PREFILL rows' state; the batch-split caller
    passes ``prune=False`` and prunes against the FULL batch itself."""
    key_cache, value_cache = kv_cache.unbind(1)         # (nb, block, n_kv, d)
    nb, block_size, n_kv, d = key_cache.shape
    R = m.seq_lens.shape[0]
    n_qh = query.shape[1]
    groups = n_qh // n_kv
    dev = query.device
    kv_of_h = torch.arange(n_qh, device=dev) // groups
    W = cfg.window_size
    region = cfg.budget + cfg.buffer
    block_table = m.block_table
    seq_list = m.seq_lens[:R].tolist()                   # single GPU->CPU sync

    kept_qh_list = []                                     # per row (n_qh, L_r)
    for r in range(R):
        S = seq_list[r]
        blocks = block_table[r].to(torch.long)
        fb0 = int(blocks[0])
        fb1 = int(blocks[1]) if blocks.numel() > 1 else -1
        st = state.get(fb0)
        if st is None or st.fb1 != fb1:
            st = RKVSeqState(fb1)                        # unseeded fallback
            state[fb0] = st

        qh = query[r]                                    # (n_qh, d)
        # roll the current query into the window buffer (keep last W)
        qcur = qh.unsqueeze(1)                           # (n_qh, 1, d)
        if st.win_q is None:
            st.win_q = qcur
        else:
            st.win_q = torch.cat([st.win_q, qcur], dim=1)[:, -W:, :]
        st.win_len = min(st.win_len + 1, st.win_q.shape[1])

        # --- kept-position set: init to full context on first decode, then
        #     append any positions not yet seen (gap-robust vs mixed waves). A
        #     preempted+recomputed sequence resets seq_len below the stale max_pos
        #     (same fb0/fb1); rebuild from the full context in that case. ---------
        if st.kept is None or st.max_pos >= S:
            kept = torch.arange(S, device=dev).unsqueeze(0).expand(n_kv, S).contiguous()
        else:
            new = torch.arange(st.max_pos + 1, S, device=dev)     # >=0 new positions
            if new.numel():
                newp = new.unsqueeze(0).expand(n_kv, new.numel())
                kept = torch.cat([st.kept, newp], dim=1)
            else:
                kept = st.kept
        st.max_pos = S - 1
        L = kept.shape[1]

        # --- compaction: physical cache full -> collapse to budget -------------
        if L >= region or (st.kept is None and L > cfg.budget):
            Kk = _gather_pos(key_cache, blocks, kept, block_size).float()   # (n_kv,L,d)
            Vk = _gather_pos(value_cache, blocks, kept, block_size)
            win = st.win_q.unsqueeze(0).float()          # (1, n_qh, win_len, d) fp32
            # rkv_scores expects q (1,n_qh,>=window,d); pad if window under-filled
            if win.shape[2] < W:
                pad = win[:, :, :1, :].expand(-1, -1, W - win.shape[2], -1)
                win = torch.cat([pad, win], dim=2)
            _, past_idx = rkv_scores(Kk.unsqueeze(0), win, budget=cfg.budget,
                                     window_size=W, kernel_size=cfg.kernel_size,
                                     mix_lambda=cfg.mix_lambda,
                                     retain_ratio=cfg.retain_ratio,
                                     retain_direction=cfg.retain_direction,
                                     tile=cfg.tile)       # (1, n_kv, budget-window)
            past_idx = past_idx[0]                        # (n_kv, budget-window)
            past_kept = kept[:, :-W]
            sel_past = torch.gather(past_kept, 1, past_idx)          # (n_kv, budget-W)
            recent = kept[:, -W:]
            kept = torch.cat([sel_past, recent], dim=1)             # (n_kv, budget)
            kept, _ = kept.sort(dim=1)
        st.kept = kept
        kept_qh_list.append(kept[kv_of_h])                # (n_qh, L_r) per q-head

    # --- attention over the kept sets, BATCHED into one launch (kept is per-kv-
    #     head, expanded to per-q-head). Fused streams the cache (no gather);
    #     eager gather+softmax fallback for CPU/no-triton. --------------------
    if _HAS_KERNEL and query.is_cuda:
        cnts = torch.tensor([k.shape[1] for k in kept_qh_list], device=dev,
                            dtype=torch.int32)
        cap = int(cnts.max())
        tok = torch.zeros(R, n_qh, cap, device=dev, dtype=torch.int32)
        for r, kp in enumerate(kept_qh_list):
            tok[r, :, :kp.shape[1]] = kp.to(torch.int32)
        token_cnt = cnts[:, None].expand(R, n_qh).contiguous()
        sparse_qh_token_decode_batched(query[:R, :n_qh].contiguous(), key_cache,
                                       value_cache, block_table[:R].to(torch.int32),
                                       tok, token_cnt, scale, output[:R, :n_qh])
    else:
        for r in range(R):
            blocks = block_table[r].to(torch.long)
            kept_qh = kept_qh_list[r]                     # (n_qh, L_r)
            Kh = _gather_qh_pos(key_cache, blocks, kept_qh, block_size).float()
            Vh = _gather_qh_pos(value_cache, blocks, kept_qh, block_size).float()
            logits = torch.einsum("hd,hld->hl", query[r].float(), Kh) * scale
            probs = torch.softmax(logits, dim=-1)
            out = torch.einsum("hl,hld->hd", probs, Vh)
            output[r, :n_qh].copy_(out.to(output.dtype))

    # bound resident state to the active batch (avoid the finished-seq leak)
    if prune:
        active = {int(block_table[r, 0]) for r in range(R)}
        for k in [k for k in state if k not in active]:
            del state[k]
