"""SnapKV one-time prompt compression over the vLLM paged KV cache.

Faithful to SnapKVCluster (per QUERY-head selection: the official repeats KV to
q-heads before scoring). At the first decode we score the prompt with the seeded
observation window and freeze the kept prompt positions per q-head (top-(budget-
window) + last window = budget); decode then attends only the kept prompt + all
generated tokens -> genuinely sparse, speed-comparable to Quest. State keyed by
the sequence's first two physical blocks. See src/snapkv/reference.py.
"""
from __future__ import annotations

import math
from typing import Dict

import torch

from .config import SnapKVConfig
from .reference import snapkv_past_scores

try:                                    # fused Triton token attention (GPU)
    from sparse_kernels.qh_decode import sparse_qh_token_decode_batched
    _HAS_KERNEL = True
except Exception:                       # noqa: BLE001 (CPU tests / no triton)
    _HAS_KERNEL = False


class SnapKVSeqState:
    __slots__ = ("fb1", "kept_prompt", "win_q", "prompt_len")

    def __init__(self, fb1):
        self.fb1 = fb1
        self.kept_prompt = None    # (n_qh, budget) frozen prompt positions per q-head
        self.win_q = None          # (n_qh, window, d) last-window prompt queries
        self.prompt_len = None


def _gather_qh(cache: torch.Tensor, blocks: torch.Tensor, pos: torch.Tensor,
               kv_of_h: torch.Tensor, block_size: int) -> torch.Tensor:
    """cache (nb, block, n_kv, d); pos (n_qh, L) logical, kv_of_h (n_qh,)
    -> (n_qh, L, d) reading each q-head's kv-head slice."""
    blk = blocks[pos // block_size]                    # (n_qh, L)
    off = pos % block_size
    h = kv_of_h.view(-1, 1)                             # (n_qh, 1)
    return cache[blk, off, h]                           # (n_qh, L, d)


@torch.no_grad()
def snapkv_seed_window(state: Dict[int, SnapKVSeqState], query: torch.Tensor,
                       m, cfg: SnapKVConfig) -> None:
    """Seed each sequence's observation window with its trailing `window` prompt
    queries (post-RoPE), at a prefill step. query: (num_tokens, n_qh, d)."""
    qsl = getattr(m, "query_start_loc", None)
    if qsl is None:
        return
    qsl = qsl.tolist()
    bt = m.block_table
    W = cfg.window_size
    for r in range(len(qsl) - 1):
        s, e = qsl[r], qsl[r + 1]
        if e <= s:
            continue
        fb0 = int(bt[r, 0]); fb1 = int(bt[r, 1]) if bt.shape[1] > 1 else -1
        st = state.get(fb0)
        if st is None or st.fb1 != fb1:
            st = SnapKVSeqState(fb1)
            state[fb0] = st
        st.win_q = query[max(s, e - W):e].transpose(0, 1).contiguous()   # (n_qh,n<=W,d)


@torch.no_grad()
def snapkv_sparse_decode(state: Dict[int, SnapKVSeqState], query: torch.Tensor,
                         kv_cache: torch.Tensor, m, output: torch.Tensor,
                         scale: float, cfg: SnapKVConfig) -> None:
    key_cache, value_cache = kv_cache.unbind(1)         # (nb, block, n_kv, d)
    nb, block_size, n_kv, d = key_cache.shape
    R = m.seq_lens.shape[0]
    n_qh = query.shape[1]
    groups = n_qh // n_kv
    dev = query.device
    kv_of_h = torch.arange(n_qh, device=dev) // groups
    W = cfg.window_size
    B = cfg.budget
    block_table = m.block_table
    seq_list = m.seq_lens[:R].tolist()                   # single GPU->CPU sync

    # --- per-row state management + kept-set build (kept is per-sequence state;
    #     the expensive attention is batched into ONE launch after the loop). ---
    kept_list = []                                        # per row (n_qh, L_r)
    for r in range(R):
        S = seq_list[r]
        blocks = block_table[r].to(torch.long)
        fb0 = int(blocks[0]); fb1 = int(blocks[1]) if blocks.numel() > 1 else -1
        st = state.get(fb0)
        if st is None or st.fb1 != fb1:
            st = SnapKVSeqState(fb1)
            state[fb0] = st

        # first decode -> compress the prompt; also rebuild if the sequence was
        # preempted+recomputed (seq_len reset below the frozen prompt_len).
        if st.kept_prompt is None or (st.prompt_len is not None and st.prompt_len >= S):
            # compress the prompt [0:P) (P = S-1, current tok is first generated).
            P = S - 1
            pos_all = torch.arange(P, device=dev).unsqueeze(0).expand(n_qh, P)
            if P <= B or st.win_q is None:
                st.kept_prompt = pos_all if P <= B else pos_all[:, -B:].contiguous()
            else:
                Kp = _gather_qh(key_cache, blocks, pos_all, kv_of_h, block_size).float()
                win = st.win_q.unsqueeze(0).float()      # (1,n_qh,win_len,d)
                if win.shape[2] < W:                     # pad an under-filled window
                    pad = win[:, :, :1, :].expand(-1, -1, W - win.shape[2], -1)
                    win = torch.cat([pad, win], dim=2)
                scores = snapkv_past_scores(win, Kp.unsqueeze(0), W, cfg.kernel_size,
                                            cfg.pooling)          # (1,n_qh,P-window)
                idx = scores[0].topk(B - W, dim=-1).indices       # (n_qh, B-window)
                recent = torch.arange(P - W, P, device=dev).unsqueeze(0).expand(n_qh, W)
                st.kept_prompt = torch.cat([idx, recent], dim=1)  # (n_qh, B)
            st.prompt_len = P

        # kept = frozen prompt (per q-head) + all generated tokens [prompt_len:S)
        gen = torch.arange(st.prompt_len, S, device=dev).unsqueeze(0).expand(n_qh, -1)
        kept_list.append(torch.cat([st.kept_prompt, gen], dim=1))   # (n_qh, B + n_gen)

    if _HAS_KERNEL and query.is_cuda:
        # BATCHED attention: pad each row's kept set to (R, n_qh, cap) and stream
        # the cache in ONE token-kernel launch (no per-row gather+softmax).
        cnts = torch.tensor([k.shape[1] for k in kept_list], device=dev, dtype=torch.int32)
        cap = int(cnts.max())
        tok = torch.zeros(R, n_qh, cap, device=dev, dtype=torch.int32)
        for r, kp in enumerate(kept_list):
            tok[r, :, :kp.shape[1]] = kp.to(torch.int32)
        token_cnt = cnts[:, None].expand(R, n_qh).contiguous()
        sparse_qh_token_decode_batched(query[:R, :n_qh].contiguous(), key_cache,
                                       value_cache, block_table[:R].to(torch.int32),
                                       tok, token_cnt, scale, output[:R, :n_qh])
    else:
        for r in range(R):
            blocks = block_table[r].to(torch.long)
            kept = kept_list[r]
            Kk = _gather_qh(key_cache, blocks, kept, kv_of_h, block_size).float()
            Vk = _gather_qh(value_cache, blocks, kept, kv_of_h, block_size).float()
            logits = torch.einsum("hd,hld->hl", query[r].float(), Kk) * scale
            probs = torch.softmax(logits, dim=-1)
            out = torch.einsum("hl,hld->hd", probs, Vk)
            output[r, :n_qh].copy_(out.to(output.dtype))

    active = {int(block_table[r, 0]) for r in range(R)}
    for k in [k for k in state if k not in active]:
        del state[k]
