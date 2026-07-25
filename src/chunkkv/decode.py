"""ChunkKV one-time prompt compression over the vLLM paged KV cache.

Faithful to kvpress ChunkKVPress(SnapKVPress) (see src/chunkkv/reference.py):
at the first decode we score the prompt with the seeded observation window,
pool to chunks, and freeze the kept prompt positions -- ONE shared set for all
heads of the layer (upstream sums scores over the KV-head dim). Decode then
attends kept-prompt + all generated tokens -> genuinely sparse. Fixed-budget
mapping: n_chunks_kept = max(1, budget // chunk_length), so attended tokens
per KV head <= budget always (DOF/fairness axis: reads per KV head).
State keyed by the sequence's first two physical blocks (contract of
src/snapkv/decode.py).
"""
from __future__ import annotations

from typing import Dict, Optional

import torch

from .config import ChunkKVConfig
from .reference import chunkkv_chunk_topk, chunkkv_scores

try:                                    # fused Triton token attention (GPU)
    from sparse_kernels.qh_decode import sparse_qh_token_decode_batched
    _HAS_KERNEL = True
except Exception:                       # noqa: BLE001 (CPU tests / no triton)
    _HAS_KERNEL = False


# --------------------------------------------------------------------------- #
# achieved-workload accounting (same convention as src/pariskv, src/magicpig)  #
# --------------------------------------------------------------------------- #
_WL = {"attended": 0, "steps": 0, "kept_prompt": 0, "n_prompts": 0}


def reset_workload() -> None:
    for k in _WL:
        _WL[k] = 0


def get_workload() -> Optional[dict]:
    if _WL["steps"] == 0:
        return None
    return {
        "attended_per_head_mean": round(_WL["attended"] / _WL["steps"], 2),
        "kept_prompt_per_head_mean": round(
            _WL["kept_prompt"] / max(1, _WL["n_prompts"]), 2),
        "decode_steps": _WL["steps"],
        "_note": "attended = kept chunks + generated, IDENTICAL for every KV "
                 "head (ChunkKV selection is shared across heads); per "
                 "(row, layer, step).",
    }


class ChunkKVSeqState:
    __slots__ = ("fb1", "kept_prompt", "win_q", "prompt_len")

    def __init__(self, fb1):
        self.fb1 = fb1
        self.kept_prompt = None    # (L,) frozen prompt positions, SHARED across heads
        self.win_q = None          # (n_qh, window, d) last-window prompt queries
        self.prompt_len = None


def _gather_kvh(cache: torch.Tensor, blocks: torch.Tensor, pos: torch.Tensor,
                block_size: int) -> torch.Tensor:
    """cache (nb, block, n_kv, d); pos (L,) logical -> (n_kv, L, d)."""
    blk = blocks[pos // block_size]                     # (L,)
    off = pos % block_size
    return cache[blk, off].permute(1, 0, 2)             # (n_kv, L, d)


@torch.no_grad()
def chunkkv_seed_window(state: Dict[int, ChunkKVSeqState], query: torch.Tensor,
                        m, cfg: ChunkKVConfig) -> None:
    """Seed each sequence's observation window with its trailing `window`
    prompt queries (post-RoPE), at a prefill step. query: (num_tokens, n_qh, d)."""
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
            st = ChunkKVSeqState(fb1)
            state[fb0] = st
        st.win_q = query[max(s, e - W):e].transpose(0, 1).contiguous()  # (n_qh,n<=W,d)


@torch.no_grad()
def chunkkv_sparse_decode(state: Dict[int, ChunkKVSeqState], query: torch.Tensor,
                          kv_cache: torch.Tensor, m, output: torch.Tensor,
                          scale: float, cfg: ChunkKVConfig) -> None:
    key_cache, value_cache = kv_cache.unbind(1)         # (nb, block, n_kv, d)
    nb, block_size, n_kv, d = key_cache.shape
    R = m.seq_lens.shape[0]
    n_qh = query.shape[1]
    groups = n_qh // n_kv
    dev = query.device
    W = cfg.window_size
    B = cfg.budget
    C = cfg.chunk_length
    block_table = m.block_table
    seq_list = m.seq_lens[:R].tolist()                   # single GPU->CPU sync

    kept_list = []                                        # per row (L_r,) shared
    for r in range(R):
        S = seq_list[r]
        blocks = block_table[r].to(torch.long)
        fb0 = int(blocks[0]); fb1 = int(blocks[1]) if blocks.numel() > 1 else -1
        st = state.get(fb0)
        if st is None or st.fb1 != fb1:
            st = ChunkKVSeqState(fb1)
            state[fb0] = st

        # first decode -> compress the prompt; also rebuild if the sequence was
        # preempted+recomputed (seq_len reset below the frozen prompt_len).
        if st.kept_prompt is None or (st.prompt_len is not None and st.prompt_len >= S):
            P = S - 1        # current token is the first generated one
            if P <= B or st.win_q is None:
                keep = P if P <= B else B
                st.kept_prompt = torch.arange(P - keep, P, device=dev)
            else:
                pos_all = torch.arange(P, device=dev)
                Kp = _gather_kvh(key_cache, blocks, pos_all, block_size).float()
                win = st.win_q.unsqueeze(0).float()      # (1, n_qh, win_len, d)
                if win.shape[2] < W:                     # pad an under-filled window
                    pad = win[:, :, :1, :].expand(-1, -1, W - win.shape[2], -1)
                    win = torch.cat([pad, win], dim=2)
                scores = chunkkv_scores(win, Kp.unsqueeze(0), W,
                                        cfg.kernel_size)          # (1, n_kv, P)
                st.kept_prompt = chunkkv_chunk_topk(scores, C, max(1, B // C))
            st.prompt_len = P
            _WL["kept_prompt"] += int(st.kept_prompt.numel())
            _WL["n_prompts"] += 1

        # kept = frozen prompt chunks (shared) + all generated tokens [prompt_len:S)
        gen = torch.arange(st.prompt_len, S, device=dev)
        kept_list.append(torch.cat([st.kept_prompt, gen]))          # (L_r,)
        _WL["attended"] += int(st.kept_prompt.numel()) + int(gen.numel())
        _WL["steps"] += 1

    if _HAS_KERNEL and query.is_cuda:
        # BATCHED attention: the shared kept set is expanded to every q-head and
        # streamed in ONE token-kernel launch (contract of src/snapkv).
        cnts = torch.tensor([k.numel() for k in kept_list], device=dev,
                            dtype=torch.int32)
        cap = int(cnts.max())
        tok = torch.zeros(R, n_qh, cap, device=dev, dtype=torch.int32)
        for r, kp in enumerate(kept_list):
            tok[r, :, :kp.numel()] = kp.to(torch.int32).unsqueeze(0)
        token_cnt = cnts[:, None].expand(R, n_qh).contiguous()
        sparse_qh_token_decode_batched(query[:R, :n_qh].contiguous(), key_cache,
                                       value_cache, block_table[:R].to(torch.int32),
                                       tok, token_cnt, scale, output[:R, :n_qh])
    else:
        for r in range(R):
            blocks = block_table[r].to(torch.long)
            kept = kept_list[r]
            Kk = _gather_kvh(key_cache, blocks, kept, block_size).float()
            Vk = _gather_kvh(value_cache, blocks, kept, block_size).float()
            qg = query[r].float().view(n_kv, groups, d)
            logits = torch.einsum("hgd,hld->hgl", qg, Kk) * scale
            probs = torch.softmax(logits, dim=-1)
            out = torch.einsum("hgl,hld->hgd", probs, Vk).reshape(n_qh, d)
            output[r, :n_qh].copy_(out.to(output.dtype))

    active = {int(block_table[r, 0]) for r in range(R)}
    for k in [k for k in state if k not in active]:
        del state[k]
