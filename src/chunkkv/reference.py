"""Ground-truth ChunkKV selection, pure torch. Faithful reimplementation of
kvpress ChunkKVPress.compress composed with SnapKVPress.score (the official
ChunkKV code, third_party/kvpress: presses/chunkkv_press.py + snapkv_press.py),
validated bitwise against the unmodified upstream classes in test_parity.py.

The seam is the POST-RoPE observation-window queries: upstream recomputes them
from hidden_states (get_prerope_query_states + RoPE at the last-W positions),
which equals the actual prefill queries our vLLM path captures directly.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def chunkkv_scores(query_win: torch.Tensor, keys: torch.Tensor,
                   window_size: int, kernel_size: int) -> torch.Tensor:
    """kvpress SnapKVPress.score (attentions=None path), given post-RoPE
    last-window queries. query_win (b, H, W, d) with H = q-heads; keys
    (b, n_kv, S, d). Returns (b, n_kv, S) per-KV-head scores; the last W
    (observation window) positions are padded with the global max so the
    window is never pruned (snapkv_press.py:103)."""
    b, H, W, d = query_win.shape
    _, n_kv, k_len, _ = keys.shape
    assert W == window_size and H % n_kv == 0
    groups = H // n_kv

    # snapkv_press.py:61-62 -- repeat_kv + scaled QK^T
    key_states = keys.repeat_interleave(groups, dim=1)          # (b, H, S, d)
    attn = torch.matmul(query_win, key_states.transpose(2, 3)) / math.sqrt(d)
    # snapkv_press.py:63-65 -- causal mask inside the window
    mask = torch.ones_like(attn) * float("-inf")
    mask = torch.triu(mask, diagonal=k_len - window_size + 1)
    attn = attn + mask
    # snapkv_press.py:66-67 -- fp32 softmax over ALL keys, then drop window cols
    attn = torch.softmax(attn, dim=-1, dtype=torch.float32).to(query_win.dtype)
    attn = attn[..., :-window_size]
    # snapkv_press.py:95-96 -- mean over window queries + avg pooling
    scores = attn.mean(dim=-2)                                   # (b, H, S-W)
    scores = F.avg_pool1d(scores, kernel_size=kernel_size,
                          padding=kernel_size // 2, stride=1)
    # snapkv_press.py:99-100 -- per-GQA-group mean -> per-KV-head
    scores = scores.view(b, n_kv, groups, k_len - window_size).mean(2)
    # snapkv_press.py:103 -- pad the window back with the global max
    scores = F.pad(scores, (0, window_size), value=scores.max().item())
    return scores


@torch.no_grad()
def chunkkv_chunk_topk(scores: torch.Tensor, chunk_length: int,
                       n_chunks_kept: int) -> torch.Tensor:
    """kvpress ChunkKVPress.compress steps 2-4: pool per-KV-head scores to
    contiguous chunks (SUM over KV heads -> MEAN over chunk tokens; trailing
    partial chunk = mean over its tokens), keep the top-n chunks, return the
    kept TOKEN indices sorted ascending. Selection is SHARED across all KV
    heads (chunkkv_press.py:89 sums over the head dim; :108 uses batch row 0).
    scores (1, n_kv, S) -> (L,) int64."""
    _, _, kv_len = scores.shape
    C = chunk_length
    num_complete = kv_len // C
    rem = kv_len % C
    assert num_complete >= 1, f"kv_len {kv_len} shorter than one chunk ({C})"

    main = scores[..., : num_complete * C]
    main_chunk = main.sum(dim=1).view(-1, num_complete, C).mean(dim=-1)
    if rem > 0:
        rc = scores[..., -rem:].sum(dim=1).mean(dim=-1, keepdim=True)
        chunk_scores = torch.cat([main_chunk, rc], dim=-1)       # (1, n_chunks)
    else:
        chunk_scores = main_chunk
    n_chunks_kept = min(n_chunks_kept, chunk_scores.shape[-1])
    top = chunk_scores.topk(n_chunks_kept, dim=-1)

    idx = []
    for ci in top.indices[0]:
        if ci < num_complete:
            s = int(ci) * C
            idx.append(torch.arange(s, s + C, device=scores.device))
        else:                                    # trailing partial chunk
            idx.append(torch.arange(num_complete * C, kv_len,
                                    device=scores.device))
    return torch.cat(idx).sort()[0]


@torch.no_grad()
def chunkkv_compress(query_win: torch.Tensor, keys: torch.Tensor,
                     values: torch.Tensor, compression_ratio: float,
                     chunk_length: int, window_size: int, kernel_size: int):
    """Full upstream ChunkKVPress.compress mirror for the parity gate:
    compression_ratio semantics (n_kept = max(1, int(n_chunks*(1-cr))),
    chunkkv_press.py:103). Returns (keys_c, values_c, kept_idx)."""
    kv_len = keys.shape[2]
    C = chunk_length
    num_complete = kv_len // C
    rem = kv_len % C
    scores = chunkkv_scores(query_win, keys, window_size, kernel_size)
    n_kept = max(1, int((num_complete + (rem > 0)) * (1 - compression_ratio)))
    kept = chunkkv_chunk_topk(scores, C, n_kept)
    idx = kept.view(1, 1, -1, 1).expand(keys.shape[0], keys.shape[1], -1,
                                        keys.shape[3])
    return keys.gather(2, idx), values.gather(2, idx), kept
