"""Ground-truth R-KV compression step, pure torch (engine-independent).

Faithful reimplementation of R1KV.update_kv + cal_similarity +
compute_attention_scores (rkv/compression/r1_kv.py, rkv/utils.py in the official
repo). Validated BITWISE against the official code in test_parity.py (the official
code is run from scratch_rkv_ref/, never copied here). See ours_doc/RKV_SPEC.md.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def compute_attention_scores(query: torch.Tensor, key: torch.Tensor,
                             pooling: str = "max") -> torch.Tensor:
    """Q@K^T/sqrt(d); GQA -> pool over the query group (default MAX).
    query (b,qh,ql,d), key (b,kvh,S,d) -> (b,kvh,ql,S)."""
    b, qh, ql, d = query.shape
    kvh = key.shape[1]
    g = qh // kvh
    if g == 1:
        return torch.matmul(query, key.transpose(2, 3)) / math.sqrt(d)
    query = query.view(b, kvh, g, ql, d)
    key = key.unsqueeze(2)
    attn = torch.matmul(query, key.transpose(3, 4)) / math.sqrt(d)   # (b,kvh,g,ql,S)
    if pooling == "mean":
        return attn.mean(dim=2)
    if pooling == "max":
        return attn.max(dim=2).values
    raise ValueError(f"pooling {pooling} not supported")


def cal_similarity(key: torch.Tensor, threshold: float = 0.5,
                   retain_ratio: float = 0.1,
                   retain_direction: str = "last") -> torch.Tensor:
    """Redundancy each token RECEIVES. key (b,kvh,S,d) -> (b,kvh,S)."""
    _, _, seq_len, _ = key.shape
    k_norm = key / (key.norm(dim=-1, keepdim=True) + 1e-8)
    similarity_cos = torch.matmul(k_norm, k_norm.transpose(-1, -2))
    diag = torch.eye(seq_len, dtype=torch.bool, device=key.device)
    similarity_cos.masked_fill_(diag.view(1, 1, seq_len, seq_len), 0.0)

    similarity_mask = similarity_cos > threshold
    k = max(1, int(seq_len * retain_ratio))
    indices = torch.where(
        similarity_mask,
        torch.arange(seq_len, device=similarity_mask.device).view(1, 1, 1, seq_len),
        torch.zeros_like(similarity_mask, dtype=torch.long),
    )
    if retain_direction == "last":
        similarity_retain = torch.max(indices, dim=-1)[0]
    elif retain_direction == "first":
        similarity_retain = torch.min(indices, dim=-1)[0]
    elif retain_direction == "last_percent":
        similarity_retain = torch.topk(indices, k=k, dim=-1)[0][:, :, 0]
    elif retain_direction == "first_percent":
        similarity_retain = torch.topk(indices, k=k, dim=-1, largest=False)[0][:, :, -1]
    else:
        raise ValueError("retain_direction not supported")
    similarity_cos.scatter_(-1, similarity_retain.unsqueeze(-1), 0)
    return similarity_cos.mean(dim=-2).softmax(dim=-1)


@torch.no_grad()
def cal_similarity_tiled(key: torch.Tensor, threshold: float = 0.5,
                        retain_ratio: float = 0.1, retain_direction: str = "last",
                        tile: int = 2048) -> torch.Tensor:
    """Memory-bounded cal_similarity: numerically identical (same ops, summed in
    row tiles) but peaks at O(kvh * tile * S) instead of O(kvh * S^2). Needed for
    the first (full-prompt) compaction on RULER/LongBench. Supports the "last" /
    "first" retain_direction (the argmax/argmin-over-similar-partner variants;
    r1_kv uses "last")."""
    b, kvh, S, d = key.shape
    if S <= tile:
        return cal_similarity(key, threshold, retain_ratio, retain_direction)
    if retain_direction not in ("last", "first"):
        raise ValueError(f"tiled path supports last/first, got {retain_direction}")
    k_norm = key / (key.norm(dim=-1, keepdim=True) + 1e-8)          # (b,kvh,S,d)
    ar = torch.arange(S, device=key.device)
    col_sum = torch.zeros(b, kvh, S, dtype=torch.float32, device=key.device)
    for a in range(0, S, tile):
        z = min(a + tile, S)
        C = torch.matmul(k_norm[:, :, a:z, :], k_norm.transpose(-1, -2))  # (b,kvh,t,S)
        # zero diagonal entries (global row i -> column i)
        rows = torch.arange(a, z, device=key.device)
        C[:, :, torch.arange(z - a, device=key.device), rows] = 0.0
        mask = C > threshold
        idx = torch.where(mask, ar.view(1, 1, 1, S),
                          torch.zeros_like(mask, dtype=torch.long))
        retain = idx.max(dim=-1)[0] if retain_direction == "last" else idx.min(dim=-1)[0]
        C.scatter_(-1, retain.unsqueeze(-1), 0.0)
        col_sum += C.sum(dim=-2).float()
    return (col_sum / S).softmax(dim=-1)


@torch.no_grad()
def rkv_scores(key: torch.Tensor, query: torch.Tensor, budget: int,
               window_size: int = 8, kernel_size: int = 7, mix_lambda: float = 0.07,
               retain_ratio: float = 0.1, retain_direction: str = "last",
               tile: int = 2048):
    """Return (final_score, kept_past_indices) over the PAST keys [:S-window].
    final = importance*lambda - redundancy*(1-lambda); topk(budget-window).
    key (b,kvh,S,d), query (b,qh,window..,d). `tile` bounds the redundancy memory
    for large S (identical result; untiled when S<=tile)."""
    attn_weights = compute_attention_scores(query, key)
    imp = (F.softmax(attn_weights[:, :, -window_size:, :-window_size], dim=-1,
                     dtype=torch.float32)
           .mean(dim=-2).to(query.dtype))
    imp = F.max_pool1d(imp, kernel_size=kernel_size, padding=kernel_size // 2, stride=1)
    red = cal_similarity_tiled(key, retain_ratio=retain_ratio,
                               retain_direction=retain_direction,
                               tile=tile)[:, :, :-window_size]
    final = imp * mix_lambda - red * (1 - mix_lambda)
    idx = final.topk(budget - window_size, dim=-1).indices          # (b,kvh,budget-window)
    return final, idx


@torch.no_grad()
def rkv_update_kv(key: torch.Tensor, query: torch.Tensor, value: torch.Tensor,
                  budget: int, window_size: int = 8, kernel_size: int = 7,
                  mix_lambda: float = 0.07, retain_ratio: float = 0.1,
                  retain_direction: str = "last", tile: int = 2048):
    """Faithful R1KV.update_kv: compress (key,value) to `budget` tokens per
    (b,kvh). Returns (key_c, value_c, past_idx). No-op (returns inputs) if
    S < budget."""
    head_dim = query.shape[-1]
    S = key.shape[-2]
    if S < budget:
        return key, value, None
    _, idx = rkv_scores(key, query, budget, window_size, kernel_size, mix_lambda,
                        retain_ratio, retain_direction, tile)
    idxe = idx.unsqueeze(-1).expand(-1, -1, -1, head_dim)
    k_past = key[:, :, :-window_size, :].gather(dim=2, index=idxe)
    v_past = value[:, :, :-window_size, :].gather(dim=2, index=idxe)
    k_cur = key[:, :, -window_size:, :]
    v_cur = value[:, :, -window_size:, :]
    return torch.cat([k_past, k_cur], dim=2), torch.cat([v_past, v_cur], dim=2), idx
