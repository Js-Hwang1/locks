"""Ground-truth SnapKV selection, pure torch. Faithful reimplementation of
SnapKVCluster.update_kv (baselines/SnapKV/snapkv/monkeypatch/snapkv_utils.py),
validated bitwise in test_parity.py.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def snapkv_past_scores(query: torch.Tensor, key: torch.Tensor, window_size: int,
                       kernel_size: int, pooling: str) -> torch.Tensor:
    """Pooled observation-window importance over the PAST keys [:S-window].
    query, key both (b, H, S, d) (KV already repeated to q-heads). -> (b,H,S-window).
    """
    head_dim = query.shape[-1]
    attn_weights = torch.matmul(query[..., -window_size:, :],
                                key.transpose(2, 3)) / math.sqrt(head_dim)
    mask = torch.full((window_size, window_size),
                      torch.finfo(attn_weights.dtype).min, device=attn_weights.device)
    mask_cond = torch.arange(mask.size(-1), device=attn_weights.device)
    mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
    attn_weights[:, :, -window_size:, -window_size:] += mask[None, None, :, :]
    attn_weights = nn.functional.softmax(attn_weights, dim=-1,
                                         dtype=torch.float32).to(query.dtype)
    attn_weights_sum = attn_weights[:, :, -window_size:, :-window_size].sum(dim=-2)
    if pooling == "avgpool":
        return F.avg_pool1d(attn_weights_sum, kernel_size=kernel_size,
                            padding=kernel_size // 2, stride=1)
    if pooling == "maxpool":
        return F.max_pool1d(attn_weights_sum, kernel_size=kernel_size,
                            padding=kernel_size // 2, stride=1)
    raise ValueError(f"pooling {pooling} not supported")


@torch.no_grad()
def snapkv_update_kv(key: torch.Tensor, query: torch.Tensor, value: torch.Tensor,
                     budget: int, window_size: int = 32, kernel_size: int = 5,
                     pooling: str = "avgpool"):
    """Faithful SnapKVCluster.update_kv. key/query/value (b,H,S,d) (H = q-heads,
    KV repeated). Returns (key_c, value_c, past_idx); no-op if S < budget."""
    head_dim = query.shape[-1]
    q_len = query.shape[-2]
    if q_len < budget:
        return key, value, None
    attn_cache = snapkv_past_scores(query, key, window_size, kernel_size, pooling)
    indices = attn_cache.topk(budget - window_size, dim=-1).indices     # (b,H,B-window)
    idxe = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
    k_past = key[:, :, :-window_size, :].gather(dim=2, index=idxe)
    v_past = value[:, :, :-window_size, :].gather(dim=2, index=idxe)
    k_cur = key[:, :, -window_size:, :]
    v_cur = value[:, :, -window_size:, :]
    return (torch.cat([k_past, k_cur], dim=2),
            torch.cat([v_past, v_cur], dim=2), indices)
