"""Ground-truth RocketKV selection, pure torch -- a LINE-BY-LINE transcription of
the official NVlabs/RocketKV implementation (commit 63637c8), used as the parity
oracle for the paged vLLM backend in decode.py.

Sources (paths relative to baselines/RocketKV/):
  pipeline/inf_stream_llm/infllm_utils.py:135-158        -> rocket_params()
  pipeline/inf_stream_llm/inf_llm/attention/rocket.py:218-219,247 -> hsa_shape()
  pipeline/inf_stream_llm/inf_llm/attention/rocket.py:161-191     -> stage1_snapkvpp()
  pipeline/inf_stream_llm/inf_llm/attention/rocket.py:198-273     -> stage2_hsa_select()

GRANULARITY NOTE (the load-bearing fact, provable from rocket.py:252-268):
the stage-2 approximate score QK_hat is computed PER CHUNK and then broadcast to
every token of the chunk (`repeat(...,chunk_size).reshape(...)`), so s_hat is
CONSTANT within a chunk. torch.topk over the token axis of a chunk-constant
vector therefore returns exactly the tokens of the top ceil(k2/chunk_size)
chunks (the tie-break only decides WHICH members of the single boundary chunk
are taken). RocketKV's stage-2 selection is thus BLOCK-structured with block =
chunk_size = ceil(sqrt(c2)) (typically 2-4 tokens), over the stage-1 COMPACTED
key array -- not a free per-token scatter.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Budget decomposition -- infllm_utils.py:135-158 (paper 3.6)                   #
# --------------------------------------------------------------------------- #
def rocket_params(max_seq_len: int, token_budget: int, max_new_tokens: int,
                  r_override: Optional[float] = None) -> dict:
    """Transcription of infllm_utils.compress() for method='rocket'.

    max_seq_len is the record's prompt length + max_new_tokens (infllm_utils.py:
    208). Returns the derived stage knobs.
    """
    assert token_budget >= 16                                    # :137
    c = max(1.0, float(max_seq_len) / token_budget)              # :143
    r = r_override if r_override is not None else min(0.2 + math.log2(c) * 0.06, 0.8)   # :151
    tcb = int(float(max_seq_len) / (c ** r))                     # :152
    tcb = max(tcb, min(2 * max_new_tokens, max_seq_len))         # :153
    prompt_budget = tcb - max_new_tokens                         # :154
    topk = int(token_budget // 2)                                # :155
    c2 = max(1.0, float(tcb) / token_budget)                     # :156
    return {"prompt_budget": prompt_budget, "topk": topk,
            "compression_ratio": c2, "token_capacity_budget": tcb,
            "r": r, "c": c}


def hsa_shape(compression_ratio: float, head_dim: int) -> tuple[int, int]:
    """(chunk_size, k1) -- rocket.py:218-219 (sequence dim) and :247 (head dim)."""
    chunk_size = math.ceil(math.sqrt(compression_ratio))         # :218
    chunk_size = chunk_size if chunk_size <= compression_ratio else 1   # :219
    k1 = int(head_dim * chunk_size / compression_ratio)          # :247
    return chunk_size, k1


# --------------------------------------------------------------------------- #
# Stage 1: SnapKV++ permanent eviction -- rocket.py:161-191                     #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def stage1_snapkvpp(h_q_observe: torch.Tensor, h_k: torch.Tensor,
                    prompt_budget: int, window_size: int = 32,
                    kernel_size: int = 63) -> torch.Tensor:
    """h_q_observe (b, n_qh, obs, d) = the post-RoPE prompt queries of the
    observation window (rocket.py:164-165 already applied, since those are the
    only prompt queries the official code ever reads); h_k (b, n_kv, len_k, d).

    Returns kept prompt positions (b, n_kv, prompt_budget), ascending: the
    top-(prompt_budget - window) scored past positions (sorted, rocket.py:184)
    followed by the trailing `window` positions (rocket.py:189-190).

    No-op semantics: the caller only invokes this when len_k > prompt_budget
    (rocket.py:163).
    """
    b, n_qh, obs, dim_head = h_q_observe.shape
    n_kv, len_k = h_k.shape[1], h_k.shape[2]
    groups = n_qh // n_kv
    assert obs == min(window_size, len_k)                        # :164
    h_k2 = h_k.repeat_interleave(groups, dim=1)                  # :155 repeat_kv

    dev = h_q_observe.device
    dist = (torch.arange(0, obs, device=dev)[:, None]
            - torch.arange(0, len_k, device=dev)[None, :]
            + len_k - obs)                                       # :166
    attention_mask = dist >= 0                                   # :167
    score = torch.matmul(h_q_observe, h_k2.transpose(-1, -2)) / math.sqrt(dim_head)  # :168
    score = torch.masked_fill(                                   # :169-173
        score, attention_mask.view(1, 1, obs, len_k) == False,
        torch.scalar_tensor(float("-inf"), device=score.device, dtype=score.dtype))
    score = torch.nn.functional.softmax(score, dim=-1)           # :174
    score = torch.masked_fill(                                   # :176-180
        score, attention_mask.view(1, 1, obs, len_k) == False,
        torch.scalar_tensor(0, device=score.device, dtype=score.dtype))
    score = score[:, :, -obs:, :-obs].sum(dim=-2)                # :181  (b,n_qh,len_k-obs)
    score = score.view(b, n_kv, -1, len_k - obs).sum(dim=2)      # :182  GQA-group sum
    score = F.max_pool1d(score, kernel_size=kernel_size,
                         padding=kernel_size // 2, stride=1)     # :183
    indices = score.topk(prompt_budget - obs, dim=-1).indices.sort().values   # :184
    recent = torch.arange(len_k - obs, len_k, device=dev)
    recent = recent.view(1, 1, obs).expand(b, n_kv, obs)         # :189-190
    return torch.cat([indices, recent], dim=-1)                  # (b, n_kv, prompt_budget)


# --------------------------------------------------------------------------- #
# Stage 2: hybrid sparse attention selection -- rocket.py:198-273               #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def stage2_hsa_select(Q: torch.Tensor, K: torch.Tensor, chunk_size: int, k1: int,
                      k2: int) -> torch.Tensor:
    """One decode step's stage-2 top-k2, over the stage-1 COMPACTED key array.

    Q (b, n_kv, G, 1, d) queries; K (b, n_kv, 1, L, d) compacted keys (kept
    prompt + generated). Returns selected COMPACTED indices (b, n_kv, 1, 1, k)
    with k = min(k2, L), exactly as rocket.py:268 produces i2.

    Decode-only simplification, faithful and verified: with len_q == 1 the
    causal mask of rocket.py:200-202 is all-True over [0, L), so the two
    masked_fill/where steps (:258, :271) are no-ops. Everything else is the
    official arithmetic, in the official dtype.
    """
    b, n_kv, G, len_q, d = Q.shape
    assert len_q == 1, "decode-step selection only"
    len_k = K.shape[-2]

    sign = (Q.sum(dim=2, keepdim=True) > 0)                      # :214
    sign = sign + (~sign) * -1
    max_key = K * sign                                           # :215
    positive_query = Q * sign                                    # :216

    padding_length = chunk_size - ((len_k - 1) % chunk_size + 1)  # :222
    if padding_length:                                           # :223-233
        pad = torch.ones((max_key.shape[0], max_key.shape[1], max_key.shape[2],
                          padding_length, max_key.shape[4]),
                         device=max_key.device, dtype=max_key.dtype) \
            * torch.tensor(torch.finfo(max_key.dtype).min)
        max_key = torch.cat([max_key, pad], dim=-2)
    chunk_max_key = max_key.reshape(                             # :236-243
        max_key.shape[0], max_key.shape[1], max_key.shape[2],
        max_key.shape[3] // chunk_size, chunk_size, max_key.shape[4]).amax(dim=-2)

    absQ = torch.abs(Q)                                          # :248
    i1 = torch.topk(absQ.mean(dim=2, keepdim=True), k1, dim=-1).indices   # :249
    Q_hat = _gather(positive_query, -1, i1)                      # :250
    K_hat = _gather(chunk_max_key, -1, i1)
    QK_hat = Q_hat @ K_hat.transpose(-1, -2)                     # :251
    QK_hat = QK_hat.unsqueeze(-1).repeat(1, 1, 1, 1, 1, chunk_size).reshape(
        QK_hat.shape[0], QK_hat.shape[1], QK_hat.shape[2], QK_hat.shape[3],
        -1)[:, :, :, :, :len_k]                                  # :252-257
    scale = torch.sqrt(                                          # :259-263
        Q.shape[-1] * torch.abs(Q_hat).sum(dim=-1, keepdim=True)
        / absQ.sum(dim=-1, keepdim=True))
    s_hat = torch.softmax(QK_hat / scale, dim=-1)                # :208-209, :264

    k = min(k2, len_k)                                           # :267
    return torch.topk(s_hat.mean(dim=2, keepdim=True), k, dim=-1).indices   # :268


def _gather(t: torch.Tensor, dim: int, i: torch.Tensor) -> torch.Tensor:
    """rocket.py:204-206, verbatim."""
    dim += (dim < 0) * t.ndim
    return t.gather(dim, i.expand(*t.shape[:dim], i.shape[dim], *t.shape[dim + 1:]))
