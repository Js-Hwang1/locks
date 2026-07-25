"""ShadowKV selection + reconstruction math core (pure torch; the parity oracle).

Line-by-line port of the OFFICIAL accuracy class
``baselines/ShadowKV/models/kv_cache.py::ShadowKVCache`` (whose own docstring at
:110 reads "only for accuracy measurement and understanding, not for efficiency"
-- i.e. it IS the reference for an accuracy study; the _CPU class differs only in
throughput plumbing plus the budget-scaled outlier count at :398).

Ported pieces, with the official line numbers they mirror:
    get_svd              kv_cache.py:195-213    rank-160 SVD of PRE-RoPE keys
    build_landmarks      kv_cache.py:236-277    chunking, outlier chunks, landmarks
    select_chunks        kv_cache.py:283-304    landmark scoring -> top-k chunks
    reconstruct_keys     kv_cache.py:314-328    low-rank rebuild of selected keys

Nothing here imports from src/locks; ShadowKV is fully independent.  Shapes keep
the official leading batch dim so test_parity.py can diff against the real class.
"""
from __future__ import annotations

import math
from typing import Tuple

import torch


# --------------------------------------------------------------------------- #
# (1) per-SEQUENCE low-rank basis of the PRE-RoPE key cache (get_svd, :195-213) #
# --------------------------------------------------------------------------- #
def get_svd(k_pre: torch.Tensor, rank: int, n_kv: int,
            head_dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """k_pre (b, n_kv, L, d) PRE-RoPE -> U (b, L, rank), SV (b, n_kv, rank, d).

    Official: reshape heads into one (L, n_kv*d) matrix, torch.svd, keep `rank`
    (:209-213).  U @ SV[h] rebuilds head h's pre-RoPE keys.
    """
    b = k_pre.shape[0]
    k_cache = k_pre.transpose(1, 2).reshape(b, -1, n_kv * head_dim)  # :199
    u, s, v = torch.svd(k_cache.float())                             # :209
    v = v.transpose(1, 2)                                            # :210
    U = u[:, :, :rank]                                               # :212
    SV = (torch.matmul(torch.diag_embed(s[:, :rank]), v[:, :rank])
          .view(b, -1, n_kv, head_dim).transpose(1, 2))              # :213
    return U.to(k_pre.dtype), SV.to(k_pre.dtype)


def lowrank_basis_gram(k_pre: torch.Tensor, rank: int, n_kv: int,
                       head_dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Algebraically IDENTICAL reformulation of get_svd used at run time.

    A full torch.svd of an (L, 1024) matrix at every layer is the dominant cost at
    long context, but the top-`rank` right-singular subspace is obtained exactly
    from an eigendecomposition of the small Gram matrix A^T A (1024x1024 for
    Llama), where A is the (L, n_kv*d) pre-RoPE matrix:
        A^T A = V diag(s^2) V^T   ->   V_r = top-rank eigenvectors, s = sqrt(evals)
        U = A V_r / s             SV = diag(s) V_r^T
    which are exactly the official u[:, :rank] and diag(s) v[:rank] (up to a
    per-component sign, which cancels in the product U @ SV that is all the
    reconstruction ever uses).  Keeping the SAME u / s*v split matters: the
    official stores both in the model dtype (bf16, kv_cache.py:206-213), so an
    unnormalized split would NOT reproduce its quantization.  Verified against
    get_svd in test_parity.py (check S2).
    """
    b = k_pre.shape[0]
    A = k_pre.transpose(1, 2).reshape(b, -1, n_kv * head_dim).float()
    G = A.transpose(1, 2) @ A                                   # (b, nd, nd)
    evals, evecs = torch.linalg.eigh(G)                         # ascending
    V_r = evecs[..., -rank:].flip(-1)                           # (b, nd, rank) descending
    s = evals[..., -rank:].flip(-1).clamp_min(0).sqrt()         # (b, rank)
    U = (A @ V_r) / s.unsqueeze(1).clamp_min(1e-6)              # == official u[:, :rank]
    SV = (s.unsqueeze(-1) * V_r.transpose(1, 2))                # == official diag(s) v[:rank]
    SV = SV.view(b, rank, n_kv, head_dim).transpose(1, 2)
    return U.to(k_pre.dtype), SV.to(k_pre.dtype)


# --------------------------------------------------------------------------- #
# (2) chunking / outliers / landmarks (prefill_kv_cache, :236-277)             #
# --------------------------------------------------------------------------- #
def build_landmarks(k_post: torch.Tensor, chunk_size: int, local_chunk: int,
                    outlier_chunk: int):
    """k_post (b, n_kv, L, d) EXACT post-RoPE keys -> landmark table.

    Returns (k_landmark, k_landmark_idx, outlier_chunk_idx, chunks, prefill_local):
      k_landmark      (b, n_kv, chunks-outlier_chunk, d)  per-chunk MEAN of EXACT keys
      k_landmark_idx  (b, n_kv, chunks-outlier_chunk)     original chunk indices
      outlier_chunk_idx (b, n_kv, outlier_chunk)          always-exact chunks
    """
    b, n_kv, L, d = k_post.shape
    chunks = L // chunk_size - local_chunk                      # :237
    prefill_local = L - chunks * chunk_size                     # :243

    ctx = k_post[:, :, :chunks * chunk_size].view(
        b, n_kv, chunks, chunk_size, d)                         # :247
    landmark_candidates = ctx.mean(dim=-2)                      # :248  MEAN of EXACT keys

    # chunks worst summarized by their mean are kept EXACT (":251-254")
    cos_sim = torch.nn.functional.cosine_similarity(
        landmark_candidates.unsqueeze(3).expand(-1, -1, -1, chunk_size, -1),
        ctx, dim=-1)                                            # :251
    outlier_chunk_idx = cos_sim.min(dim=-1).values.topk(
        outlier_chunk, largest=False).indices                   # :254

    # landmarks = the NON-outlier chunks (:271-277)
    all_idx = torch.arange(chunks, device=k_post.device).view(1, 1, -1).expand(
        b, n_kv, -1)                                            # :271
    mask = torch.ones_like(all_idx, dtype=torch.bool)
    mask.scatter_(dim=-1, index=outlier_chunk_idx, value=False)  # :273
    rest_idx = all_idx.masked_select(mask).view(b, n_kv, -1)     # :274
    k_landmark = landmark_candidates.gather(
        dim=2, index=rest_idx.unsqueeze(-1).expand(-1, -1, -1, d))  # :277
    return k_landmark, rest_idx, outlier_chunk_idx, chunks, prefill_local


# --------------------------------------------------------------------------- #
# (3) decode-time chunk selection (get_retrieval_position_ids, :283-304)       #
# --------------------------------------------------------------------------- #
def select_chunks(query_states: torch.Tensor, k_landmark: torch.Tensor,
                  k_landmark_idx: torch.Tensor, select_sets: int,
                  n_kv: int, groups: int) -> torch.Tensor:
    """query_states (b, n_q, q_len, d) -> selected chunk ids (b, n_kv, select_sets).

    Official scoring (:289-297), reproduced exactly including the ORDER of ops:
      scores  = q . landmark^T / sqrt(128)              (:289)  [note: literal 128]
      softmax over CHUNKS in fp32, cast back to dtype   (:290)
      sum over q_len                                    (:291)
      MAX over the GQA group                            (:293)
      top-k chunks, mapped back through k_landmark_idx  (:294-297)

    The group reduction is a max over SOFTMAX values, not raw scores: each q-head
    in the group has its own normalizer, so the softmax is NOT rank-preserving
    across the group and must be kept.
    """
    b, n_q, q_len, d = query_states.shape
    chunk_attn = torch.einsum(
        'bhgqd,bhdc->bhgqc',
        query_states.view(-1, n_kv, groups, q_len, d),
        k_landmark.transpose(2, 3)).squeeze(2) / math.sqrt(128)      # :289
    chunk_attn = torch.nn.functional.softmax(
        chunk_attn, dim=-1, dtype=torch.float32).to(query_states.dtype)  # :290
    chunk_attn = chunk_attn.sum(dim=-2)                              # :291
    if groups > 1:
        chunk_attn, _ = torch.max(chunk_attn, dim=-2)                # :293
    merged = torch.topk(chunk_attn, k=select_sets, dim=-1).indices   # :294
    return k_landmark_idx.gather(dim=-1, index=merged)               # :297


def chunks_to_positions(selected_chunks: torch.Tensor, chunk_size: int) -> torch.Tensor:
    """(b, n_kv, k) chunk ids -> (b, n_kv, k*chunk_size) token positions (:302)."""
    b, n_kv, k = selected_chunks.shape
    off = torch.arange(chunk_size, device=selected_chunks.device).view(1, 1, 1, -1)
    return (selected_chunks.unsqueeze(-1) * chunk_size + off).view(b, n_kv, -1)


# --------------------------------------------------------------------------- #
# (4) low-rank reconstruction of the selected keys (get_key_cache, :314-328)   #
# --------------------------------------------------------------------------- #
def reconstruct_keys(U: torch.Tensor, SV: torch.Tensor,
                     position_ids: torch.Tensor) -> torch.Tensor:
    """U (b, L, rank), SV (b, n_kv, rank, d), position_ids (b, n_kv, M)
    -> PRE-RoPE reconstructed keys (b, n_kv, M, d).  Caller applies RoPE (:328).

    This is where ShadowKV's low-rank approximation actually bites: the attention
    consumes THESE keys, not the exact ones.
    """
    n_kv = SV.shape[1]
    idx = position_ids.unsqueeze(-1).expand(-1, -1, -1, U.size(-1))   # :320
    u_expand = U.unsqueeze(1).expand(-1, n_kv, -1, -1)                # :321
    U_head = torch.gather(u_expand, 2, idx)                           # :322
    return torch.einsum('bhrk,bhkd->bhrd', U_head, SV)                # :325
