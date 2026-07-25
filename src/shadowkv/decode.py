"""ShadowKV sparse decode over the vLLM paged KV cache.

Per (layer, sequence), at the first pure-decode step we build ShadowKV's prefill
state from the paged cache (prefill itself stays dense -> TTFT parity):

  * read the prompt's POST-RoPE keys, un-RoPE them (src/shadowkv/rope.py) to
    recover the PRE-RoPE key cache ShadowKV takes its SVD on, and build the
    rank-`r` per-sequence basis (U, SV);
  * build the landmark table from the EXACT post-RoPE keys: per-chunk means, with
    the `outlier_chunk` chunks worst summarized by their mean pulled out and kept
    exact (they are excluded from the landmark table, as in the official code).

Every decode step:
  score landmarks -> softmax -> max over the GQA group -> top-`select_sets` chunks
  -> RECONSTRUCT those chunks' keys from the low-rank basis and RoPE them
  -> attend over [reconstructed selected] + [exact outlier] + [exact local+generated],
     with EXACT values V throughout (ShadowKV offloads V, it never compresses it).

Because the attended keys for the selected chunks are RECONSTRUCTED and therefore
absent from the paged cache, this path cannot use the paged sparse-token Triton
kernel (which reads keys straight out of the cache).  The attention is done
eagerly in torch over the assembled set; the set is at most B (<= 2048) tokens
per KV-head, so this is a small dense matmul per (layer, step).  Accuracy runs are
not timed (CLAUDE.md: ShadowKV's contribution we reproduce is its APPROXIMATION,
not its throughput system), so no kernel work is warranted here.

State keyed by the sequence's first two physical blocks (mirrors src/pariskv,
src/snapkv).  Achieved attended tokens/KV-head accumulate at layer 0 and are read
by runner_common.base_manifest.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch

from .config import ShadowkvConfig
from . import reference as R
from . import rope as RP


# --------------------------------------------------------------------------- #
# Achieved-budget accounting (read by runner_common.base_manifest)             #
# --------------------------------------------------------------------------- #
_WL = {"attended": 0, "selected": 0, "outlier": 0, "local": 0,
       "n_sparse": 0, "n_dense": 0}


def reset_workload() -> None:
    for k in _WL:
        _WL[k] = 0


def get_workload() -> Optional[dict]:
    n = _WL["n_sparse"] + _WL["n_dense"]
    if n == 0:
        return None
    ns = max(1, _WL["n_sparse"])
    return {
        "attended_per_head_mean": round(_WL["attended"] / ns, 2),
        "selected_per_head_mean": round(_WL["selected"] / ns, 2),
        "outlier_per_head_mean": round(_WL["outlier"] / ns, 2),
        "local_per_head_mean": round(_WL["local"] / ns, 2),
        "dense_step_frac": round(_WL["n_dense"] / n, 5),
        "decode_steps": n,
        "_note": "attended_per_head_mean = reconstructed-selected + exact-outlier "
                 "+ exact-local/generated, on the shared tokens-per-KV-head axis; "
                 "dense steps (short ctx / no room for a chunk) are excluded from "
                 "the mean and reported as dense_step_frac.",
    }


# --------------------------------------------------------------------------- #
# Per-(layer, sequence) ShadowKV prefill state                                 #
# --------------------------------------------------------------------------- #
class SeqState:
    __slots__ = ("fb1", "prompt_len", "U", "SV", "k_landmark", "k_landmark_idx",
                 "outlier_pos", "prefill_local", "sparse_budget", "select_sets",
                 "dense")

    def __init__(self, fb1: int):
        self.fb1 = fb1
        self.prompt_len: Optional[int] = None
        self.dense = False


def _gather_keys(cache: torch.Tensor, blocks: torch.Tensor, a: int, b: int,
                 block_size: int) -> torch.Tensor:
    """Logical positions [a, b) of a paged (nb, block, n_kv, d) cache -> (n_kv, b-a, d)."""
    pos = torch.arange(a, b, device=cache.device)
    return cache[blocks[pos // block_size], pos % block_size].permute(1, 0, 2).contiguous()


def _gather_at(cache: torch.Tensor, blocks: torch.Tensor, pos: torch.Tensor,
               block_size: int) -> torch.Tensor:
    """pos (n_kv, M) logical positions -> (n_kv, M, d), per-KV-head positions."""
    n_kv, M = pos.shape
    blk = blocks[pos // block_size]                       # (n_kv, M)
    off = pos % block_size
    head = torch.arange(n_kv, device=pos.device).unsqueeze(1).expand(n_kv, M)
    return cache[blk, off, head]                          # (n_kv, M, d)


@torch.no_grad()
def _build_state(st: SeqState, cfg: ShadowkvConfig, key_cache: torch.Tensor,
                 blocks: torch.Tensor, block_size: int, P: int,
                 rope) -> None:
    """Reproduce ShadowKV's prefill (SVD basis + landmark table) from the cache."""
    sb = cfg.resolve_sparse_budget(P)
    chunks = P // cfg.chunk_size - cfg.local_chunk
    n_out = cfg.n_outlier_chunks(sb)
    # Not enough context to run ShadowKV at all (its own code asserts
    # sparse_budget < prompt_len, kv_cache.py:280, and needs chunks > outliers,
    # and cannot select more chunks than the landmark table holds). In that
    # degenerate regime the step attends densely and is reported in
    # dense_step_frac rather than crashing the sweep.
    if sb <= 0 or chunks <= n_out or sb >= P or sb // cfg.chunk_size > chunks - n_out:
        st.dense = True
        return

    k_post = _gather_keys(key_cache, blocks, 0, P, block_size).unsqueeze(0)  # (1,n_kv,P,d)
    n_kv, d = k_post.shape[1], k_post.shape[3]
    pos = torch.arange(P, device=k_post.device)
    k_pre = RP.unapply_rope(k_post, rope, pos)          # PRE-RoPE (paper Sec 3.1)

    st.U, st.SV = R.lowrank_basis_gram(k_pre, cfg.rank, n_kv, d)
    lm, lm_idx, out_idx, chunks, prefill_local = R.build_landmarks(
        k_post, cfg.chunk_size, cfg.local_chunk, n_out)
    st.k_landmark, st.k_landmark_idx = lm, lm_idx
    st.outlier_pos = R.chunks_to_positions(out_idx, cfg.chunk_size)[0]   # (n_kv, n_out*C)
    st.prefill_local = prefill_local
    st.sparse_budget = sb
    st.select_sets = sb // cfg.chunk_size


# first-block id -> TRUE prompt length, recorded by the attention impl at the
# prefill->decode transition. Without this, a delayed first sparse step infers
# prompt_len = S-1 and silently folds generated tokens into the SVD basis.
_PROMPT_LEN: Dict[int, int] = {}


def record_prompt_len(first_block: int, prompt_len: int) -> None:
    """Record a row's TRUE prompt length, keyed by first physical block.

    OVERWRITES rather than setdefault: vLLM RECYCLES physical blocks across
    requests, so a frozen entry hands a new short sequence the previous
    sequence's prompt length. Callers pass this only for rows still in prefill
    (which have generated nothing), so the current seq_len IS the prompt length
    and overwriting is always correct."""
    _PROMPT_LEN[int(first_block)] = int(prompt_len)


@torch.no_grad()
def shadowkv_sparse_decode(state: Dict[int, SeqState], query: torch.Tensor,
                           kv_cache: torch.Tensor, block_table, seq_lens,
                           output: torch.Tensor,
                           scale: float, cfg: ShadowkvConfig, layer_idx: int,
                           rope,
                           evict_active=None) -> None:
    """block_table/seq_lens are passed EXPLICITLY (not via attn metadata) so a
    COMPACTED decode sub-batch can be fed in under chunked prefill. `m` always
    describes the FULL batch, so reading it here would mis-index a sub-batch.

    `evict_active`: the set of first-block ids for the FULL batch. State eviction
    MUST be scoped to the full batch -- scoping it to this call's rows would drop
    the live state of prefill rows that are simply absent from a decode-only
    sub-batch, and rebuilding then re-derives prompt_len from a post-generation
    seq_len (see below). None => this call IS the full batch.
    """
    key_cache, value_cache = kv_cache.unbind(1)            # (nb, block, n_kv, d)
    nb, block_size, n_kv, d = key_cache.shape
    R_ = seq_lens.shape[0]
    n_qh = query.shape[1]
    groups = n_qh // n_kv
    dev = query.device
    seq_list = seq_lens[:R_].tolist()

    for r in range(R_):
        S = int(seq_list[r])
        blocks = block_table[r].to(torch.long)
        fb0 = int(blocks[0]); fb1 = int(blocks[1]) if blocks.numel() > 1 else -1
        st = state.get(fb0)
        if st is None or st.fb1 != fb1 or (st.prompt_len is not None and st.prompt_len >= S):
            st = SeqState(fb1)
            # S-1 assumes state is built at the FIRST pure-decode step (exactly one
            # token generated). If earlier decode steps were served dense -- which is
            # what the max_query_len fallback did -- state is first built at
            # S = P + k, so k GENERATED tokens get absorbed into "the prompt" and
            # enter the SVD basis and the landmark table. Trust a recorded prompt
            # length when we have one; only fall back to S-1 when we genuinely see
            # the first decode step.
            # A recorded prompt length is only usable if it is consistent with
            # THIS sequence: 0 < P <= S. A stale entry from a recycled block
            # gives P > S, which makes the local-window arange(P - local, S)
            # run backwards ("upper bound and lower bound inconsistent with
            # step sign"). Fall back to the first-decode-step inference then.
            _p = _PROMPT_LEN.get(fb0)
            st.prompt_len = int(_p) if (_p is not None and 0 < int(_p) <= S) else (S - 1)
            _build_state(st, cfg, key_cache, blocks, block_size, st.prompt_len, rope)
            state[fb0] = st
        P = st.prompt_len

        if st.dense:
            pos = torch.arange(S, device=dev).unsqueeze(0).expand(n_kv, S)
            K = _gather_at(key_cache, blocks, pos, block_size)
            V = _gather_at(value_cache, blocks, pos, block_size)
            if layer_idx == 0:
                _WL["n_dense"] += 1
            _attend(query[r], K, V, scale, groups, output[r])
            continue

        # ---- selection: exact-key landmarks, softmax, max over GQA group ---- #
        q = query[r].view(1, n_qh, 1, d)
        sel = R.select_chunks(q, st.k_landmark, st.k_landmark_idx,
                              st.select_sets, n_kv, groups)
        sel_pos = R.chunks_to_positions(sel, cfg.chunk_size)[0]        # (n_kv, sb)

        # ---- reconstruct the selected keys from the low-rank basis ---------- #
        K_sel = R.reconstruct_keys(st.U, st.SV, sel_pos.unsqueeze(0))[0]  # pre-RoPE
        K_sel = RP.apply_rope(K_sel, rope, sel_pos)                   # (n_kv, sb, d)
        V_sel = _gather_at(value_cache, blocks, sel_pos, block_size)      # exact V

        # ---- always-exact: outlier chunks + local window + generated -------- #
        tail = torch.arange(P - st.prefill_local, S, device=dev)
        tail = tail.unsqueeze(0).expand(n_kv, tail.shape[0])
        exact_pos = torch.cat([st.outlier_pos, tail], dim=1)
        K_ex = _gather_at(key_cache, blocks, exact_pos, block_size)
        V_ex = _gather_at(value_cache, blocks, exact_pos, block_size)

        K = torch.cat([K_sel.to(K_ex.dtype), K_ex], dim=1)
        V = torch.cat([V_sel, V_ex], dim=1)
        if layer_idx == 0:
            _WL["n_sparse"] += 1
            _WL["attended"] += K.shape[1]
            _WL["selected"] += sel_pos.shape[1]
            _WL["outlier"] += st.outlier_pos.shape[1]
            _WL["local"] += tail.shape[1]
        _attend(query[r], K, V, scale, groups, output[r])

    # scope eviction to the FULL batch, never to this call's rows
    active = (evict_active if evict_active is not None
              else {int(block_table[r, 0]) for r in range(R_)})
    for kk in [kk for kk in state if kk not in active]:
        del state[kk]
        _PROMPT_LEN.pop(kk, None)


def _attend(q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, scale: float,
            groups: int, out: torch.Tensor) -> None:
    """q (n_qh, d); K/V (n_kv, M, d) -> out (n_qh, d). GQA: q-head h -> kv-head h//groups."""
    n_qh, d = q.shape
    n_kv = K.shape[0]
    qg = q.view(n_kv, groups, d).float()
    logits = torch.einsum('hgd,hmd->hgm', qg, K.float()) * scale
    probs = torch.softmax(logits, dim=-1)
    o = torch.einsum('hgm,hmd->hgd', probs, V.float())
    out.copy_(o.reshape(n_qh, d).to(out.dtype))
