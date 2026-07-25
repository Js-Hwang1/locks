"""MagicPIG sparse decode over the vLLM paged KV cache.

Faithful to baselines/MagicPIG's GPU-native path (LSHSparseAttnServerMasked,
attnserver_dist.py:810-885), reduced via the disjoint-softmax-merge identity to a
single masked attention (see ours_doc/MAGICPIG_SPEC.md). Per decode step, for each
request's sequence [0:S):

  * SINK (first num_sink) + LOCAL (last num_local) + all generated tokens are
    attended DENSELY (logit = q.k/sqrt(d)).
  * the OFFLOAD middle [num_sink : P-num_local), FROZEN at prefill length P, is
    LSH-SAMPLED: token t is attended iff q and k_t collide in >=2 of L SimHash
    tables, and its logit gets the importance-sampling correction -log(w_t).

The frozen per-sequence state (P, avg_k, ||k_centered||, packed key hashcodes over
the offload span) is built ONCE at the first decode of a sequence and reused --
the O(context) hashing is never repeated (mirrors Quest's one-time envelope build).
State is keyed by the sequence's first two physical blocks (stable for its life;
a recycled block pair reads as a new sequence and rebuilds).

Requires the engine block size to divide cleanly; works for any block size (unlike
Quest it does not need block==page). K=0 is not a MagicPIG config (that is FullKV).
"""
from __future__ import annotations

import math
from typing import Dict

import torch

from .config import MagicPIGConfig
from .reference import simhash_codes

# module-level SimHash projection cache (shared across all layers, like the
# official single self.hash_func); keyed by (d, K, L, seed, device).
_HASH_FUNC: Dict[tuple, torch.Tensor] = {}

# achieved-sparsity accounting (the honest budget axis): attended vs context
# tokens summed over query-heads and decode steps. Accumulated on-device (no
# per-step host sync); read once via get_workload().
_WL_ATTENDED = None      # GPU scalar tensor
_WL_CONTEXT = 0.0        # python float (attended.numel() is a python int)
_WL_STEPS = 0


def get_workload():
    """Return {attended, context, steps, frac} over all decode steps, or None.
    frac = mean fraction of the context each query-head attended (dense+sampled)
    -- the achieved budget to place MagicPIG on the same axis as Quest."""
    if _WL_ATTENDED is None or _WL_CONTEXT == 0:
        return None
    att = float(_WL_ATTENDED)
    return {"attended": att, "context": _WL_CONTEXT, "steps": _WL_STEPS,
            "frac": att / _WL_CONTEXT}


def reset_workload():
    global _WL_ATTENDED, _WL_CONTEXT, _WL_STEPS
    _WL_ATTENDED, _WL_CONTEXT, _WL_STEPS = None, 0.0, 0


def get_hash_func(head_dim: int, cfg: MagicPIGConfig, device) -> torch.Tensor:
    key = (head_dim, cfg.K, cfg.L, cfg.seed, str(device))
    hf = _HASH_FUNC.get(key)
    if hf is None:
        g = torch.Generator(device="cpu").manual_seed(cfg.seed)
        hf = torch.randn(head_dim, cfg.K * cfg.L, generator=g).to(
            device=device, dtype=torch.float32)
        _HASH_FUNC[key] = hf
    return hf


class _SeqState:
    """Frozen offload state for one sequence (one layer)."""
    __slots__ = ("fb1", "P", "dense_only", "avg_k", "knorm", "kcodes")

    def __init__(self, fb1, P, dense_only, avg_k=None, knorm=None, kcodes=None):
        self.fb1 = fb1              # second physical block: identity/validity token
        self.P = P                  # prefill length (offload frozen to [sink:P-local))
        self.dense_only = dense_only  # True if no offload span -> full attention
        self.avg_k = avg_k          # (n_kv, d) fp32   mean over offload keys
        self.knorm = knorm          # (n_kv, M) fp32   ||k_centered|| over offload
        self.kcodes = kcodes        # (n_kv, M, L) int32  packed SimHash codes


def _gather_seq(cache: torch.Tensor, blocks: torch.Tensor, lo: int, hi: int,
                block_size: int) -> torch.Tensor:
    """Gather cache rows for logical positions [lo:hi) of one sequence.
    cache: (nb, block_size, n_kv, d); blocks: (max_blocks,) physical block ids.
    Returns (hi-lo, n_kv, d)."""
    pos = torch.arange(lo, hi, device=cache.device)
    blk = blocks[pos // block_size]
    off = pos % block_size
    return cache[blk, off]                          # (hi-lo, n_kv, d)


@torch.no_grad()
def magicpig_sparse_decode(state: Dict[int, _SeqState], query: torch.Tensor,
                           kv_cache: torch.Tensor, block_table: torch.Tensor,
                           seq_lens: torch.Tensor, output: torch.Tensor,
                           scale: float, cfg: MagicPIGConfig,
                           hash_func: torch.Tensor) -> None:
    """Overwrite output (R, H, d) with MagicPIG sparse-decode outputs (per row)."""
    key_cache, value_cache = kv_cache.unbind(1)     # (nb, block, n_kv, d) each
    nb, block_size, n_kv, d = key_cache.shape
    R = seq_lens.shape[0]
    H = query.shape[1]
    groups = H // n_kv
    dev = query.device
    kv_of_h = torch.arange(H, device=dev) // groups
    K, L = cfg.K, cfg.L
    ns, nl = cfg.num_sink, cfg.num_local

    for r in range(R):
        S = int(seq_lens[r])
        blocks = block_table[r].to(torch.long)
        fb0 = int(blocks[0])
        fb1 = int(blocks[1]) if blocks.numel() > 1 else -1

        st = state.get(fb0)
        if st is None or st.fb1 != fb1 or S <= st.P:
            st = _build_state(key_cache, blocks, S, block_size, n_kv, d,
                              cfg, hash_func, fb1)
            state[fb0] = st

        q = query[r].float()                        # (H, d)
        # --- gather this sequence's K, V (positions [0:S)) --------------------
        Kseq = _gather_seq(key_cache, blocks, 0, S, block_size).float()   # (S,n_kv,d)
        Vseq = _gather_seq(value_cache, blocks, 0, S, block_size)         # (S,n_kv,d)
        Kh = Kseq[:, kv_of_h, :].permute(1, 0, 2)   # (H, S, d)
        Vh = Vseq[:, kv_of_h, :].permute(1, 0, 2)   # (H, S, d)

        logits = torch.einsum("hd,hsd->hs", q, Kh) * scale               # (H, S)
        attended = torch.ones(H, S, dtype=torch.bool, device=dev)

        if not st.dense_only:
            lo, hi = ns, st.P - nl                   # frozen offload span
            qk_off = logits[:, lo:hi] / scale        # (H, M) raw q.k
            avg_k_h = st.avg_k[kv_of_h]              # (H, d)
            qdotavg = torch.einsum("hd,hd->h", q, avg_k_h)[:, None]       # (H,1)
            qk_cent = qk_off - qdotavg               # q.k_centered
            knorm_h = st.knorm[kv_of_h]             # (H, M)
            qnorm = q.norm(dim=-1, keepdim=True)     # (H, 1)
            cos = (qk_cent / (knorm_h * qnorm + 1e-20)).clamp(-1.0, 1.0)
            theta = torch.arccos(cos)
            pc = 1.0 - theta / math.pi
            p = pc ** K
            w = 1.0 - (1.0 - p) ** L - L * ((1.0 - p) ** (L - 1)) * p     # P(>=2)
            logits[:, lo:hi] = logits[:, lo:hi] - torch.log(w + 1e-4)

            # >=2-collision sampling: q codes vs stored offload key codes ------
            # int16 (same dtype as stored kcodes) avoids an int64 (H,M,L) blowup.
            q_codes = simhash_codes(q, hash_func, K, L, dtype=st.kcodes.dtype)  # (H,L)
            kcodes_h = st.kcodes[kv_of_h]           # (H, M, L)
            n_collide = (kcodes_h == q_codes[:, None, :]).sum(dim=-1)     # (H, M)
            attended[:, lo:hi] = n_collide >= 2

        logits = logits.masked_fill(~attended, float("-inf"))
        probs = torch.softmax(logits, dim=-1)
        out = torch.einsum("hs,hsd->hd", probs, Vh.float())
        output[r, :H].copy_(out.to(output.dtype))

        # achieved-sparsity accounting (on-device add; no host sync)
        global _WL_ATTENDED, _WL_CONTEXT, _WL_STEPS
        a = attended.sum()
        _WL_ATTENDED = a if _WL_ATTENDED is None else _WL_ATTENDED + a
        _WL_CONTEXT += float(attended.numel())
        _WL_STEPS += 1

    # Evict state for sequences no longer in this decode batch: self._state would
    # otherwise accumulate every finished sequence's offload hashcodes (O(#seqs)
    # per layer -> multi-GB leak). Bounds resident state to the active batch;
    # a rescheduled sequence simply rebuilds (correctness-preserving).
    active = {int(block_table[r, 0]) for r in range(R)}
    for k in [k for k in state if k not in active]:
        del state[k]


def _build_state(key_cache, blocks, S, block_size, n_kv, d, cfg, hash_func, fb1):
    """Build the frozen offload state at a sequence's first decode. P = S-1
    (the just-written token is the first generated one)."""
    P = S - 1
    lo, hi = cfg.num_sink, P - cfg.num_local
    if hi <= lo:
        return _SeqState(fb1, P, dense_only=True)
    off_k = _gather_seq(key_cache, blocks, lo, hi, block_size).float()   # (M,n_kv,d)
    off_k = off_k.permute(1, 0, 2).contiguous()      # (n_kv, M, d)
    avg_k = off_k.mean(dim=1, keepdim=True)          # (n_kv, 1, d)
    off_cent = off_k - avg_k                          # centered
    knorm = off_cent.norm(dim=-1)                    # (n_kv, M)
    # packed SimHash codes, built in chunks to bound the (chunk,L,K) intermediate
    # (mirrors the official chunk_size=8192 hashing loop, attnserver.py:fill).
    cdt = torch.int16 if (2 ** cfg.K - 1) < 32768 else torch.int32
    M = off_cent.shape[1]
    chunk = 8192
    parts = [simhash_codes(off_cent[:, s:s + chunk, :], hash_func, cfg.K, cfg.L,
                           dtype=cdt) for s in range(0, M, chunk)]
    kcodes = torch.cat(parts, dim=1)                 # (n_kv, M, L) cdt
    return _SeqState(fb1, P, dense_only=False,
                     avg_k=avg_k.squeeze(1), knorm=knorm, kcodes=kcodes)
