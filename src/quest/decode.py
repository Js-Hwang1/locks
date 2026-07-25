"""Genuinely-sparse Quest decode over the vLLM paged KV cache.

One pure single-token decode wave (all sequences, batched -- NO per-row Python
loop) is served here.  The path is genuinely sparse:

  * page SCORING reads a cached per-page min/max KEY ENVELOPE (n_pages * d per
    unit), NOT the full key cache (n_pages * page * d).  Finalized pages are
    physically frozen, so their envelope is cached per physical block and reused;
    only the current partial page is rebuilt each step.  A block's envelope is
    invalidated the moment anything is written to it (see the impl's
    ``do_kv_cache_update`` hook), so the cache is always correct across decode
    finalization AND block recycling, while staying O(pages/step) after a one-time
    O(context) bulk build on the first decode.
  * ATTENTION gathers ONLY the selected pages' K and V (k_pages * page tokens per
    query head), NOT the whole cache, and runs an exact masked softmax
    PER QUERY HEAD (each of the G query heads in a GQA group attends its OWN
    selected token set -- never the group union).

Requires the engine block size == Quest page size (assert): with --block-size 16
each physical block is exactly one Quest page (P=16), so the per-block envelope
cache is a 1:1 physical-block <-> page map.

vLLM KV cache logical layout (FlashAttention backend, this stack):
  kv_cache : (num_blocks, 2, block_size, num_kv_heads, head_dim)
  key_cache, value_cache = kv_cache.unbind(1)   # (num_blocks, block, n_kv, d)
The current token's K/V is already written (``do_kv_cache_update`` runs before
``forward``), so seq_lens counts the current token and the cache holds it.
"""
from __future__ import annotations

import atexit
import os

import torch

from .config import QuestConfig
from .selection import quest_page_scores

try:                                    # fused Triton attention (GPU); eager fallback
    from sparse_kernels.qh_decode import sparse_qh_decode_batched
    _HAS_KERNEL = True
except Exception:                       # noqa: BLE001
    _HAS_KERNEL = False


# --------------------------------------------------------------------------- #
# ACHIEVED-READS ACCOUNTING (KVCOMP_QUEST_STATS=1; OFF by default, and a strict
# no-op when off -- selection and outputs are untouched either way).
#
# Quest's budget knob is K pages per QUERY head.  A KV head must physically read
# the UNION of its G query heads' selections, so "pages read per KV head" (the
# axis LOCKS/FullKV budgets live on) is >= K and up to G*K.  Recording the union
# keeps the two methods on one honest axis instead of silently comparing K to B.
# --------------------------------------------------------------------------- #
_STATS_ON = bool(os.environ.get("KVCOMP_QUEST_STATS"))
_STATS = None                           # (5,) float64 cuda accumulator, lazy


def _stats_accum(topi, rank_ok, n_pages, k, npm):
    """Accumulate union/per-q-head/total page counts.  Pure accounting."""
    global _STATS
    R, n_kv, G, maxk = topi.shape
    dev = topi.device
    if _STATS is None:
        _STATS = torch.zeros(5, dtype=torch.float64, device=dev)
    # invalid ranks are parked in a scratch slot npm so they can never mark a
    # real page as selected (scatter_ of True is order-independent).
    idx = torch.where(rank_ok, topi, torch.full_like(topi, npm))
    sel = torch.zeros(R, n_kv, npm + 1, dtype=torch.bool, device=dev)
    sel.scatter_(2, idx.reshape(R, n_kv, G * maxk), True)
    sel[:, :, npm] = False
    union = sel.sum(-1).to(torch.float64)                 # (R, n_kv) per KV head
    _STATS[0] += union.sum()                              # pages read (union)
    _STATS[1] += float(G) * k.to(torch.float64).sum() * n_kv   # per-q-head pages
    _STATS[2] += n_pages.to(torch.float64).sum() * n_kv   # pages available
    _STATS[3] += float(R * n_kv)                          # (unit, layer) samples
    _STATS[4] += k.to(torch.float64).sum() * n_kv         # K (Quest's own knob)


def read_stats():
    """(union_pages, qhead_pages, total_pages, units, k_pages) or None."""
    if _STATS is None:
        return None
    return tuple(float(x) for x in _STATS.cpu())


@atexit.register
def _stats_report():
    try:                                # CUDA may already be torn down at exit
        s = read_stats()
    except Exception:                   # noqa: BLE001
        return
    if not s:
        return
    union, qhead, total, units, kp = s
    print(f"[quest] ACHIEVED READS (per KV head, mean over {int(units)} "
          f"(request, kv-head, layer, step) samples): union={union / units:.2f} "
          f"pages  K={kp / units:.2f} pages  union/K={union / max(kp, 1.0):.3f}x "
          f"(GQA union tax)  available={total / units:.1f} pages  "
          f"read_frac={union / max(total, 1.0):.4f}", flush=True)


class QuestEnvelopeCache:
    """Per-layer frozen-page envelope cache, indexed by PHYSICAL block id.

    ``gmin`` / ``gmax`` : (num_blocks, n_kv, d) float32 envelopes of finalized
    (full) blocks.  ``gvalid`` : (num_blocks,) bool -- a block's envelope is valid
    only if nothing has been written to it since the envelope was computed.  A
    fresh cache is all-invalid, so the first decode recomputes every finalized
    block (the one-time O(context) build); the impl's write hook flips the bit off
    on every write, so recycled / just-finalized blocks are recomputed exactly
    once when next read.
    """

    __slots__ = ("gmin", "gmax", "gvalid")

    def __init__(self):
        self.gmin = None
        self.gmax = None
        self.gvalid = None

    def ensure(self, num_blocks: int, n_kv: int, d: int, device, dtype=torch.float32):
        if self.gmin is None:
            self.gmin = torch.empty(num_blocks, n_kv, d, dtype=dtype, device=device)
            self.gmax = torch.empty(num_blocks, n_kv, d, dtype=dtype, device=device)
            self.gvalid = torch.zeros(num_blocks, dtype=torch.bool, device=device)

    def invalidate(self, phys_blocks: torch.Tensor) -> None:
        """Mark written physical blocks stale (called from the KV-write hook)."""
        if self.gvalid is not None and phys_blocks.numel():
            self.gvalid[phys_blocks] = False


def _k_pages(seq: torch.Tensor, n_pages: torch.Tensor, cfg: QuestConfig):
    """Per-request number of pages Quest keeps (K), fully vectorized.
    Mirrors selection.quest_num_pages: budget_pages overrides the token budget."""
    if cfg.budget_pages is not None:
        k = torch.full_like(n_pages, max(int(cfg.min_pages), int(cfg.budget_pages)))
    else:
        eff = torch.clamp(seq, max=int(cfg.budget))
        k = torch.div(eff, cfg.page, rounding_mode="floor")
        k = torch.clamp(k, min=int(cfg.min_pages))
    return torch.minimum(k, n_pages)


@torch.no_grad()
def quest_sparse_decode(cache: QuestEnvelopeCache, query: torch.Tensor,
                        kv_cache: torch.Tensor, block_table: torch.Tensor,
                        seq_lens: torch.Tensor, output: torch.Tensor,
                        scale: float, cfg: QuestConfig) -> None:
    """Overwrite ``output`` (R, num_heads, d) with Quest sparse-decode outputs.

    R = number of decode requests (one query token each).  All tensors on GPU.
    """
    key_cache, value_cache = kv_cache.unbind(1)          # (nb, P, n_kv, d) each
    nb, P, n_kv, d = key_cache.shape
    assert P == cfg.page, (
        f"Quest requires engine block_size ({P}) == page ({cfg.page}); run with "
        f"--block-size {cfg.page}")
    dev = query.device
    R = seq_lens.shape[0]
    H = query.shape[1]
    G = H // n_kv

    q = query[:R].view(R, n_kv, G, d)                    # head h = kvh*G + g
    seq = seq_lens[:R].to(torch.long)                    # total KV len incl. current
    n_pages = (seq + P - 1) // P                         # (R,)
    npm = int(n_pages.max().item())

    cache.ensure(nb, n_kv, d, dev)
    bt = block_table[:R].to(torch.long)                  # (R, max_blocks)
    pages_ar = torch.arange(npm, device=dev)

    # --- 1. refresh finalized-page envelopes (pages [0, n_pages-1); the last
    #        page is always rebuilt fresh below).  Recompute only INVALID blocks
    #        (steady state: the one that just finalized; first decode: all). ----
    phys_all = bt[:, :npm].clamp(0, nb - 1)              # (R, npm) phys block/page
    fin_mask = pages_ar[None, :] < (n_pages[:, None] - 1)  # (R, npm) finalized, not last
    cand = phys_all[fin_mask]                            # (Ncand,)
    if cand.numel():
        inval = torch.unique(cand[~cache.gvalid[cand]])
        if inval.numel():
            blk = key_cache[inval].float()              # (Ninv, P, n_kv, d)
            cache.gmin[inval] = blk.amin(dim=1)
            cache.gmax[inval] = blk.amax(dim=1)
            cache.gvalid[inval] = True

    # --- 2. assemble per-request page envelope (finalized from cache + fresh
    #        last page), then score every page per query head. -----------------
    emin = cache.gmin[phys_all].permute(0, 2, 1, 3).contiguous()  # (R, n_kv, npm, d)
    emax = cache.gmax[phys_all].permute(0, 2, 1, 3).contiguous()

    last_page = n_pages - 1                               # (R,)
    phys_last = torch.gather(bt, 1, last_page[:, None]).squeeze(1).clamp(0, nb - 1)
    lastf = key_cache[phys_last].float()                 # (R, P, n_kv, d)
    real_last = seq - last_page * P                      # (R,) real tokens in last page
    tvalid = torch.arange(P, device=dev)[None, :] < real_last[:, None]   # (R, P)
    vmask = tvalid[:, :, None, None]
    lmin = torch.where(vmask, lastf, lastf.new_full((), float("inf"))).amin(dim=1)
    lmax = torch.where(vmask, lastf, lastf.new_full((), float("-inf"))).amax(dim=1)
    sidx = last_page.view(R, 1, 1, 1).expand(R, n_kv, 1, d)
    emin.scatter_(2, sidx, lmin[:, :, None, :])          # overwrite last-page slot
    emax.scatter_(2, sidx, lmax[:, :, None, :])

    scores = quest_page_scores(q.reshape(R * n_kv, G, d),
                               emin.reshape(R * n_kv, npm, d),
                               emax.reshape(R * n_kv, npm, d)).view(R, n_kv, G, npm)
    valid_pg = pages_ar[None, None, None, :] < n_pages[:, None, None, None]
    scores = scores.masked_fill(~valid_pg, float("-inf"))

    # --- 3. top-K pages per query head. --------------------------------------
    k = _k_pages(seq, n_pages, cfg)                      # (R,) same K for all heads
    maxk = int(k.max().item())
    topi = scores.topk(maxk, dim=-1).indices             # (R, n_kv, G, maxk) page ids
    rank_ok = torch.arange(maxk, device=dev)[None, None, None, :] < k[:, None, None, None]

    if _STATS_ON:
        _stats_accum(topi, rank_ok, n_pages, k, npm)

    # --- 4a. FUSED path: BATCHED per-q-head sparse paged attention over the
    #         selected pages, streaming the cache (no gather), ALL R rows in one
    #         launch (no per-row loop / int(seq[r]) sync). topi are LOGICAL page
    #         ids; the kernel resolves physical pages via block_table. ----------
    if _HAS_KERNEL and query.is_cuda:
        page_table = topi.reshape(R, H, maxk).to(torch.int32).contiguous()
        page_cnt = k.to(torch.int32)[:, None].expand(R, H).contiguous()   # (R,H)
        sparse_qh_decode_batched(q.reshape(R, H, d), key_cache, value_cache,
                                 bt.to(torch.int32), page_table, page_cnt,
                                 seq.to(torch.int32), scale, output[:R, :H])
        return

    # --- 4b. eager fallback: gather selected pages' K,V (per query head) + SDPA
    sel_phys = torch.gather(bt, 1, topi.reshape(R, -1)).reshape(R, n_kv, G, maxk)
    sel_phys = sel_phys.clamp(0, nb - 1)
    phys_i = sel_phys.unsqueeze(-1)                       # (R,n_kv,G,maxk,1)
    t_i = torch.arange(P, device=dev).view(1, 1, 1, 1, P)
    kvh_i = torch.arange(n_kv, device=dev).view(1, n_kv, 1, 1, 1)
    Ksel = key_cache[phys_i, t_i, kvh_i]                 # (R,n_kv,G,maxk,P,d)
    Vsel = value_cache[phys_i, t_i, kvh_i]

    T = maxk * P
    # token validity: page kept (rank < k) AND global token position < seq_len.
    gpos = topi[..., None] * P + torch.arange(P, device=dev)          # (R,n_kv,G,maxk,P)
    tok_ok = (gpos < seq[:, None, None, None, None]) & rank_ok[..., None]  # (R,n_kv,G,maxk,P)
    # Fused exact attention over the gathered selected pages via PyTorch's built-in
    # scaled_dot_product_attention (dispatches to the mem-efficient/flash kernel; no
    # (R,n_kv,G,T) attention matrix is materialized -- the same win FlashAttention
    # gives dense). attn_mask True = attend; each query head keeps >= min_pages pages
    # (each with >=1 real token) so no row is fully masked. Standard library call, no
    # custom kernel -- identical math to the einsum+softmax+einsum it replaces.
    out = torch.nn.functional.scaled_dot_product_attention(
        q.to(Ksel.dtype).reshape(R, n_kv, G, 1, d),
        Ksel.reshape(R, n_kv, G, T, d),
        Vsel.reshape(R, n_kv, G, T, d),
        attn_mask=tok_ok.reshape(R, n_kv, G, 1, T),
        scale=scale)                                     # (R, n_kv, G, 1, d)
    output[:R].copy_(out.reshape(R, H, d).to(output.dtype))
