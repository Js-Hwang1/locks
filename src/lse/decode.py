"""Exact log-sum-exp page-selection decode over the vLLM paged KV cache.

Per decode step, per query head: compute the exact q.k logits over the whole
sequence, score each page of `page` tokens by its log-sum-exp, force the sink
page + recent page (counted in the budget), pick the top pages of the rest by
LSE, and attend EXACTLY over the union of kept pages (masked softmax @ V). This is
the exact selection objective LOCKS approximates -- O(context) per step, the
accuracy ceiling, not a fast method. See ours_doc/LSE_SPEC.md.
"""
from __future__ import annotations

import math

import torch

from .config import LSEConfig

try:                                    # fused Triton path (GPU); eager fallback
    from sparse_kernels.qh_decode import (page_lse_scores_batched,
                                          sparse_qh_decode_batched)
    _HAS_KERNEL = True
except Exception:                       # noqa: BLE001 (CPU tests / no triton)
    _HAS_KERNEL = False


def _gather_seq(cache: torch.Tensor, blocks: torch.Tensor, S: int,
                block_size: int) -> torch.Tensor:
    """cache (nb, block, n_kv, d) -> (S, n_kv, d) for logical positions [0:S)."""
    pos = torch.arange(S, device=cache.device)
    return cache[blocks[pos // block_size], pos % block_size]


def lse_page_scores(logits: torch.Tensor, page: int) -> torch.Tensor:
    """(n_qh, S) exact logits -> (n_qh, n_pages) per-page log-sum-exp. The partial
    last page is scored over its real tokens only (pad with -inf -> exp()=0)."""
    n_qh, S = logits.shape
    n_pages = (S + page - 1) // page
    pad = n_pages * page - S
    if pad:
        logits = torch.cat(
            [logits, logits.new_full((n_qh, pad), float("-inf"))], dim=1)
    return logits.view(n_qh, n_pages, page).logsumexp(dim=-1)   # (n_qh, n_pages)


@torch.no_grad()
def lse_sparse_decode(query: torch.Tensor, kv_cache: torch.Tensor,
                      m, output: torch.Tensor, scale: float, cfg: LSEConfig) -> None:
    """Overwrite output (R, n_qh, d) with exact-LSE sparse-decode outputs."""
    key_cache, value_cache = kv_cache.unbind(1)         # (nb, block, n_kv, d)
    nb, block_size, n_kv, d = key_cache.shape
    R = m.seq_lens.shape[0]
    n_qh = query.shape[1]
    groups = n_qh // n_kv
    dev = query.device
    kv_of_h = torch.arange(n_qh, device=dev) // groups
    P = cfg.page

    # NO SILENT FALLBACK (house rule): on GPU the fused Triton path is a
    # PRECONDITION, not a preference. If its import failed we would otherwise
    # quietly run a different implementation (eager torch) at a different speed
    # and, for near-tie pages, a different kept set -- exactly the class of
    # silent degradation this project has been burned by. CPU tests still use
    # the eager path, which is why the import itself stays guarded.
    if query.is_cuda and not _HAS_KERNEL:
        raise RuntimeError(
            "lse: fused Triton decode unavailable on a CUDA device "
            "(sparse_kernels.qh_decode import failed). Refusing to silently "
            "fall back to the eager path. Fix the import or run on CPU.")
    if _HAS_KERNEL and query.is_cuda:
        _lse_decode_fused(query, key_cache, value_cache, m, output, scale, cfg,
                          n_kv, groups, n_qh)
        return

    for r in range(R):
        S = int(m.seq_lens[r])
        blocks = m.block_table[r].to(torch.long)
        q = query[r].float()                             # (n_qh, d)
        # GQA without the 4x head expansion: keep KV per kv-head (n_kv,S,d) and
        # score via (n_kv,G) grouping -> logits (n_qh,S). Same math as the
        # per-q-head einsum, but never materializes (n_qh,S,d) K/V (bitwise-equal).
        K = _gather_seq(key_cache, blocks, S, block_size).float().permute(1, 0, 2).contiguous()  # (n_kv,S,d)
        V = _gather_seq(value_cache, blocks, S, block_size).float().permute(1, 0, 2).contiguous()
        qg = q.view(n_kv, groups, d)                     # (n_kv, G, d)
        # batched GEMM (n_kv,G,d)@(n_kv,d,S) -> (n_kv,G,S); reshape to (n_qh,S).
        logits = torch.bmm(qg, K.transpose(1, 2)).reshape(n_qh, S) * scale     # (n_qh,S)

        n_pages = (S + P - 1) // P
        keep_all = n_pages <= (cfg.sink_pages + cfg.recent_pages)
        if not keep_all:
            scores = lse_page_scores(logits, P)          # (n_qh, n_pages)
            sink, rec = cfg.sink_pages, cfg.recent_pages
            mid = scores[:, sink:n_pages - rec]          # (n_qh, n_mid)
            n_mid = mid.shape[1]
            n_sel = cfg.n_select(n_mid)
            keep_page = torch.zeros(n_qh, n_pages, dtype=torch.bool, device=dev)
            keep_page[:, :sink] = True                   # sink pages
            keep_page[:, n_pages - rec:] = True          # recent pages
            if n_sel > 0:
                if cfg.combine == "nrm":
                    # nrm kv-shared: combine the G query heads of each KV group into
                    # one per-page score and share the selection across the group.
                    scmid = mid.view(n_kv, groups, n_mid)         # (n_kv,G,n_mid)
                    hmax = scmid.amax(dim=-1, keepdim=True)       # per-head max over middle
                    C = torch.exp(scmid - hmax).sum(dim=1)        # (n_kv,n_mid) sum over G
                    topk_kv = C.topk(n_sel, dim=-1).indices       # (n_kv,n_sel) into middle
                    topi = topk_kv.repeat_interleave(groups, dim=0)  # (n_qh,n_sel)
                else:
                    topi = mid.topk(n_sel, dim=-1).indices   # (n_qh, n_sel) into middle
                keep_page.scatter_(1, sink + topi, True)
            page_of = (torch.arange(S, device=dev) // P) # (S,)
            keep_tok = keep_page[:, page_of]             # (n_qh, S)
            logits = logits.masked_fill(~keep_tok, float("-inf"))

        probs = torch.softmax(logits, dim=-1)            # (n_qh, S)
        # batched GEMM (n_kv,G,S)@(n_kv,S,d) -> (n_kv,G,d).
        out = torch.bmm(probs.view(n_kv, groups, S), V)
        output[r, :n_qh].copy_(out.reshape(n_qh, d).to(output.dtype))


@torch.no_grad()
def _lse_decode_fused(query, key_cache, value_cache, m, output, scale, cfg,
                      n_kv, groups, n_qh):
    """Fully BATCHED fused GPU path: exact per-page log-sum-exp scoring (no
    gather), forced sink+recent + LSE-topk of the middle, then batched per-q-head
    sparse attention over the kept pages -- ALL R decode rows in one launch, no
    per-row Python loop and no int(seq_lens[r]) GPU->CPU syncs. Same result as
    the eager path (softmax over kept pages @ V), no O(context) materialization."""
    dev = query.device
    P = cfg.page
    sink, rec = cfg.sink_pages, cfg.recent_pages
    R = m.seq_lens.shape[0]
    H = n_qh
    bud_pages = cfg.n_pages_total()

    seq = m.seq_lens[:R].to(torch.int32)                 # (R,)
    block_table = m.block_table[:R].to(torch.int32)      # (R, MB)
    q = query[:R, :H].contiguous()                       # (R, H, d) model dtype
    n_pages = torch.div(seq.to(torch.long) + P - 1, P, rounding_mode="floor")  # (R,)
    npg_max = int(n_pages.max().item())                  # sole grid-sizing sync
    cap = max(min(bud_pages, npg_max), sink + rec)
    n_sel = cap - sink - rec

    pages_ar = torch.arange(npg_max, device=dev)
    is_valid = pages_ar[None, :] < n_pages[:, None]                       # (R,npg)
    is_sink = pages_ar < sink                                            # (npg,)
    rec_lo = (n_pages - rec).clamp(min=0)                                # (R,)
    is_recent = (pages_ar[None, :] >= rec_lo[:, None]) & is_valid        # (R,npg)
    mid_mask = is_valid & (~is_sink[None, :]) & (~is_recent)             # (R,npg)

    scores = page_lse_scores_batched(q, key_cache, block_table, seq,
                                     n_pages.to(torch.int32), npg_max, scale)  # (R,H,npg)

    page_table = torch.empty(R, H, cap, device=dev, dtype=torch.int32)
    page_table[:, :, :sink] = pages_ar[:sink].to(torch.int32)[None, None, :]
    recent_ids = (rec_lo[:, None] + torch.arange(rec, device=dev)[None, :]).to(torch.int32)
    page_table[:, :, sink:sink + rec] = recent_ids[:, None, :]
    if n_sel > 0:
        if cfg.combine == "nrm":
            # nrm kv-shared GQA: combine the G query heads of each KV group into one
            # per-(kv-head, page) score  C[p] = sum_g exp(S[g,p] - max_p S[g,p])  over
            # the selectable middle, take top-b once, and share it across the group
            # (matches LOCKS's nrm combine; leaves the decode kernel untouched).
            G = groups
            sc = scores.view(R, n_kv, G, -1)                     # (R,n_kv,G,npg)
            sc_m = sc.masked_fill(~mid_mask[:, None, None, :], float("-inf"))
            hmax = sc_m.amax(dim=-1, keepdim=True)               # per-head max over middle
            hmax = torch.where(torch.isfinite(hmax), hmax, torch.zeros_like(hmax))
            C = torch.exp(sc_m - hmax).sum(dim=2)                # (R,n_kv,npg) sum over G
            C = C.masked_fill(~mid_mask[:, None, :], float("-inf"))
            topg = C.topk(n_sel, dim=-1, sorted=True).indices.to(torch.int32)  # (R,n_kv,n_sel)
            topi = topg.repeat_interleave(G, dim=1)              # (R,H,n_sel) group-shared
        else:
            sc_mid = scores.masked_fill(~mid_mask[:, None, :], float("-inf"))
            topi = sc_mid.topk(n_sel, dim=-1, sorted=True).indices.to(torch.int32)  # valid-first
        page_table[:, :, sink + rec:] = topi
    cnt_row = torch.minimum(n_pages.to(torch.int32),
                            torch.full_like(n_pages, bud_pages).to(torch.int32))
    page_cnt = cnt_row[:, None].expand(R, H).contiguous()                # (R,H)

    sparse_qh_decode_batched(q, key_cache, value_cache, block_table,
                             page_table, page_cnt, seq, scale, output[:R, :H])
