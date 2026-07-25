"""Fused PER-QUERY-HEAD sparse paged decode (Triton).

FlashAttention-style split-K decode over ONLY the pages a query head selected,
reading the vLLM paged cache DIRECTLY (no gather, no materialized (H,budget,P,d)
tensor). Each program handles ONE query head and streams its own page list, so it
supports per-query-head selection (quest / lse), unlike the kv-head-grouped kernel
in vllm/kernels/sparse_decode.py. The q.k score per page is a matrix-vector, done
as a broadcast multiply + reduce (single head, no tl.dot M>=16 waste).

Online softmax in fp32 (m/l/acc); output matches the eager
softmax(masked q.k)@V over the same selected pages (parity test in test_qh.py).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

MIN_PPS = 4


@triton.jit
def _qh_split(q_ptr, k_ptr, v_ptr, bt_ptr, tab_ptr, cnt_ptr,
              m_ptr, l_ptr, acc_ptr, sm_scale, seq_len,
              stride_qh, stride_tabh,
              stride_kb, stride_kt, stride_kh,
              stride_vb, stride_vt, stride_vh,
              G: tl.constexpr, PAGE: tl.constexpr, D: tl.constexpr,
              SPLIT: tl.constexpr, PPS_MIN: tl.constexpr):
    h = tl.program_id(0)                       # query head
    sp = tl.program_id(1)                      # split
    kh = h // G                                # kv-head for this q-head
    cnt = tl.load(cnt_ptr + h)
    pps = tl.maximum(tl.cdiv(cnt, SPLIT), PPS_MIN)
    j0 = sp * pps
    if j0 >= cnt:
        return
    j1 = tl.minimum(j0 + pps, cnt)
    offs_d = tl.arange(0, D)
    offs_t = tl.arange(0, PAGE)

    q = tl.load(q_ptr + h * stride_qh + offs_d).to(tl.float32)   # (D,)
    m_i = tl.full((), float("-inf"), tl.float32)
    l_i = tl.zeros((), tl.float32)
    acc = tl.zeros([D], tl.float32)

    for j in tl.range(j0, j1, num_stages=3):
        pt = tl.load(tab_ptr + h * stride_tabh + j).to(tl.int64)   # logical page
        blk = tl.load(bt_ptr + pt).to(tl.int64)                    # physical page
        tok = pt * PAGE + offs_t
        tmask = tok < seq_len
        k = tl.load(k_ptr + blk * stride_kb + kh * stride_kh
                    + offs_t[:, None] * stride_kt + offs_d[None, :],
                    mask=tmask[:, None], other=0.0).to(tl.float32)    # (PAGE, D)
        v = tl.load(v_ptr + blk * stride_vb + kh * stride_vh
                    + offs_t[:, None] * stride_vt + offs_d[None, :],
                    mask=tmask[:, None], other=0.0).to(tl.float32)    # (PAGE, D)
        s = tl.sum(q[None, :] * k, axis=1) * sm_scale               # (PAGE,)
        s = tl.where(tmask, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)                                       # (PAGE,)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)          # (D,)
        m_i = m_new

    base = h * SPLIT + sp
    tl.store(m_ptr + base, m_i)
    tl.store(l_ptr + base, l_i)
    tl.store(acc_ptr + base * D + offs_d, acc)


@triton.jit
def _qh_merge(m_ptr, l_ptr, acc_ptr, cnt_ptr, o_ptr, stride_oh,
              D: tl.constexpr, SPLIT: tl.constexpr, SPLIT_PAD: tl.constexpr,
              PPS_MIN: tl.constexpr):
    h = tl.program_id(0)
    cnt = tl.load(cnt_ptr + h)
    pps = tl.maximum(tl.cdiv(cnt, SPLIT), PPS_MIN)
    n_act = tl.cdiv(cnt, pps)
    offs_s = tl.arange(0, SPLIT_PAD)
    offs_d = tl.arange(0, D)
    smask = offs_s < n_act
    idx = h * SPLIT + offs_s
    m = tl.load(m_ptr + idx, mask=smask, other=float("-inf"))
    l = tl.load(l_ptr + idx, mask=smask, other=0.0)
    acc = tl.load(acc_ptr + idx[:, None] * D + offs_d[None, :],
                  mask=smask[:, None], other=0.0)
    m_max = tl.max(m, axis=0)
    w = tl.where(l > 0, tl.exp(m - m_max), 0.0)
    l_tot = tl.sum(l * w, axis=0)
    o = tl.sum(acc * w[:, None], axis=0) / l_tot
    tl.store(o_ptr + h * stride_oh + offs_d, o.to(o_ptr.dtype.element_ty))


@triton.jit
def _kv_pagelse(q_ptr, k_ptr, bt_ptr, out_ptr, sm_scale, seq_len, n_pages,
                stride_qh, stride_oph, stride_kb, stride_kt, stride_kh,
                G: tl.constexpr, G_PAD: tl.constexpr, PAGE: tl.constexpr,
                D: tl.constexpr):
    """KV-head-grouped exact per-page log-sum-exp: load each (kv-head, page) K
    ONCE and score all G query heads of the group (tl.dot), out (H, n_pages) fp32.
    No gather, no full-logits materialization; K read once per kv-head (not G x)."""
    kh = tl.program_id(0)
    p = tl.program_id(1)
    if p >= n_pages:
        return
    offs_g = tl.arange(0, G_PAD)
    offs_d = tl.arange(0, D)
    offs_t = tl.arange(0, PAGE)
    gmask = offs_g < G
    blk = tl.load(bt_ptr + p).to(tl.int64)
    tok = p * PAGE + offs_t
    tmask = tok < seq_len
    q = tl.load(q_ptr + (kh * G + offs_g)[:, None] * stride_qh + offs_d[None, :],
                mask=gmask[:, None], other=0.0)                       # (G_PAD, D)
    k = tl.load(k_ptr + blk * stride_kb + kh * stride_kh
                + offs_t[:, None] * stride_kt + offs_d[None, :],
                mask=tmask[:, None], other=0.0)                       # (PAGE, D)
    s = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale             # (G_PAD, PAGE)
    s = tl.where(tmask[None, :], s, float("-inf"))
    m = tl.max(s, axis=1)                                            # (G_PAD,)
    lse = m + tl.log(tl.sum(tl.exp(s - m[:, None]), axis=1))         # (G_PAD,)
    tl.store(out_ptr + (kh * G + offs_g) * stride_oph + p, lse, mask=gmask)


def page_lse_scores(q: torch.Tensor, key_cache: torch.Tensor,
                    block_table: torch.Tensor, seq_len: int, n_pages: int,
                    scale: float) -> torch.Tensor:
    """(H,d) q -> (H, n_pages) exact per-page log-sum-exp. Fused, no gather."""
    H, d = q.shape
    nb, PAGE, n_kv, _ = key_cache.shape
    G = H // n_kv
    out = torch.empty(H, n_pages, device=q.device, dtype=torch.float32)
    _kv_pagelse[(n_kv, n_pages)](
        q, key_cache, block_table, out, scale, seq_len, n_pages,
        q.stride(0), out.stride(0),
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        G=G, G_PAD=max(16, triton.next_power_of_2(G)), PAGE=PAGE, D=d)
    return out


@triton.jit
def _qh_tok_split(q_ptr, k_ptr, v_ptr, bt_ptr, tab_ptr, cnt_ptr,
                 m_ptr, l_ptr, acc_ptr, sm_scale,
                 stride_qh, stride_tabh, stride_kb, stride_kt, stride_kh,
                 stride_vb, stride_vt, stride_vh,
                 G: tl.constexpr, PAGE: tl.constexpr, D: tl.constexpr,
                 CH: tl.constexpr, SPLIT: tl.constexpr, PPS_MIN: tl.constexpr):
    """Per-q-head sparse attention over an arbitrary set of TOKEN positions
    (snapkv/rkv). Streams the cache in chunks of CH scattered tokens (gathered
    loads via computed page/offset), online softmax fp32. No materialization."""
    h = tl.program_id(0)
    sp = tl.program_id(1)
    kh = h // G
    cnt = tl.load(cnt_ptr + h)
    pps = tl.maximum(tl.cdiv(cnt, SPLIT), PPS_MIN)          # tokens per split
    j0 = sp * pps
    if j0 >= cnt:
        return
    j1 = tl.minimum(j0 + pps, cnt)
    offs_d = tl.arange(0, D)
    offs_c = tl.arange(0, CH)
    q = tl.load(q_ptr + h * stride_qh + offs_d).to(tl.float32)   # (D,)
    m_i = tl.full((), float("-inf"), tl.float32)
    l_i = tl.zeros((), tl.float32)
    acc = tl.zeros([D], tl.float32)

    for c in tl.range(j0, j1, CH):
        j = c + offs_c
        jmask = j < j1
        pos = tl.load(tab_ptr + h * stride_tabh + j, mask=jmask, other=0).to(tl.int64)
        blk = tl.load(bt_ptr + (pos // PAGE), mask=jmask, other=0).to(tl.int64)
        off = pos % PAGE
        koff = blk[:, None] * stride_kb + off[:, None] * stride_kt \
            + kh * stride_kh + offs_d[None, :]
        voff = blk[:, None] * stride_vb + off[:, None] * stride_vt \
            + kh * stride_vh + offs_d[None, :]
        k = tl.load(k_ptr + koff, mask=jmask[:, None], other=0.0).to(tl.float32)  # (CH,D)
        v = tl.load(v_ptr + voff, mask=jmask[:, None], other=0.0).to(tl.float32)
        s = tl.sum(q[None, :] * k, axis=1) * sm_scale          # (CH,)
        s = tl.where(jmask, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    base = h * SPLIT + sp
    tl.store(m_ptr + base, m_i)
    tl.store(l_ptr + base, l_i)
    tl.store(acc_ptr + base * D + offs_d, acc)


# =====================================================================
# BATCHED path: one kernel launch over ALL R decode rows (no per-row Python
# loop, no int(seq_lens[r]) GPU->CPU syncs). Grids carry an R dimension and
# stride into per-row block_table / page_table / seq_lens / output.
# =====================================================================
@triton.jit
def _qh_split_b(q_ptr, k_ptr, v_ptr, bt_ptr, tab_ptr, cnt_ptr, seq_ptr,
                m_ptr, l_ptr, acc_ptr, sm_scale,
                stride_qr, stride_qh, stride_btr, stride_tabr, stride_tabh,
                stride_cntr, stride_kb, stride_kt, stride_kh,
                stride_vb, stride_vt, stride_vh,
                H: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr,
                D: tl.constexpr, SPLIT: tl.constexpr, PPS_MIN: tl.constexpr):
    r = tl.program_id(0)
    h = tl.program_id(1)
    sp = tl.program_id(2)
    kh = h // G
    cnt = tl.load(cnt_ptr + r * stride_cntr + h)
    seq_len = tl.load(seq_ptr + r)
    pps = tl.maximum(tl.cdiv(cnt, SPLIT), PPS_MIN)
    j0 = sp * pps
    if j0 >= cnt:
        return
    j1 = tl.minimum(j0 + pps, cnt)
    offs_d = tl.arange(0, D)
    offs_t = tl.arange(0, PAGE)
    q = tl.load(q_ptr + r * stride_qr + h * stride_qh + offs_d).to(tl.float32)
    m_i = tl.full((), float("-inf"), tl.float32)
    l_i = tl.zeros((), tl.float32)
    acc = tl.zeros([D], tl.float32)
    tab_base = tab_ptr + r * stride_tabr + h * stride_tabh
    bt_base = bt_ptr + r * stride_btr
    for j in tl.range(j0, j1, num_stages=3):
        pt = tl.load(tab_base + j).to(tl.int64)
        blk = tl.load(bt_base + pt).to(tl.int64)
        tok = pt * PAGE + offs_t
        tmask = tok < seq_len
        k = tl.load(k_ptr + blk * stride_kb + kh * stride_kh
                    + offs_t[:, None] * stride_kt + offs_d[None, :],
                    mask=tmask[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_ptr + blk * stride_vb + kh * stride_vh
                    + offs_t[:, None] * stride_vt + offs_d[None, :],
                    mask=tmask[:, None], other=0.0).to(tl.float32)
        s = tl.sum(q[None, :] * k, axis=1) * sm_scale
        s = tl.where(tmask, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new
    base = (r * H + h) * SPLIT + sp
    tl.store(m_ptr + base, m_i)
    tl.store(l_ptr + base, l_i)
    tl.store(acc_ptr + base * D + offs_d, acc)


@triton.jit
def _qh_tok_split_b(q_ptr, k_ptr, v_ptr, bt_ptr, tab_ptr, cnt_ptr,
                    m_ptr, l_ptr, acc_ptr, sm_scale,
                    stride_qr, stride_qh, stride_btr, stride_tabr, stride_tabh,
                    stride_cntr, stride_kb, stride_kt, stride_kh,
                    stride_vb, stride_vt, stride_vh,
                    H: tl.constexpr, G: tl.constexpr, PAGE: tl.constexpr,
                    D: tl.constexpr, CH: tl.constexpr, SPLIT: tl.constexpr,
                    PPS_MIN: tl.constexpr):
    r = tl.program_id(0)
    h = tl.program_id(1)
    sp = tl.program_id(2)
    kh = h // G
    cnt = tl.load(cnt_ptr + r * stride_cntr + h)
    pps = tl.maximum(tl.cdiv(cnt, SPLIT), PPS_MIN)
    j0 = sp * pps
    if j0 >= cnt:
        return
    j1 = tl.minimum(j0 + pps, cnt)
    offs_d = tl.arange(0, D)
    offs_c = tl.arange(0, CH)
    q = tl.load(q_ptr + r * stride_qr + h * stride_qh + offs_d).to(tl.float32)
    m_i = tl.full((), float("-inf"), tl.float32)
    l_i = tl.zeros((), tl.float32)
    acc = tl.zeros([D], tl.float32)
    tab_base = tab_ptr + r * stride_tabr + h * stride_tabh
    bt_base = bt_ptr + r * stride_btr
    for c in tl.range(j0, j1, CH):
        j = c + offs_c
        jmask = j < j1
        pos = tl.load(tab_base + j, mask=jmask, other=0).to(tl.int64)
        blk = tl.load(bt_base + (pos // PAGE), mask=jmask, other=0).to(tl.int64)
        off = pos % PAGE
        koff = blk[:, None] * stride_kb + off[:, None] * stride_kt \
            + kh * stride_kh + offs_d[None, :]
        voff = blk[:, None] * stride_vb + off[:, None] * stride_vt \
            + kh * stride_vh + offs_d[None, :]
        k = tl.load(k_ptr + koff, mask=jmask[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_ptr + voff, mask=jmask[:, None], other=0.0).to(tl.float32)
        s = tl.sum(q[None, :] * k, axis=1) * sm_scale
        s = tl.where(jmask, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new
    base = (r * H + h) * SPLIT + sp
    tl.store(m_ptr + base, m_i)
    tl.store(l_ptr + base, l_i)
    tl.store(acc_ptr + base * D + offs_d, acc)


@triton.jit
def _qh_merge_b(m_ptr, l_ptr, acc_ptr, cnt_ptr, o_ptr, stride_cntr,
                stride_or, stride_oh, H: tl.constexpr, D: tl.constexpr,
                SPLIT: tl.constexpr, SPLIT_PAD: tl.constexpr, PPS_MIN: tl.constexpr):
    r = tl.program_id(0)
    h = tl.program_id(1)
    cnt = tl.load(cnt_ptr + r * stride_cntr + h)
    pps = tl.maximum(tl.cdiv(cnt, SPLIT), PPS_MIN)
    n_act = tl.cdiv(cnt, pps)
    offs_s = tl.arange(0, SPLIT_PAD)
    offs_d = tl.arange(0, D)
    smask = offs_s < n_act
    idx = (r * H + h) * SPLIT + offs_s
    m = tl.load(m_ptr + idx, mask=smask, other=float("-inf"))
    l = tl.load(l_ptr + idx, mask=smask, other=0.0)
    acc = tl.load(acc_ptr + idx[:, None] * D + offs_d[None, :],
                  mask=smask[:, None], other=0.0)
    m_max = tl.max(m, axis=0)
    w = tl.where(l > 0, tl.exp(m - m_max), 0.0)
    l_tot = tl.sum(l * w, axis=0)
    o = tl.sum(acc * w[:, None], axis=0) / l_tot
    tl.store(o_ptr + r * stride_or + h * stride_oh + offs_d,
             o.to(o_ptr.dtype.element_ty))


@triton.jit
def _kv_pagelse_b(q_ptr, k_ptr, bt_ptr, out_ptr, sm_scale, seq_ptr, npg_ptr,
                  stride_qr, stride_qh, stride_btr, stride_or, stride_oph,
                  stride_kb, stride_kt, stride_kh,
                  G: tl.constexpr, G_PAD: tl.constexpr, PAGE: tl.constexpr,
                  D: tl.constexpr):
    r = tl.program_id(0)
    kh = tl.program_id(1)
    p = tl.program_id(2)
    n_pages = tl.load(npg_ptr + r)
    if p >= n_pages:
        return
    seq_len = tl.load(seq_ptr + r)
    offs_g = tl.arange(0, G_PAD)
    offs_d = tl.arange(0, D)
    offs_t = tl.arange(0, PAGE)
    gmask = offs_g < G
    blk = tl.load(bt_ptr + r * stride_btr + p).to(tl.int64)
    tok = p * PAGE + offs_t
    tmask = tok < seq_len
    q = tl.load(q_ptr + r * stride_qr + (kh * G + offs_g)[:, None] * stride_qh
                + offs_d[None, :], mask=gmask[:, None], other=0.0)
    k = tl.load(k_ptr + blk * stride_kb + kh * stride_kh
                + offs_t[:, None] * stride_kt + offs_d[None, :],
                mask=tmask[:, None], other=0.0)
    s = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
    s = tl.where(tmask[None, :], s, float("-inf"))
    m = tl.max(s, axis=1)
    lse = m + tl.log(tl.sum(tl.exp(s - m[:, None]), axis=1))
    tl.store(out_ptr + r * stride_or + (kh * G + offs_g) * stride_oph + p,
             lse, mask=gmask)


def page_lse_scores_batched(q, key_cache, block_table, seq_lens, n_pages_row,
                            npg_max, scale):
    """q (R,H,d); block_table (R,MB); seq_lens (R,) int32; n_pages_row (R,) int32
    -> (R, H, npg_max) exact per-page LSE, -inf beyond each row's n_pages."""
    R, H, d = q.shape
    nb, PAGE, n_kv, _ = key_cache.shape
    G = H // n_kv
    out = torch.full((R, H, npg_max), float("-inf"), device=q.device, dtype=torch.float32)
    _kv_pagelse_b[(R, n_kv, npg_max)](
        q, key_cache, block_table, out, scale, seq_lens, n_pages_row,
        q.stride(0), q.stride(1), block_table.stride(0), out.stride(0), out.stride(1),
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        G=G, G_PAD=max(16, triton.next_power_of_2(G)), PAGE=PAGE, D=d)
    return out


def sparse_qh_decode_batched(q, key_cache, value_cache, block_table,
                             page_table, page_cnt, seq_lens, scale, out,
                             split: int = 64):
    """Batched per-q-head sparse PAGE attention over R rows. q (R,H,d);
    block_table (R,MB); page_table (R,H,cap) int32 logical pages; page_cnt (R,H)
    int32; seq_lens (R,) int32; out (R,H,d). One launch, no per-row sync."""
    R, H, d = q.shape
    nb, PAGE, n_kv, _ = key_cache.shape
    G = H // n_kv
    dev = q.device
    m_part = torch.empty(R * H * split, device=dev, dtype=torch.float32)
    l_part = torch.empty(R * H * split, device=dev, dtype=torch.float32)
    acc_part = torch.empty(R * H * split, d, device=dev, dtype=torch.float32)
    _qh_split_b[(R, H, split)](
        q, key_cache, value_cache, block_table, page_table, page_cnt, seq_lens,
        m_part, l_part, acc_part, scale,
        q.stride(0), q.stride(1), block_table.stride(0),
        page_table.stride(0), page_table.stride(1), page_cnt.stride(0),
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        value_cache.stride(0), value_cache.stride(1), value_cache.stride(2),
        H=H, G=G, PAGE=PAGE, D=d, SPLIT=split, PPS_MIN=MIN_PPS, num_warps=4)
    _qh_merge_b[(R, H)](
        m_part, l_part, acc_part, page_cnt, out, page_cnt.stride(0),
        out.stride(0), out.stride(1), H=H, D=d, SPLIT=split,
        SPLIT_PAD=triton.next_power_of_2(split), PPS_MIN=MIN_PPS)


def sparse_qh_token_decode_batched(q, key_cache, value_cache, block_table,
                                   token_table, token_cnt, scale, out,
                                   split: int = 64):
    """Batched per-q-head sparse TOKEN attention over R rows. token_table
    (R,H,cap) int32 logical token positions; token_cnt (R,H) int32."""
    R, H, d = q.shape
    nb, PAGE, n_kv, _ = key_cache.shape
    G = H // n_kv
    dev = q.device
    m_part = torch.empty(R * H * split, device=dev, dtype=torch.float32)
    l_part = torch.empty(R * H * split, device=dev, dtype=torch.float32)
    acc_part = torch.empty(R * H * split, d, device=dev, dtype=torch.float32)
    _qh_tok_split_b[(R, H, split)](
        q, key_cache, value_cache, block_table, token_table, token_cnt,
        m_part, l_part, acc_part, scale,
        q.stride(0), q.stride(1), block_table.stride(0),
        token_table.stride(0), token_table.stride(1), token_cnt.stride(0),
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        value_cache.stride(0), value_cache.stride(1), value_cache.stride(2),
        H=H, G=G, PAGE=PAGE, D=d, CH=16, SPLIT=split, PPS_MIN=MIN_PPS, num_warps=4)
    _qh_merge_b[(R, H)](
        m_part, l_part, acc_part, token_cnt, out, token_cnt.stride(0),
        out.stride(0), out.stride(1), H=H, D=d, SPLIT=split,
        SPLIT_PAD=triton.next_power_of_2(split), PPS_MIN=MIN_PPS)


def sparse_qh_token_decode(q, key_cache, value_cache, block_table,
                           token_table, token_cnt, scale, out, split: int = 64):
    """Per-q-head sparse attention over arbitrary token positions. token_table
    (H, cap) int32 logical token positions, token_cnt (H,) int32. out (H,d)."""
    H, d = q.shape
    nb, PAGE, n_kv, _ = key_cache.shape
    G = H // n_kv
    dev = q.device
    m_part = torch.empty(H * split, device=dev, dtype=torch.float32)
    l_part = torch.empty(H * split, device=dev, dtype=torch.float32)
    acc_part = torch.empty(H * split, d, device=dev, dtype=torch.float32)
    _qh_tok_split[(H, split)](
        q, key_cache, value_cache, block_table, token_table, token_cnt,
        m_part, l_part, acc_part, scale,
        q.stride(0), token_table.stride(0),
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        value_cache.stride(0), value_cache.stride(1), value_cache.stride(2),
        G=G, PAGE=PAGE, D=d, CH=16, SPLIT=split, PPS_MIN=MIN_PPS, num_warps=4)
    _qh_merge[(H,)](
        m_part, l_part, acc_part, token_cnt, out, out.stride(0),
        D=d, SPLIT=split, SPLIT_PAD=triton.next_power_of_2(split), PPS_MIN=MIN_PPS)


def sparse_qh_decode(q: torch.Tensor, key_cache: torch.Tensor,
                     value_cache: torch.Tensor, block_table: torch.Tensor,
                     page_table: torch.Tensor, page_cnt: torch.Tensor,
                     seq_len: int, scale: float, out: torch.Tensor,
                     split: int = 64) -> None:
    """q (H,d); key/value_cache (nb, PAGE, n_kv, d); block_table (max_blocks,)
    logical->physical; page_table (H, cap) int32 logical page ids per q-head;
    page_cnt (H,) int32. Writes out (H, d) in place. Single request."""
    H, d = q.shape
    nb, PAGE, n_kv, _ = key_cache.shape
    G = H // n_kv
    dev = q.device
    m_part = torch.empty(H * split, device=dev, dtype=torch.float32)
    l_part = torch.empty(H * split, device=dev, dtype=torch.float32)
    acc_part = torch.empty(H * split, d, device=dev, dtype=torch.float32)

    _qh_split[(H, split)](
        q, key_cache, value_cache, block_table, page_table, page_cnt,
        m_part, l_part, acc_part, scale, seq_len,
        q.stride(0), page_table.stride(0),
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        value_cache.stride(0), value_cache.stride(1), value_cache.stride(2),
        G=G, PAGE=PAGE, D=d, SPLIT=split, PPS_MIN=MIN_PPS, num_warps=4)
    _qh_merge[(H,)](
        m_part, l_part, acc_part, page_cnt, out, out.stride(0),
        D=d, SPLIT=split, SPLIT_PAD=triton.next_power_of_2(split), PPS_MIN=MIN_PPS)
