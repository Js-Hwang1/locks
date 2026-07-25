"""Stage B production kernel (v1, vLLM 0.24): sparse paged decode attention.

Implements `sparse_paged_decode` from vllm/kernels/INTERFACE.md: online-softmax
attention (fp32 m/l/acc) over ONLY the pages selected by Stage A, reading the
vLLM paged cache directly (no gather):

  * KV-HEAD-GROUPED: grid (n_kv, SPLIT). Each program reads a (kv-head, page)
    K/V tile ONCE and processes the whole GQA group's G query heads as a
    register tile via tl.dot — one K/V read per group, never per query head.
  * The P·V product runs as an fp16 tl.dot with fp32 accumulate (tensor
    cores; p ∈ [0,1] is exact-range in fp16, v bf16→fp16 is exact below
    65504) — the fp32 ieee dot on CUDA cores was the 3x-off-roofline
    bottleneck (HANDOFF_V2 §3.1).
  * Flash-decode style split-K over the selected pages in CONTIGUOUS chunks:
    pages-per-split PPS = max(MIN_PPS, ceil(cnt / SPLIT)) is derived on
    device from page_cnt, so small selections use fewer, fatter programs
    (amortizing the q-load / state-init / partial-store fixed cost) instead
    of SPLIT starved ones. Inactive splits exit WITHOUT storing partials;
    the merge kernel recomputes the active-split count from page_cnt and
    masks its loads. Launch shapes stay static (graph-capturable); every
    dynamic quantity is a device-side value.
  * seq_len masks the trailing partial page (logical page index from
    page_table gives the token positions; block_table gives the physical page).
  * Cache layouts 0.24 (nb, 2, page, n_kv, d) and 0.11 (2, nb, ...) handled at
    the wrapper level via strided views (see select_pages._kv_views).

Deviation from the INTERFACE signature (one line): `block_table` is a
parameter here because Stage A's page_table holds logical page INDICES into
block_table (per the Stage A contract), so Stage B needs the table to reach
physical pages while keeping logical positions for seq_len masking.
"""
from __future__ import annotations

import os as _os
import torch
import triton
import triton.language as tl

try:
    from .select_pages import _kv_views
except ImportError:                                # imported as a flat module
    from select_pages import _kv_views


def _pps_min(n_req: int) -> int:
    """Min pages per split program: amortizes the q-load/state-init/partial-
    store fixed cost. Swept on H200 (bs x T grid): 16 is best when the grid
    has >= 2 requests' worth of programs, but starves occupancy at bs=1
    (fewer than ~2 programs/SM), where 4 wins. Graph-safe: n_req is a
    capture-bucket constant."""
    return 4 if n_req == 1 else int(_os.environ.get("KVCOMP_PPS_MIN_MB", "16"))


MIN_PPS = 4          # non-batched (v1 per-request loop) = bs=1 semantics


@triton.jit
def _sparse_decode_split_kernel(q_ptr, k_ptr, v_ptr, bt_ptr, tab_ptr, cnt_ptr,
                                m_ptr, l_ptr, acc_ptr,
                                sm_scale, seq_len, stride_tab,
                                stride_qh, stride_kb, stride_kt, stride_kh,
                                stride_vb, stride_vt, stride_vh,
                                G: tl.constexpr, G_PAD: tl.constexpr,
                                PAGE: tl.constexpr, D: tl.constexpr,
                                SPLIT: tl.constexpr, PPS_MIN: tl.constexpr):
    kh = tl.program_id(0)
    sp = tl.program_id(1)
    cnt = tl.load(cnt_ptr + kh)
    pps = tl.maximum(tl.cdiv(cnt, SPLIT), PPS_MIN)      # contiguous chunk
    j0 = sp * pps
    if j0 >= cnt:                                       # inactive: no store
        return
    j1 = tl.minimum(j0 + pps, cnt)
    offs_g = tl.arange(0, G_PAD)
    offs_d = tl.arange(0, D)
    offs_t = tl.arange(0, PAGE)
    gmask = offs_g < G

    q = tl.load(q_ptr + (kh * G + offs_g)[:, None] * stride_qh + offs_d[None, :],
                mask=gmask[:, None], other=0.0)                  # (G_PAD, D)

    m_i = tl.full([G_PAD], float("-inf"), tl.float32)
    l_i = tl.zeros([G_PAD], tl.float32)
    acc = tl.zeros([G_PAD, D], tl.float32)

    for j in tl.range(j0, j1, num_stages=3):            # pipelined loads
        pt = tl.load(tab_ptr + kh * stride_tab + j).to(tl.int64)  # logical idx
        blk = tl.load(bt_ptr + pt).to(tl.int64)             # physical page
        tok = pt * PAGE + offs_t
        tmask = tok < seq_len
        k = tl.load(k_ptr + blk * stride_kb + kh * stride_kh
                    + offs_t[:, None] * stride_kt + offs_d[None, :],
                    mask=tmask[:, None], other=0.0)          # (PAGE, D)
        v = tl.load(v_ptr + blk * stride_vb + kh * stride_vh
                    + offs_t[:, None] * stride_vt + offs_d[None, :],
                    mask=tmask[:, None], other=0.0)          # (PAGE, D)
        s = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
        s = tl.where(tmask[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = tl.dot(p.to(tl.float16), v.to(tl.float16),
                     acc=acc * alpha[:, None])           # fp16 dot, fp32 acc
        m_i = m_new

    base = (kh * SPLIT + sp) * G
    tl.store(m_ptr + base + offs_g, m_i, mask=gmask)
    tl.store(l_ptr + base + offs_g, l_i, mask=gmask)
    tl.store(acc_ptr + (base + offs_g)[:, None] * D + offs_d[None, :], acc,
             mask=gmask[:, None])


@triton.jit
def _merge_splits_kernel(m_ptr, l_ptr, acc_ptr, cnt_ptr, o_ptr, stride_oh,
                         G: tl.constexpr, D: tl.constexpr,
                         SPLIT: tl.constexpr, SPLIT_PAD: tl.constexpr,
                         PPS_MIN: tl.constexpr):
    h = tl.program_id(0)
    kh = h // G
    g = h % G
    cnt = tl.load(cnt_ptr + kh)
    pps = tl.maximum(tl.cdiv(cnt, SPLIT), PPS_MIN)
    n_act = tl.cdiv(cnt, pps)              # splits that actually stored
    offs_s = tl.arange(0, SPLIT_PAD)
    offs_d = tl.arange(0, D)
    smask = offs_s < n_act
    idx = (kh * SPLIT + offs_s) * G + g
    m = tl.load(m_ptr + idx, mask=smask, other=float("-inf"))
    l = tl.load(l_ptr + idx, mask=smask, other=0.0)
    acc = tl.load(acc_ptr + idx[:, None] * D + offs_d[None, :],
                  mask=smask[:, None], other=0.0)
    m_max = tl.max(m, axis=0)
    # empty splits carry (m=-inf, l=0): weight 0 (where guards the -inf - -inf nan)
    w = tl.where(l > 0, tl.exp(m - m_max), 0.0)
    l_tot = tl.sum(l * w, axis=0)
    o = tl.sum(acc * w[:, None], axis=0) / l_tot
    tl.store(o_ptr + h * stride_oh + offs_d, o.to(o_ptr.dtype.element_ty))


@triton.jit
def _sparse_decode_split_kernel_b(q_ptr, k_ptr, v_ptr, bt_ptr, tab_ptr,
                                  cnt_ptr, sl_ptr, m_ptr, l_ptr, acc_ptr,
                                  sm_scale,
                                  stride_qt, stride_qh,
                                  stride_kb, stride_kt, stride_kh,
                                  stride_vb, stride_vt, stride_vh,
                                  stride_btr, stride_tabr, stride_tabh,
                                  stride_cntr, stride_pr,
                                  G: tl.constexpr, G_PAD: tl.constexpr,
                                  PAGE: tl.constexpr, D: tl.constexpr,
                                  SPLIT: tl.constexpr, PPS_MIN: tl.constexpr):
    r = tl.program_id(0)
    kh = tl.program_id(1)
    sp = tl.program_id(2)
    cnt = tl.load(cnt_ptr + r * stride_cntr + kh)   # 0 for padded requests
    pps = tl.maximum(tl.cdiv(cnt, SPLIT), PPS_MIN)  # contiguous chunk
    j0 = sp * pps
    if j0 >= cnt:                                   # inactive: no store
        return
    j1 = tl.minimum(j0 + pps, cnt)
    offs_g = tl.arange(0, G_PAD)
    offs_d = tl.arange(0, D)
    offs_t = tl.arange(0, PAGE)
    gmask = offs_g < G

    seq_len = tl.load(sl_ptr + r)
    q = tl.load(q_ptr + r * stride_qt
                + (kh * G + offs_g)[:, None] * stride_qh + offs_d[None, :],
                mask=gmask[:, None], other=0.0)                  # (G_PAD, D)

    m_i = tl.full([G_PAD], float("-inf"), tl.float32)
    l_i = tl.zeros([G_PAD], tl.float32)
    acc = tl.zeros([G_PAD, D], tl.float32)

    for j in tl.range(j0, j1, num_stages=3):
        pt = tl.load(tab_ptr + r * stride_tabr + kh * stride_tabh + j
                     ).to(tl.int64)                 # logical page index
        blk = tl.load(bt_ptr + r * stride_btr + pt).to(tl.int64)
        tok = pt * PAGE + offs_t
        tmask = tok < seq_len
        k = tl.load(k_ptr + blk * stride_kb + kh * stride_kh
                    + offs_t[:, None] * stride_kt + offs_d[None, :],
                    mask=tmask[:, None], other=0.0)
        v = tl.load(v_ptr + blk * stride_vb + kh * stride_vh
                    + offs_t[:, None] * stride_vt + offs_d[None, :],
                    mask=tmask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale
        s = tl.where(tmask[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = tl.dot(p.to(tl.float16), v.to(tl.float16),
                     acc=acc * alpha[:, None])       # fp16 dot, fp32 acc
        m_i = m_new

    base = r * stride_pr + (kh * SPLIT + sp) * G
    tl.store(m_ptr + base + offs_g, m_i, mask=gmask)
    tl.store(l_ptr + base + offs_g, l_i, mask=gmask)
    tl.store(acc_ptr + (base + offs_g)[:, None] * D + offs_d[None, :], acc,
             mask=gmask[:, None])


@triton.jit
def _merge_splits_kernel_b(m_ptr, l_ptr, acc_ptr, cnt_ptr, o_ptr,
                           stride_ot, stride_oh, stride_pr, stride_cntr,
                           G: tl.constexpr, D: tl.constexpr,
                           SPLIT: tl.constexpr, SPLIT_PAD: tl.constexpr,
                           PPS_MIN: tl.constexpr):
    r = tl.program_id(0)
    h = tl.program_id(1)
    kh = h // G
    g = h % G
    cnt = tl.load(cnt_ptr + r * stride_cntr + kh)
    pps = tl.maximum(tl.cdiv(cnt, SPLIT), PPS_MIN)
    n_act = tl.cdiv(cnt, pps)              # splits that actually stored
    offs_s = tl.arange(0, SPLIT_PAD)
    offs_d = tl.arange(0, D)
    smask = offs_s < n_act
    idx = r * stride_pr + (kh * SPLIT + offs_s) * G + g
    m = tl.load(m_ptr + idx, mask=smask, other=float("-inf"))
    l = tl.load(l_ptr + idx, mask=smask, other=0.0)
    acc = tl.load(acc_ptr + idx[:, None] * D + offs_d[None, :],
                  mask=smask[:, None], other=0.0)
    m_max = tl.max(m, axis=0)
    w = tl.where(l > 0, tl.exp(m - m_max), 0.0)
    l_tot = tl.sum(l * w, axis=0)
    o = tl.sum(acc * w[:, None], axis=0)
    # padded request rows (cnt = 0 everywhere): write 0, never NaN
    o = tl.where(l_tot > 0, o / l_tot, 0.0)
    tl.store(o_ptr + r * stride_ot + h * stride_oh + offs_d,
             o.to(o_ptr.dtype.element_ty))


def sparse_paged_decode_batched(q: torch.Tensor, kv_cache: torch.Tensor,
                                block_table: torch.Tensor,
                                seq_lens: torch.Tensor,
                                st, n_req: int, scale: float,
                                out: torch.Tensor) -> None:
    """Batched Stage B: 2 fixed-shape launches for the WHOLE decode batch.

    Consumes st.page_table / st.page_cnt (from select_pages_batched) and the
    split-K partial buffers st.{m_part, l_part, acc_part}; writes rows
    [0, n_req) of `out` (T, H, d) IN PLACE (the engine's persistent output
    buffer). No allocation, no host sync — safe inside FULL CUDA graphs.
    """
    K, V = _kv_views(kv_cache)
    _, page, n_kv, d = K.shape
    G = st.G
    split = st.split

    _sparse_decode_split_kernel_b[(n_req, n_kv, split)](
        q, K, V, block_table, st.page_table, st.page_cnt, seq_lens,
        st.m_part, st.l_part, st.acc_part, scale,
        q.stride(0), q.stride(1),
        K.stride(0), K.stride(1), K.stride(2),
        V.stride(0), V.stride(1), V.stride(2),
        block_table.stride(0), st.page_table.stride(0),
        st.page_table.stride(1), st.page_cnt.stride(0), st.m_part.stride(0),
        G=G, G_PAD=max(16, triton.next_power_of_2(G)), PAGE=page, D=d,
        SPLIT=split, PPS_MIN=_pps_min(n_req), num_warps=4)

    _merge_splits_kernel_b[(n_req, n_kv * G)](
        st.m_part, st.l_part, st.acc_part, st.page_cnt, out,
        out.stride(0), out.stride(1), st.m_part.stride(0),
        st.page_cnt.stride(0),
        G=G, D=d, SPLIT=split, SPLIT_PAD=triton.next_power_of_2(split),
        PPS_MIN=_pps_min(n_req))


def sparse_paged_decode(q: torch.Tensor, kv_cache: torch.Tensor,
                        block_table: torch.Tensor, page_table: torch.Tensor,
                        page_cnt: torch.Tensor, seq_len: int, scale: float,
                        split: int = 64,
                        out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Stage B of INTERFACE.md. q (H, d) bf16 -> out (H, d).

    page_table (n_kv, cap) int32 logical page indices (ascending, -1 pad),
    page_cnt (n_kv,) int32 — both from Stage A (the table may be a strided
    row view; only last-dim contiguity is required). out dtype defaults to
    q.dtype (the engine output dtype); out_dtype=torch.float32 for exact
    comparisons.
    """
    K, V = _kv_views(kv_cache)
    _, page, n_kv, d = K.shape
    H = q.shape[0]
    G = H // n_kv
    assert q.stride(-1) == 1 and K.stride(-1) == 1 and V.stride(-1) == 1
    assert page_table.stride(-1) == 1

    dev = q.device
    m_part = torch.empty(n_kv * split * G, device=dev, dtype=torch.float32)
    l_part = torch.empty(n_kv * split * G, device=dev, dtype=torch.float32)
    acc_part = torch.empty(n_kv * split * G, d, device=dev, dtype=torch.float32)
    G_PAD = max(16, triton.next_power_of_2(G))

    _sparse_decode_split_kernel[(n_kv, split)](
        q, K, V, block_table, page_table, page_cnt,
        m_part, l_part, acc_part, scale, seq_len, page_table.stride(0),
        q.stride(0), K.stride(0), K.stride(1), K.stride(2),
        V.stride(0), V.stride(1), V.stride(2),
        G=G, G_PAD=G_PAD, PAGE=page, D=d, SPLIT=split, PPS_MIN=MIN_PPS,
        num_warps=4)

    out = torch.empty(H, d, device=dev, dtype=out_dtype or q.dtype)
    _merge_splits_kernel[(H,)](
        m_part, l_part, acc_part, page_cnt, out, out.stride(0),
        G=G, D=d, SPLIT=split, SPLIT_PAD=triton.next_power_of_2(split),
        PPS_MIN=MIN_PPS)
    return out
