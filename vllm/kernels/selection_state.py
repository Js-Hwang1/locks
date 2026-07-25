"""Per-page selection-state metadata (K1-lite): envelopes + int4 key copies.

Feeds the Stage-A screen in select_pages.py (KVCOMP_DYN_SCREEN=1):
  A1 envelope screen reads `env`  — per-(page, kv-head, channel) [lo, hi];
  A2 exact rescore reads `kq`     — int4 keys (KBITS=4) dequantized against
                                    scale/zp RE-DERIVED from `env` in-kernel
                                    (no separate scale/zp tensors).

Side tensors are persistent PER LAYER (keyed by the layer's K-cache
data_ptr) and indexed by PHYSICAL block id, allocated ONCE from engine
maxima (num_blocks = kv_cache.shape[0]) at the first eager decode call.
vLLM 0.24 runs `cudagraph_num_of_warmups` eager iterations before every
FULL-graph capture (gpu_model_runner._warmup_and_capture), so allocation
never happens while a stream is capturing (asserted).

Incremental build with content-tag invalidation: ONE fixed-shape launch per
layer per decode step (`refresh`) walks the batch's block tables and
(re)builds metadata ONLY for finalized pages whose stored content tag does
not match the live cache content. The tag is the page-final token's leading
TAGW key channels per (block, kv-head); it is NaN-initialized (NaN never
compares equal -> first touch always builds) and rewritten content (physical
block reuse by a later request, or dummy capture data replaced by real
prefill) mismatches and triggers an idempotent rebuild. Steady-state cost is
a ~2x16 B tag read per (page, kv-head); a request's first decode step after
prefill rebuilds its whole context once (one full K read for that layer).
No host sync, no allocation after the first call, fixed launch shapes ->
safe INSIDE full CUDA graphs (build work is data-dependent, shapes are not).

A page is built only when FINALIZED ((p+1)*PAGE <= seq_len); partial pages
sit inside the always-attended recent window (window >= 1 page invariant)
and are rescored from bf16 directly, so they never need metadata.

Quantization (KERNEL_SPEC.md K1): per (page, kv-head, channel) asymmetric
int4: zp = lo, scale = (hi - lo)/15, with lo/hi FIRST rounded to the stored
bf16 so the rescore kernel re-derives scale/zp bit-identically from `env`.
Packing (split-half layout, no interleave needed at rescore): byte c of a
token holds channel c in the low nibble and channel c + d/2 in the high
nibble; the rescore dot is two half-d tl.dots.

Memory: env 2*n_kv*d*2 B + kq n_kv*page*d/2 B + tag n_kv*TAGW*2 B per block
per layer = 20.6 KB at (page=32, n_kv=8, d=128) = 15.7% of the 128 KB bf16
KV block (4.2 KB / 3.2% without kq, KBITS=16).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

TAGW = 8      # bf16 channels of the page-final token used as the content tag


class ScreenMeta:
    """Per-layer selection-state side tensors, indexed by PHYSICAL block id."""

    __slots__ = ("env", "kq", "tag", "num_blocks", "page", "n_kv", "d")

    def __init__(self, num_blocks: int, page: int, n_kv: int, d: int,
                 device, need_kq: bool):
        assert d % 2 == 0
        self.num_blocks, self.page, self.n_kv, self.d = num_blocks, page, n_kv, d
        # [lo, hi] per (block, kv-head, channel); bf16 (screen bound + quant
        # grid — quantization is done against these ROUNDED values).
        self.env = torch.empty(num_blocks, n_kv, 2, d, device=device,
                               dtype=torch.bfloat16)
        # int4-packed keys, 2 channels/byte (split-half nibble layout).
        self.kq = (torch.empty(num_blocks, n_kv, page, d // 2, device=device,
                               dtype=torch.uint8) if need_kq else None)
        # NaN init: NaN != anything -> every page builds on first touch.
        self.tag = torch.full((num_blocks, n_kv, TAGW), float("nan"),
                              device=device, dtype=torch.bfloat16)

    def bytes(self) -> int:
        n = self.env.numel() * 2 + self.tag.numel() * 2
        if self.kq is not None:
            n += self.kq.numel()
        return n


_META: dict[tuple[int, bool], ScreenMeta] = {}
_OOM = False


def clear() -> None:
    """Drop all per-layer metadata (tests)."""
    global _OOM
    _META.clear()
    _OOM = False


def get_meta(K: torch.Tensor, need_kq: bool) -> ScreenMeta | None:
    """Persistent metadata for the layer owning this K view (num_blocks,
    page, n_kv, d). Allocated once from engine maxima; None after an OOM
    (caller falls back to the full-scan path)."""
    global _OOM
    key = (K.data_ptr(), bool(need_kq))
    m = _META.get(key)
    if m is not None or _OOM:
        return m
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "[selection_state] side tensors must be allocated during an "
            "eager warmup, not inside CUDA-graph capture")
    nb, page, n_kv, d = K.shape
    try:
        m = ScreenMeta(nb, page, n_kv, d, K.device, need_kq)
    except torch.cuda.OutOfMemoryError:
        _OOM = True
        print(f"[selection_state] OOM allocating side tensors for "
              f"num_blocks={nb} (need_kq={need_kq}) -> full-scan fallback",
              flush=True)
        return None
    _META[key] = m
    if len(_META) <= 2:      # announce once per process (plus one dtype echo)
        print(f"[selection_state] side tensors: blocks={nb} page={page} "
              f"n_kv={n_kv} d={d} kq={need_kq} "
              f"-> {m.bytes() / 2**20:.1f} MiB/layer", flush=True)
    return m


# --------------------------------------------------------------------------- #
# Refresh kernel: tag-check every finalized page of the batch; (re)build the  #
# stale ones. Grid (n_req, n_kv, cdiv(max_blocks, RT)) — each program vector- #
# checks RT pages' tags (the steady-state fast path) and drops into a static- #
# unrolled per-page rebuild only when a tag mismatches (page just finalized,  #
# physical block reused, or first touch). Fixed shapes, no host sync.         #
# --------------------------------------------------------------------------- #
@triton.jit
def _build_page(k_ptr, env_ptr, kq_ptr, tag_ptr, blk, kh, cur,
                stride_kb, stride_kt, stride_kh,
                stride_eb, stride_eh, stride_qb, stride_qh, stride_tb,
                PAGE: tl.constexpr, D2: tl.constexpr,
                NEED_KQ: tl.constexpr, TAG_W: tl.constexpr):
    kbase = k_ptr + blk * stride_kb + kh * stride_kh
    offs_t = tl.arange(0, PAGE)
    offs_c = tl.arange(0, D2)
    kA = tl.load(kbase + offs_t[:, None] * stride_kt
                 + offs_c[None, :]).to(tl.float32)              # (PAGE, D2)
    kB = tl.load(kbase + offs_t[:, None] * stride_kt
                 + (offs_c[None, :] + D2)).to(tl.float32)       # (PAGE, D2)
    loA = tl.min(kA, axis=0)
    hiA = tl.max(kA, axis=0)
    loB = tl.min(kB, axis=0)
    hiB = tl.max(kB, axis=0)
    ebase = env_ptr + blk * stride_eb + kh * stride_eh
    edt = env_ptr.dtype.element_ty
    tl.store(ebase + offs_c, loA.to(edt))                       # lo  [0, D2)
    tl.store(ebase + D2 + offs_c, loB.to(edt))                  # lo  [D2, D)
    tl.store(ebase + 2 * D2 + offs_c, hiA.to(edt))              # hi  [0, D2)
    tl.store(ebase + 3 * D2 + offs_c, hiB.to(edt))              # hi  [D2, D)

    if NEED_KQ:
        # quantize against the bf16-ROUNDED lo/hi so the rescore kernel can
        # re-derive scale/zp bit-identically from `env`.
        loA16 = loA.to(tl.bfloat16).to(tl.float32)
        hiA16 = hiA.to(tl.bfloat16).to(tl.float32)
        loB16 = loB.to(tl.bfloat16).to(tl.float32)
        hiB16 = hiB.to(tl.bfloat16).to(tl.float32)
        sA = (hiA16 - loA16) * (1.0 / 15.0)
        sB = (hiB16 - loB16) * (1.0 / 15.0)
        invA = tl.where(sA > 0, 1.0 / sA, 0.0)   # flat channel -> q=0, k=lo
        invB = tl.where(sB > 0, 1.0 / sB, 0.0)
        qA = ((kA - loA16[None, :]) * invA[None, :] + 0.5).to(tl.int32)
        qB = ((kB - loB16[None, :]) * invB[None, :] + 0.5).to(tl.int32)
        qA = tl.minimum(tl.maximum(qA, 0), 15)
        qB = tl.minimum(tl.maximum(qB, 0), 15)
        byte = (qA | (qB << 4)).to(tl.uint8)
        tl.store(kq_ptr + blk * stride_qb + kh * stride_qh
                 + offs_t[:, None] * D2 + offs_c[None, :], byte)

    offs_w = tl.arange(0, TAG_W)
    tl.store(tag_ptr + blk * stride_tb + kh * TAG_W + offs_w, cur)


@triton.jit
def _refresh_kernel(k_ptr, bt_ptr, sl_ptr, env_ptr, kq_ptr, tag_ptr,
                    stride_kb, stride_kt, stride_kh, stride_btr,
                    stride_eb, stride_eh, stride_qb, stride_qh, stride_tb,
                    PAGE: tl.constexpr, D2: tl.constexpr, RT: tl.constexpr,
                    NEED_KQ: tl.constexpr, TAG_W: tl.constexpr):
    r = tl.program_id(0)
    kh = tl.program_id(1)
    tb = tl.program_id(2)
    seq_len = tl.load(sl_ptr + r)                 # 0 for padded request rows
    if (tb * RT + 1) * PAGE > seq_len:            # whole tile unfinalized
        return
    offs_r = tl.arange(0, RT)
    offs_w = tl.arange(0, TAG_W)
    ps = tb * RT + offs_r
    fmask = (ps + 1) * PAGE <= seq_len            # finalized pages only
    blks = tl.load(bt_ptr + r * stride_btr + ps, mask=fmask,
                   other=0).to(tl.int64)
    curs = tl.load(k_ptr + blks[:, None] * stride_kb + kh * stride_kh
                   + (PAGE - 1) * stride_kt + offs_w[None, :],
                   mask=fmask[:, None], other=0.0)          # (RT, TAG_W)
    olds = tl.load(tag_ptr + blks[:, None] * stride_tb + kh * TAG_W
                   + offs_w[None, :], mask=fmask[:, None], other=0.0)
    stale = (tl.sum((curs != olds).to(tl.int32), axis=1) > 0) & fmask
    if tl.sum(stale.to(tl.int32), axis=0) == 0:
        return                                    # steady state: tags match

    for i in tl.static_range(RT):                 # rare: rebuild stale pages
        p = tb * RT + i
        if (p + 1) * PAGE <= seq_len:
            blk = tl.load(bt_ptr + r * stride_btr + p).to(tl.int64)
            kbase = k_ptr + blk * stride_kb + kh * stride_kh
            cur = tl.load(kbase + (PAGE - 1) * stride_kt + offs_w)
            old = tl.load(tag_ptr + blk * stride_tb + kh * TAG_W + offs_w)
            if tl.sum((cur != old).to(tl.int32), axis=0) > 0:
                _build_page(k_ptr, env_ptr, kq_ptr, tag_ptr, blk, kh, cur,
                            stride_kb, stride_kt, stride_kh,
                            stride_eb, stride_eh, stride_qb, stride_qh,
                            stride_tb, PAGE=PAGE, D2=D2,
                            NEED_KQ=NEED_KQ, TAG_W=TAG_W)


def refresh(meta: ScreenMeta, K: torch.Tensor, block_table: torch.Tensor,
            seq_lens: torch.Tensor, n_req: int) -> None:
    """(Re)build metadata for every finalized page of requests [0, n_req).

    One fixed-shape launch; steady-state work is the tag scan only. Callable
    once per layer per decode step from the Stage-A screen path.
    """
    RT = 8
    kq = meta.kq if meta.kq is not None else meta.env      # constexpr-guarded
    sqb = meta.kq.stride(0) if meta.kq is not None else 0
    sqh = meta.kq.stride(1) if meta.kq is not None else 0
    _refresh_kernel[(n_req, meta.n_kv, triton.cdiv(block_table.shape[1], RT))](
        K, block_table, seq_lens, meta.env, kq, meta.tag,
        K.stride(0), K.stride(1), K.stride(2), block_table.stride(0),
        meta.env.stride(0), meta.env.stride(1), sqb, sqh, meta.tag.stride(0),
        PAGE=meta.page, D2=meta.d // 2, RT=RT,
        NEED_KQ=meta.kq is not None, TAG_W=TAGW, num_warps=2)
