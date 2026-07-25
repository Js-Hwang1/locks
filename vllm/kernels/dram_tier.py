"""DRAM-tier device-side machinery — P0 prototype (vllm/DRAM_TIER.md steps 2-3).

Components (all state = plain CUDA tensors, all per-step logic = device
kernels; no host participation in the step, no .item(), fixed launch shapes —
the whole step is CUDA-graph capturable):

  * residency map      page2slot (n_kv, num_pages) int32, -1 = cold
                       slot2page (n_kv, S)         int32, -1 = empty
                       lru_clock (n_kv, S)         int32 (monotone step clock)
  * miss_diff          selected page list (n_kv, cap)+counts ->
                       compacted hit-slot list + miss-page list (prefix-sum
                       compaction inside the kernel, sync-free)
  * select_victims     exact LRU victim choice per miss (min lru_clock among
                       slots NOT touched this step -> a slot hit in the same
                       step can never be evicted), residency updated both ways
  * gather_pages       copy miss (page, kv) K/V segments from the PINNED,
                       DEVICE-MAPPED host pool into the hot-buffer slots
                       (coalesced contiguous 8KB reads per CTA over PCIe)
  * counters           hits / misses / evictions / 8KB-segments-copied in
                       device memory (int32; host reads once per request)

Load-bearing mechanism (validated in bench_dram.py phase 0): torch pinned
host memory (torch.empty(..., pin_memory=True)) is allocated via
cudaHostAlloc and under UVA (64-bit, sm_70+) is directly readable from device
kernels at the SAME virtual address — cudaHostGetDevicePointer returns rc=0
with dev_ptr == host_ptr, and a Triton kernel reading through it observes
live host memory (no copy). Triton launches accept a duck-typed wrapper
exposing .data_ptr()/.dtype, so no cudaHostAlloc/from_blob shim is required;
an explicit ctypes cudaHostAlloc(cudaHostAllocMapped) path also works and is
kept as a documented fallback.

Cold-pool layout: (num_pages, n_kv, 2, page, d) — one (page, kv) segment is
2*page*d contiguous elements (16KB K+V at page=32, d=128, bf16; the 8KB K or
V half is the copy-kernel work unit). This differs from the engine cache
layout (num_blocks, 2, page, n_kv, d) on purpose: the pool is written once at
page-finalize, so we lay it out for the DRAM->HBM copy granularity.

Hot-buffer layout: (n_kv, S, 2, page, d) — Stage B indexes (kv, slot).

All copies move raw bits: kernels operate on int16 views so bf16 NaN payloads
survive bitwise (no float canonicalization anywhere on the path).
"""
from __future__ import annotations

import ctypes
import glob
import os

import torch
import os as _os
_P2_NOFLUSH = _os.environ.get("KVCOMP_DYN_DRAM_P2_NOFLUSH") not in (None, "", "0")
_P2_NOHIT = _os.environ.get("KVCOMP_DYN_DRAM_P2_NOHIT") not in (None, "", "0")
_P2_CHECKVBO = _os.environ.get("KVCOMP_DYN_DRAM_P2_CHECKVBO") not in (None, "", "0")
# DEBUG (KERNEL_OFFLOAD_HANDOFF §2): NON-BLIND V ground truth. v_ref is a
# resident full-V mirror written UNCONDITIONALLY from `value` via the engine K
# slot_mapping (always the true physical position -> never co-gated on the
# staging lifecycle, unlike the old blind v_shadow). Gather + decode compare
# their V source against v_ref and count per-source mismatches, localizing
# whether wrong V originates in flush->pinned or in scatter->v_pool. Off by
# default (byte-unchanged). REMOVE BEFORE SHIPPING.
_P2_VREF = _os.environ.get("KVCOMP_DYN_DRAM_P2_VREF") not in (None, "", "0")
# force the decode to read V from v_ref (true engine V) -> if the gate passes,
# the offloaded V DELIVERY is the bug; if it still fails, V is not the bug.
_P2_VFROMREF = _os.environ.get("KVCOMP_DYN_DRAM_P2_VFROMREF") not in (None, "", "0")
_P2_VFROMREF_PF = _os.environ.get("KVCOMP_DYN_DRAM_P2_VFROMREF_PF") not in (None, "", "0")
# decode VFROMREF scope: 0=all sources, 1=hot only, 2=staged only, 3=pinned only
_P2_VFROMREF_SRC = int(_os.environ.get("KVCOMP_DYN_DRAM_P2_VFROMREF_SRC") or "0")
if _P2_VFROMREF or _P2_VFROMREF_PF:
    _P2_VREF = True                # VFROMREF needs v_ref populated
import triton
import triton.language as tl

INT32_MAX = 2**31 - 1                      # host-side (tests, mirrors)
_INT32_MAX = tl.constexpr(INT32_MAX)       # kernel-side (jit-visible)


# --------------------------------------------------------------------------- #
# Pinned, device-mapped host pool                                              #
# --------------------------------------------------------------------------- #
_libcudart = None


def _cudart():
    global _libcudart
    if _libcudart is not None:
        return _libcudart
    last = None
    names = ["libcudart.so", "libcudart.so.13", "libcudart.so.12"]
    names += sorted(glob.glob(os.path.join(
        os.path.dirname(torch.__file__), "..", "nvidia", "cuda_runtime", "lib",
        "libcudart.so*")))
    for name in names:
        try:
            lib = ctypes.CDLL(name)
            lib.cudaHostGetDevicePointer.restype = ctypes.c_int
            lib.cudaHostGetDevicePointer.argtypes = [
                ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
            _libcudart = lib
            return lib
        except (OSError, AttributeError) as exc:  # pragma: no cover
            last = exc
    raise RuntimeError(f"could not load libcudart: {last}")


def host_device_pointer(host_tensor: torch.Tensor) -> int:
    """Device-side address of a pinned host tensor (UVA zero-copy).

    Returns the pointer GPU kernels must use. For torch pinned memory under
    UVA this equals host_tensor.data_ptr(); we still go through
    cudaHostGetDevicePointer so a non-UVA / weird-allocator setup fails loudly
    instead of faulting in a kernel.
    """
    if not host_tensor.is_pinned():
        raise ValueError("pool tensor must be pinned (pin_memory=True)")
    dptr = ctypes.c_void_p(0)
    rc = _cudart().cudaHostGetDevicePointer(
        ctypes.byref(dptr), ctypes.c_void_p(host_tensor.data_ptr()), 0)
    if rc != 0:
        raise RuntimeError(f"cudaHostGetDevicePointer failed rc={rc} "
                           "(pinned memory not device-mapped?)")
    return dptr.value


class DevPtrTensor:
    """Duck-typed tensor: lets Triton launch on a raw device pointer.

    Triton's JIT only needs .data_ptr() and .dtype from a tensor argument
    (plus the pointer value for alignment specialization), so this is enough
    to hand a device-mapped host pool to a kernel.
    """

    __slots__ = ("_ptr", "dtype", "device", "shape")

    def __init__(self, ptr: int, dtype: torch.dtype, device: torch.device,
                 shape=()):
        self._ptr = int(ptr)
        self.dtype = dtype
        self.device = device
        self.shape = shape

    def data_ptr(self) -> int:
        return self._ptr


class MappedHostPool:
    """Pinned host KV pool + its kernel-launchable device-pointer view."""

    def __init__(self, host: torch.Tensor):
        if host.dim() != 5 or host.shape[2] != 2:
            raise ValueError("pool must be (num_pages, n_kv, 2, page, d), "
                             f"got {tuple(host.shape)}")
        if not host.is_contiguous():
            raise ValueError("pool must be contiguous")
        self.host = host                       # bf16 view for the outside world
        self.host_i16 = host.view(torch.int16)  # bit-exact host view
        self.num_pages, self.n_kv, _, self.page, self.d = host.shape
        dev = torch.device("cuda", torch.cuda.current_device())
        # int16 dtype for the kernel: pure bit copies, no float canonicalize.
        self.dev_view = DevPtrTensor(host_device_pointer(host),
                                     torch.int16, dev, tuple(host.shape))


# --------------------------------------------------------------------------- #
# Kernel 1: miss_diff — residency lookup + sync-free compaction                #
# --------------------------------------------------------------------------- #
@triton.jit
def _miss_diff_kernel(pt_ptr,        # (n_kv, cap) int32 selected page ids
                      cnt_ptr,       # (n_kv,) int32 valid entries
                      p2s_ptr,       # (n_kv, NP) int32 residency map
                      lru_ptr,       # (n_kv, S) int32 LRU clocks
                      clock_ptr,     # (1,) int32 current step clock
                      hslot_ptr,     # out (n_kv, cap) int32 compacted hit slots
                      hcnt_ptr,      # out (n_kv,) int32
                      mpage_ptr,     # out (n_kv, cap) int32 compacted miss pages
                      mcnt_ptr,      # out (n_kv,) int32
                      ctr_ptr,       # (4,) int32 [hits, misses, evict, segs]
                      NP, S, CAP,
                      BLOCK: tl.constexpr):
    kv = tl.program_id(0)
    n = tl.load(cnt_ptr + kv)
    clk = tl.load(clock_ptr)
    n_hit = clk * 0            # 0-d int32 scalars (loop-carried, dtype-stable)
    n_miss = clk * 0
    for off in range(0, n, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        valid = idx < n
        pg = tl.load(pt_ptr + kv * CAP + idx, mask=valid, other=0)
        slot = tl.load(p2s_ptr + kv * NP + pg, mask=valid, other=-1)
        is_hit = valid & (slot >= 0)
        is_miss = valid & (slot < 0)
        h32 = is_hit.to(tl.int32)
        m32 = is_miss.to(tl.int32)
        hpos = tl.cumsum(h32, axis=0) - h32     # exclusive prefix sums
        mpos = tl.cumsum(m32, axis=0) - m32
        tl.store(hslot_ptr + kv * CAP + n_hit + hpos, slot, mask=is_hit)
        tl.store(mpage_ptr + kv * CAP + n_miss + mpos, pg, mask=is_miss)
        # touch: same-step hits get the current clock -> LRU cannot evict them
        tl.store(lru_ptr + kv * S + slot, clk, mask=is_hit)
        n_hit += tl.sum(h32, axis=0)
        n_miss += tl.sum(m32, axis=0)
    tl.store(hcnt_ptr + kv, n_hit)
    tl.store(mcnt_ptr + kv, n_miss)
    tl.atomic_add(ctr_ptr + 0, n_hit)
    tl.atomic_add(ctr_ptr + 1, n_miss)


# --------------------------------------------------------------------------- #
# Kernel 2: select_victims — exact LRU choice + residency update               #
# --------------------------------------------------------------------------- #
@triton.jit
def _select_victims_kernel(mpage_ptr, mcnt_ptr,
                           p2s_ptr, s2p_ptr, lru_ptr, clock_ptr,
                           victim_ptr,   # out (n_kv, cap) int32, -1 = skip
                           ctr_ptr, ovf_ptr,
                           NP, S, CAP,
                           BLOCK_S: tl.constexpr):
    kv = tl.program_id(0)
    clk = tl.load(clock_ptr)
    m = tl.load(mcnt_ptr + kv)
    n_evict = clk * 0
    n_segs = clk * 0
    # Sequential per KV head: exact LRU needs an order; heads are independent.
    for i in range(0, m):
        pg = tl.load(mpage_ptr + kv * CAP + i)
        cur = tl.load(p2s_ptr + kv * NP + pg)
        if cur >= 0:
            # duplicate page earlier in this step's miss list already filled it
            tl.store(victim_ptr + kv * CAP + i, -1)
        else:
            best_c = clk * 0 + _INT32_MAX
            best_s = clk * 0 - 1
            for s0 in range(0, S, BLOCK_S):
                offs = s0 + tl.arange(0, BLOCK_S)
                ck = tl.load(lru_ptr + kv * S + offs, mask=offs < S,
                             other=_INT32_MAX)
                # slots touched (hit) or claimed (miss) this step: ck == clk
                ck = tl.where(ck >= clk, _INT32_MAX, ck)
                bc = tl.min(ck, axis=0)
                bs = tl.argmin(ck, axis=0).to(tl.int32) + s0  # first-min index
                take = bc < best_c
                best_s = tl.where(take, bs, best_s)
                best_c = tl.where(take, bc, best_c)
            if best_s < 0:
                # every slot already touched this step: buffer too small
                tl.store(ovf_ptr, 1)
                tl.store(victim_ptr + kv * CAP + i, -1)
            else:
                old_pg = tl.load(s2p_ptr + kv * S + best_s)
                if old_pg >= 0:
                    tl.store(p2s_ptr + kv * NP + old_pg, -1)
                    n_evict += 1
                tl.store(p2s_ptr + kv * NP + pg, best_s)
                tl.store(s2p_ptr + kv * S + best_s, pg)
                tl.store(lru_ptr + kv * S + best_s, clk)  # claim: protected now
                tl.store(victim_ptr + kv * CAP + i, best_s)
                n_segs += 2
    tl.atomic_add(ctr_ptr + 2, n_evict)
    tl.atomic_add(ctr_ptr + 3, n_segs)


# --------------------------------------------------------------------------- #
# Kernel 3: gather_pages — zero-copy DRAM -> hot-buffer segment copies         #
# --------------------------------------------------------------------------- #
@triton.jit
def _gather_kernel(pool,          # mapped host pool, int16 elements
                   hot_ptr,       # (n_kv, S, 2, page, d) int16 view
                   mpage_ptr, mcnt_ptr, victim_ptr,
                   NKV, S, CAP,
                   SEG: tl.constexpr):   # page*d elements (one K or V half)
    kv = tl.program_id(0)
    i = tl.program_id(1)
    half = tl.program_id(2)
    m = tl.load(mcnt_ptr + kv)
    if i < m:
        slot = tl.load(victim_ptr + kv * CAP + i)
        if slot >= 0:
            pg = tl.load(mpage_ptr + kv * CAP + i).to(tl.int64)
            offs = tl.arange(0, SEG)
            src = pool + ((pg * NKV + kv) * 2 + half) * SEG + offs
            dst = (hot_ptr
                   + (((kv * S + slot) * 2 + half).to(tl.int64)) * SEG + offs)
            tl.store(dst, tl.load(src))


# --------------------------------------------------------------------------- #
# Raw-bandwidth page-gather kernel (bench only: no residency logic)            #
# --------------------------------------------------------------------------- #
@triton.jit
def _bw_gather_kernel(src,            # pool (mapped host OR device), int16
                      dst_ptr,        # (n_pages*segs_per_page*SEG,) int16
                      page_ids_ptr,   # (n_pages,) int32
                      SEGS_PER_PAGE: tl.constexpr,
                      SEG: tl.constexpr):
    j = tl.program_id(0)
    p = j // SEGS_PER_PAGE
    s = j % SEGS_PER_PAGE
    pg = tl.load(page_ids_ptr + p).to(tl.int64)
    offs = tl.arange(0, SEG)
    v = tl.load(src + (pg * SEGS_PER_PAGE + s) * SEG + offs)
    tl.store(dst_ptr + j.to(tl.int64) * SEG + offs, v)


def bw_gather(src, dst: torch.Tensor, page_ids: torch.Tensor,
              segs_per_page: int, seg: int) -> None:
    """Copy len(page_ids) pages (segs_per_page contiguous SEG-element segments
    each) from src (device tensor or DevPtrTensor over mapped host memory)
    into dst, contiguously. Pure bit copy (int16)."""
    n = page_ids.numel()
    _bw_gather_kernel[(n * segs_per_page,)](
        src, dst, page_ids, SEGS_PER_PAGE=segs_per_page, SEG=seg, num_warps=4)


# --------------------------------------------------------------------------- #
# DramTier: residency + LRU + gather over a mapped host pool                   #
# --------------------------------------------------------------------------- #
class DramTier:
    """Device-side DRAM tier state machine.

    step(page_table, page_cnt) runs miss_diff -> select_victims -> gather on
    the current CUDA stream with fixed launch shapes and zero host syncs
    (graph-capturable). Counter reads (read_counters) sync and are meant to
    run once per request, never per step.
    """

    def __init__(self, pool: MappedHostPool, num_slots: int, cap: int,
                 device: torch.device | str = "cuda"):
        self.pool = pool
        self.n_kv = pool.n_kv
        self.num_pages = pool.num_pages
        self.page = pool.page
        self.d = pool.d
        self.seg = pool.page * pool.d               # elements per K or V half
        self.seg_bytes = self.seg * pool.host.element_size()
        self.S = num_slots
        self.cap = cap
        dev = torch.device(device)

        self.hot = torch.zeros((self.n_kv, num_slots, 2, self.page, self.d),
                               dtype=pool.host.dtype, device=dev)
        self.hot_i16 = self.hot.view(torch.int16)
        self.page2slot = torch.full((self.n_kv, self.num_pages), -1,
                                    dtype=torch.int32, device=dev)
        self.slot2page = torch.full((self.n_kv, num_slots), -1,
                                    dtype=torch.int32, device=dev)
        self.lru_clock = torch.zeros((self.n_kv, num_slots),
                                     dtype=torch.int32, device=dev)
        self.clock = torch.ones((1,), dtype=torch.int32, device=dev)
        # [0] hits  [1] misses  [2] evictions  [3] 8KB-segments copied
        self.counters = torch.zeros((4,), dtype=torch.int32, device=dev)
        self.overflow = torch.zeros((1,), dtype=torch.int32, device=dev)

        # fixed step outputs (reused; graph-friendly)
        z = lambda: torch.zeros((self.n_kv, cap), dtype=torch.int32, device=dev)
        c = lambda: torch.zeros((self.n_kv,), dtype=torch.int32, device=dev)
        self.hit_slots, self.hit_cnt = z(), c()
        self.miss_pages, self.miss_cnt = z(), c()
        self.victim_slots = z()

    def reset(self) -> None:
        self.page2slot.fill_(-1)
        self.slot2page.fill_(-1)
        self.lru_clock.zero_()
        self.clock.fill_(1)
        self.counters.zero_()
        self.overflow.zero_()

    # ---- per-step device pipeline (no host participation) ----------------- #
    def step(self, page_table: torch.Tensor, page_cnt: torch.Tensor):
        n_kv, S, cap, NP = self.n_kv, self.S, self.cap, self.num_pages
        self.clock += 1
        _miss_diff_kernel[(n_kv,)](
            page_table, page_cnt, self.page2slot, self.lru_clock, self.clock,
            self.hit_slots, self.hit_cnt, self.miss_pages, self.miss_cnt,
            self.counters, NP, S, cap, BLOCK=256, num_warps=4)
        _select_victims_kernel[(n_kv,)](
            self.miss_pages, self.miss_cnt,
            self.page2slot, self.slot2page, self.lru_clock, self.clock,
            self.victim_slots, self.counters, self.overflow,
            NP, S, cap, BLOCK_S=1024, num_warps=4)
        _gather_kernel[(n_kv, cap, 2)](
            self.pool.dev_view, self.hot_i16,
            self.miss_pages, self.miss_cnt, self.victim_slots,
            n_kv, S, cap, SEG=self.seg, num_warps=4)
        return (self.hit_slots, self.hit_cnt, self.miss_pages, self.miss_cnt,
                self.victim_slots)

    # ---- telemetry (syncs; once per request) ------------------------------ #
    def read_counters(self) -> dict:
        h, m, e, segs = (int(x) for x in self.counters.cpu())
        return {"hits": h, "misses": m, "evictions": e,
                "segments_copied": segs,
                "bytes_copied": segs * self.seg_bytes,
                "overflow": int(self.overflow.cpu()),
                "clock": int(self.clock.cpu())}


# =========================================================================== #
# P1: VALUES-COLD tier for the v2 batched backend (KVCOMP_DYN_DRAM=1).        #
#                                                                             #
# One DramValuesTier per engine, layer-major state:                           #
#   pool       (L, NB, n_kv, page, d)  PINNED MAPPED host — exact V bits      #
#   pool_valid (L, n_kv, NB) int8      pool segment holds CURRENT content     #
#   hot        (L, n_kv, S, page, d)   VRAM hot-VALUE-page buffer             #
#   page2slot  (L, n_kv, NB) int32     residency by PHYSICAL block id         #
#   slot2page / lru_clock / clock      exact-LRU state (P0 semantics)         #
#                                                                             #
# Correctness invariant (block reuse / prefix caching / chunked prefill):     #
# any block whose content changed this step has pool_valid=0 and residency    #
# cleared BEFORE the decode pipeline runs — enforced by invalidate_written()  #
# (one launch per step from the metadata builder, OUTSIDE the graph), which   #
# covers the whole written span [(seq_len-q_len)//page, (seq_len-1)//page].   #
# Complete pages are immutable afterwards, so lazy write-through at first     #
# miss (gather sources engine V, writes pool, sets valid) keeps the pool      #
# coherent with zero per-step host logic. Stage B serves V from the hot       #
# buffer via page2slot for COMPLETE resident pages and falls back to the      #
# engine V half otherwise (v1 mirror: engine V is always present + fresh,     #
# so every fallback is bitwise-correct; fallbacks are counted).               #
#                                                                             #
# Everything in step()/sparse_paged_decode_batched_dram() is fixed-shape,     #
# allocation-free and host-sync-free -> capturable inside FULL CUDA graphs.   #
# =========================================================================== #

# counters layout (int64):
#  0 hits  1 misses  2 evictions  3 segs_from_pool(DRAM)  4 segs_from_engine
#  5 bypass (incomplete-page V reads, engine-served by design)
#  6 fallback (miss with no slot: overflow -> engine-served)
#  7 premirror_segs (prefill engine->pool copies)
# P2 extensions (P1 kernels never touch these):
#  8 verr   (lost-V invariant violations: page neither staged nor flushed)
#  9 valloc_fail (v-block free-stack underflow)
# 10 flush_pages (explicit v_pool -> pinned-pool flushes)
# 11 flush_skip  (flush-list overflow, retried next step)
# DEBUG (_P2_VREF) per-source V-ground-truth mismatch counts:
# 12 gt_hot     (decode: value served from HOT != v_ref)
# 13 gt_stg     (decode: value served from staged v_pool != v_ref)
# 14 gt_pin     (decode: value served from pinned pool != v_ref)
# 15 g_pin_bad  (gather: PINNED source (vld>0) != v_ref  -> flush/pinned bug)
# 16 g_stg_bad  (gather: STAGED v_pool source (vb>=0) != v_ref -> scatter/valloc bug)
# 17 g_flush_bad(flush_copy: v_pool[vb] source != v_ref[blk] -> bad (blk,vb) pair)
# 18 valloc_iters (total valloc `for p` iterations this run)
# 19 valloc_alloc (total v-blocks valloc successfully assigned this run)
_VT_NCTR = 20


@triton.jit
def _vt_miss_diff_kernel(tab_ptr,      # (R, n_kv, MP) int32 logical page idx
                         cnt_ptr,      # (R, n_kv) int32
                         bt_ptr,       # (R, max_bt) int32 physical block ids
                         sl_ptr,       # (R,) int32 seq lens
                         p2s_ptr,      # (n_kv, NB) int32   [layer slice]
                         lru_ptr,      # (n_kv, S) int32    [layer slice]
                         clock_ptr,    # (1,) int32
                         mpage_ptr,    # out (R, n_kv, MP) int32 physical ids
                         mcnt_ptr,     # out (R, n_kv) int32
                         ctr_ptr,      # (8,) int64
                         NB, S, MP, NKV, stride_btr, stride_tr, stride_cr,
                         PAGE: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    kv = tl.program_id(1)
    n = tl.load(cnt_ptr + r * stride_cr + kv)
    sl = tl.load(sl_ptr + r)
    clk = tl.load(clock_ptr)
    n_hit = clk * 0
    n_miss = clk * 0
    n_byp = clk * 0
    for off in range(0, n, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        valid = idx < n
        pt = tl.load(tab_ptr + r * stride_tr + kv * MP + idx, mask=valid,
                     other=0)
        blk = tl.load(bt_ptr + r * stride_btr + pt, mask=valid, other=0)
        complete = ((pt + 1) * PAGE) <= sl
        slot = tl.load(p2s_ptr + kv * NB + blk, mask=valid, other=-1)
        is_hit = valid & complete & (slot >= 0)
        is_miss = valid & complete & (slot < 0)
        h32 = is_hit.to(tl.int32)
        m32 = is_miss.to(tl.int32)
        mpos = tl.cumsum(m32, axis=0) - m32
        tl.store(mpage_ptr + r * stride_tr + kv * MP + n_miss + mpos, blk,
                 mask=is_miss)
        # touch: same-step hits get the current clock -> LRU cannot evict them
        tl.store(lru_ptr + kv * S + slot, clk, mask=is_hit)
        n_hit += tl.sum(h32, axis=0)
        n_miss += tl.sum(m32, axis=0)
        n_byp += tl.sum((valid & (complete == 0)).to(tl.int32), axis=0)
    tl.store(mcnt_ptr + r * stride_cr + kv, n_miss)
    tl.atomic_add(ctr_ptr + 0, n_hit.to(tl.int64))
    tl.atomic_add(ctr_ptr + 1, n_miss.to(tl.int64))
    tl.atomic_add(ctr_ptr + 5, n_byp.to(tl.int64))


@triton.jit
def _vt_select_victims_kernel(mpage_ptr, mcnt_ptr,
                              p2s_ptr, s2p_ptr, lru_ptr, clock_ptr,
                              victim_ptr,     # out (R, n_kv, MP), -1 = skip
                              ctr_ptr, ovf_ptr,
                              n_req, NB, S, MP, stride_tr, stride_cr,
                              BLOCK_S: tl.constexpr):
    kv = tl.program_id(0)
    clk = tl.load(clock_ptr)
    n_evict = clk * 0
    n_fall = clk * 0
    # Sequential over (request, miss): exact LRU + cross-request dedup of
    # shared pages (prefix caching) need an order; KV heads are independent.
    for r in range(0, n_req):
        m = tl.load(mcnt_ptr + r * stride_cr + kv)
        for i in range(0, m):
            blk = tl.load(mpage_ptr + r * stride_tr + kv * MP + i)
            cur = tl.load(p2s_ptr + kv * NB + blk)
            if cur >= 0:
                # duplicate (same step, possibly another request): resident
                tl.store(victim_ptr + r * stride_tr + kv * MP + i, -1)
            else:
                best_c = clk * 0 + _INT32_MAX
                best_s = clk * 0 - 1
                for s0 in range(0, S, BLOCK_S):
                    offs = s0 + tl.arange(0, BLOCK_S)
                    ck = tl.load(lru_ptr + kv * S + offs, mask=offs < S,
                                 other=_INT32_MAX)
                    ck = tl.where(ck >= clk, _INT32_MAX, ck)
                    bc = tl.min(ck, axis=0)
                    bs = tl.argmin(ck, axis=0).to(tl.int32) + s0
                    take = bc < best_c
                    best_s = tl.where(take, bs, best_s)
                    best_c = tl.where(take, bc, best_c)
                if best_s < 0:
                    tl.store(ovf_ptr, 1)
                    n_fall += 1
                    tl.store(victim_ptr + r * stride_tr + kv * MP + i, -1)
                else:
                    old = tl.load(s2p_ptr + kv * S + best_s)
                    if old >= 0:
                        tl.store(p2s_ptr + kv * NB + old, -1)
                        n_evict += 1
                    tl.store(p2s_ptr + kv * NB + blk, best_s)
                    tl.store(s2p_ptr + kv * S + best_s, blk)
                    tl.store(lru_ptr + kv * S + best_s, clk)
                    tl.store(victim_ptr + r * stride_tr + kv * MP + i, best_s)
    tl.atomic_add(ctr_ptr + 2, n_evict.to(tl.int64))
    tl.atomic_add(ctr_ptr + 6, n_fall.to(tl.int64))


@triton.jit
def _vt_gather_kernel(pool,            # mapped host pool int16 (full, L-major)
                      hot_ptr,         # (n_kv, S, page, d) int16 [layer slice]
                      veng_ptr,        # engine V int16 view (nb, page, n_kv, d)
                      valid_ptr,       # (n_kv, NB) int8 [layer slice]
                      mpage_ptr, mcnt_ptr, victim_ptr, ctr_ptr,
                      lidx, NB, S, MP, NKV, stride_tr, stride_cr,
                      svb, svt, svh,
                      PAGE: tl.constexpr, D: tl.constexpr):
    kv = tl.program_id(0)
    j = tl.program_id(1)
    r = j // MP
    i = j % MP
    m = tl.load(mcnt_ptr + r * stride_cr + kv)
    if i < m:
        slot = tl.load(victim_ptr + r * stride_tr + kv * MP + i)
        if slot >= 0:
            blk = tl.load(mpage_ptr + r * stride_tr + kv * MP + i)
            vld = tl.load(valid_ptr + kv * NB + blk)
            offs_t = tl.arange(0, PAGE)
            offs_d = tl.arange(0, D)
            tile = offs_t[:, None] * D + offs_d[None, :]
            pool_off = (((lidx * NB + blk) * NKV + kv).to(tl.int64)
                        * (PAGE * D))
            hot_off = ((kv * S + slot).to(tl.int64) * (PAGE * D))
            one = tl.cast(1, tl.int64)
            if vld > 0:
                # the DRAM read: zero-copy gather over PCIe
                v = tl.load(pool + pool_off + tile)
                tl.store(hot_ptr + hot_off + tile, v)
                tl.atomic_add(ctr_ptr + 3, one)
            else:
                # lazy write-through: first touch since the page was written
                v = tl.load(veng_ptr + blk.to(tl.int64) * svb + kv * svh
                            + offs_t[:, None] * svt + offs_d[None, :])
                tl.store(hot_ptr + hot_off + tile, v)
                tl.store(pool + pool_off + tile, v)
                tl.store(valid_ptr + kv * NB + blk, 1)
                tl.atomic_add(ctr_ptr + 4, one)


@triton.jit
def _vt_invalidate_kernel(bt_ptr, sl_ptr, qsl_ptr,
                          p2s_ptr, s2p_ptr, valid_ptr,   # FULL (L, ...) state
                          NB, S, stride_btr,
                          PAGE: tl.constexpr, NKV: tl.constexpr,
                          KV_PAD: tl.constexpr):
    """Clear pool_valid + residency for every page written this step.

    Grid (L, n_req); launched OUTSIDE the captured graph, once per step,
    for every batch type (decode span = the tail page; prefill chunk span =
    all pages the chunk wrote). This is the whole block-reuse story."""
    l = tl.program_id(0)
    r = tl.program_id(1)
    sl = tl.load(sl_ptr + r)
    if sl > 0:
        ql = tl.load(qsl_ptr + r + 1) - tl.load(qsl_ptr + r)
        p0 = (sl - ql) // PAGE
        p1 = (sl - 1) // PAGE
        offs_kv = tl.arange(0, KV_PAD)
        kmask = offs_kv < NKV
        for p in range(p0, p1 + 1):
            blk = tl.load(bt_ptr + r * stride_btr + p)
            rows = (l * NKV + offs_kv) * NB + blk
            tl.store(valid_ptr + rows, tl.zeros([KV_PAD], tl.int8), mask=kmask)
            slot = tl.load(p2s_ptr + rows, mask=kmask, other=-1)
            res = kmask & (slot >= 0)
            tl.store(p2s_ptr + rows, tl.full([KV_PAD], -1, tl.int32), mask=res)
            tl.store(s2p_ptr + (l * NKV + offs_kv) * S + slot,
                     tl.full([KV_PAD], -1, tl.int32), mask=res)


@triton.jit
def _vt_premirror_kernel(bt_row_ptr,   # (max_bt,) int32 — one request's row
                         veng_ptr,     # engine V int16 view
                         pool,         # mapped host pool int16
                         valid_ptr, p2s_ptr, s2p_ptr,   # [layer slices]
                         ctr_ptr,
                         p0, lidx, NB, S, NKV,
                         svb, svt, svh,
                         PAGE: tl.constexpr, D: tl.constexpr):
    """Mirror one request's newly-completed V pages [p0, p1) to the pool
    (prefill hook; runs in the eager/piecewise region)."""
    kv = tl.program_id(0)
    k = tl.program_id(1)
    p = p0 + k
    blk = tl.load(bt_row_ptr + p)
    offs_t = tl.arange(0, PAGE)
    offs_d = tl.arange(0, D)
    v = tl.load(veng_ptr + blk.to(tl.int64) * svb + kv * svh
                + offs_t[:, None] * svt + offs_d[None, :])
    pool_off = (((lidx * NB + blk) * NKV + kv).to(tl.int64) * (PAGE * D))
    tl.store(pool + pool_off + offs_t[:, None] * D + offs_d[None, :], v)
    tl.store(valid_ptr + kv * NB + blk, 1)
    slot = tl.load(p2s_ptr + kv * NB + blk)
    if slot >= 0:                       # stale residency from a prior owner
        tl.store(p2s_ptr + kv * NB + blk, -1)
        tl.store(s2p_ptr + kv * S + slot, -1)
    tl.atomic_add(ctr_ptr + 7, tl.cast(1, tl.int64))


@triton.jit
def _vt_sparse_decode_split_kernel(q_ptr, k_ptr, v_ptr, bt_ptr, tab_ptr,
                                   cnt_ptr, sl_ptr, m_ptr, l_ptr, acc_ptr,
                                   hot_ptr,      # (n_kv, S, page, d) bf16
                                   p2s_ptr,      # (n_kv, NB) int32
                                   sm_scale, NB, S,
                                   stride_qt, stride_qh,
                                   stride_kb, stride_kt, stride_kh,
                                   stride_vb, stride_vt, stride_vh,
                                   stride_btr, stride_tabr, stride_tabh,
                                   stride_cntr, stride_pr,
                                   G: tl.constexpr, G_PAD: tl.constexpr,
                                   PAGE: tl.constexpr, D: tl.constexpr,
                                   SPLIT: tl.constexpr, PPS_MIN: tl.constexpr):
    """sparse_decode._sparse_decode_split_kernel_b with V read through the
    DRAM-tier hot buffer (page2slot indirection) for complete resident pages;
    engine-V fallback otherwise (bitwise-identical bits in mirror mode)."""
    r = tl.program_id(0)
    kh = tl.program_id(1)
    sp = tl.program_id(2)
    cnt = tl.load(cnt_ptr + r * stride_cntr + kh)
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
                mask=gmask[:, None], other=0.0)

    m_i = tl.full([G_PAD], float("-inf"), tl.float32)
    l_i = tl.zeros([G_PAD], tl.float32)
    acc = tl.zeros([G_PAD, D], tl.float32)

    for j in tl.range(j0, j1, num_stages=3):
        pt = tl.load(tab_ptr + r * stride_tabr + kh * stride_tabh + j)
        blk = tl.load(bt_ptr + r * stride_btr + pt).to(tl.int64)
        tok = pt * PAGE + offs_t
        tmask = tok < seq_len
        k = tl.load(k_ptr + blk * stride_kb + kh * stride_kh
                    + offs_t[:, None] * stride_kt + offs_d[None, :],
                    mask=tmask[:, None], other=0.0)
        # ---- V source: hot buffer if complete + resident, else engine ----
        complete = ((pt + 1) * PAGE) <= seq_len
        slot = tl.load(p2s_ptr + kh * NB + blk)
        use_hot = complete & (slot >= 0)
        slot_c = tl.maximum(slot, 0)
        v_h = tl.load(hot_ptr + (kh * S + slot_c).to(tl.int64) * (PAGE * D)
                      + offs_t[:, None] * D + offs_d[None, :],
                      mask=tmask[:, None] & use_hot, other=0.0)
        v_e = tl.load(v_ptr + blk * stride_vb + kh * stride_vh
                      + offs_t[:, None] * stride_vt + offs_d[None, :],
                      mask=tmask[:, None] & (use_hot == 0), other=0.0)
        v = tl.where(use_hot, v_h, v_e)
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


def _kv_v_views(kv_cache: torch.Tensor):
    """(V bf16 view, V int16 bit view), both (nb, page, n_kv, d)."""
    c16 = kv_cache.view(torch.int16)
    if kv_cache.shape[0] == 2:                     # 0.11: (2, nb, page, kv, d)
        return kv_cache[1], c16[1]
    return kv_cache.select(1, 1), c16.select(1, 1)  # 0.24: (nb, 2, ...)


class DramValuesTier:
    """VALUES-COLD tier state machine over all layers of one engine."""

    def __init__(self, n_layers: int, num_blocks: int, n_kv: int, page: int,
                 d: int, num_slots: int, max_reqs: int, max_pages: int,
                 dtype: torch.dtype, device, layer_names,
                 max_pool_gb: float = 80.0):
        self.L, self.NB, self.n_kv = n_layers, num_blocks, n_kv
        self.page, self.d, self.S = page, d, num_slots
        self.R, self.MP = max_reqs, max_pages
        self.seg = page * d
        elem = torch.empty(0, dtype=dtype).element_size()
        self.seg_bytes = self.seg * elem
        pool_bytes = n_layers * num_blocks * n_kv * self.seg_bytes
        if pool_bytes > max_pool_gb * (1 << 30):
            raise RuntimeError(
                f"DRAM pool would be {pool_bytes / 2**30:.1f} GiB "
                f"(> cap {max_pool_gb}); shrink the engine block count "
                "(num_gpu_blocks_override) or raise "
                "KVCOMP_DYN_DRAM_MAX_POOL_GB")
        dev = torch.device(device)
        self.pool_host = torch.empty((n_layers, num_blocks, n_kv, page, d),
                                     dtype=dtype, pin_memory=True)
        self.pool = DevPtrTensor(host_device_pointer(self.pool_host),
                                 torch.int16, dev,
                                 tuple(self.pool_host.shape))
        self.hot = torch.zeros((n_layers, n_kv, num_slots, page, d),
                               dtype=dtype, device=dev)
        self.hot_i16 = self.hot.view(torch.int16)
        i32, i8 = torch.int32, torch.int8
        self.page2slot = torch.full((n_layers, n_kv, num_blocks), -1,
                                    dtype=i32, device=dev)
        self.slot2page = torch.full((n_layers, n_kv, num_slots), -1,
                                    dtype=i32, device=dev)
        self.lru_clock = torch.zeros((n_layers, n_kv, num_slots),
                                     dtype=i32, device=dev)
        self.pool_valid = torch.zeros((n_layers, n_kv, num_blocks),
                                      dtype=i8, device=dev)
        self.clock = torch.ones((1,), dtype=i32, device=dev)
        self.counters = torch.zeros((_VT_NCTR,), dtype=torch.int64,
                                    device=dev)
        # DEBUG: per-layer decode gt_hot mismatch count (non-perturbing atomic)
        self.gt_layer = torch.zeros((n_layers,), dtype=torch.int64, device=dev)
        self.overflow = torch.zeros((1,), dtype=i32, device=dev)
        self.miss_pages = torch.zeros((max_reqs, n_kv, max_pages),
                                      dtype=i32, device=dev)
        self.miss_cnt = torch.zeros((max_reqs, n_kv), dtype=i32, device=dev)
        self.victim_slots = torch.zeros((max_reqs, n_kv, max_pages),
                                        dtype=i32, device=dev)
        self._names = {n: i for i, n in enumerate(layer_names)}
        self._veng = {}          # id(kv_cache) -> (V bf16 view, V i16 view)
        self.disabled = False
        self.pool_gib = pool_bytes / 2**30
        self.hot_gib = self.hot.numel() * elem / 2**30
        self.state_gib = (sum(t.numel() * t.element_size() for t in
                              (self.page2slot, self.slot2page, self.lru_clock,
                               self.pool_valid, self.miss_pages,
                               self.miss_cnt, self.victim_slots))) / 2**30

    def layer_idx(self, name):
        return self._names.get(name)

    def _views(self, kv_cache):
        key = id(kv_cache)
        v = self._veng.get(key)
        if v is None:
            v = _kv_v_views(kv_cache)
            self._veng[key] = v
        return v

    # ---- once per STEP, outside the graph (metadata builder) -------------- #
    def invalidate_written(self, block_table, seq_lens, query_start_loc):
        n_req = seq_lens.shape[0]
        _vt_invalidate_kernel[(self.L, n_req)](
            block_table, seq_lens, query_start_loc,
            self.page2slot, self.slot2page, self.pool_valid,
            self.NB, self.S, block_table.stride(0),
            PAGE=self.page, NKV=self.n_kv,
            KV_PAD=triton.next_power_of_2(self.n_kv), num_warps=1)

    # ---- prefill hook (eager/piecewise region) ----------------------------- #
    def premirror(self, lidx: int, kv_cache, block_table, r: int,
                  p0: int, p1: int) -> None:
        if p1 <= p0:
            return
        _, v16 = self._views(kv_cache)
        _vt_premirror_kernel[(self.n_kv, p1 - p0)](
            block_table[r], v16, self.pool,
            self.pool_valid[lidx], self.page2slot[lidx], self.slot2page[lidx],
            self.counters, p0, lidx, self.NB, self.S, self.n_kv,
            v16.stride(0), v16.stride(1), v16.stride(2),
            PAGE=self.page, D=self.d, num_warps=4)

    # ---- per decode step, per layer (INSIDE the captured graph) ----------- #
    def step(self, lidx: int, page_table, page_cnt, block_table, seq_lens,
             kv_cache, n_req: int) -> None:
        _, v16 = self._views(kv_cache)
        n_kv, S, NB, MP = self.n_kv, self.S, self.NB, self.MP
        self.clock += 1
        if _P2_NOHIT:            # diagnostic: force re-gather every step
            self.page2slot[lidx].fill_(-1)
        _vt_miss_diff_kernel[(n_req, n_kv)](
            page_table, page_cnt, block_table, seq_lens,
            self.page2slot[lidx], self.lru_clock[lidx], self.clock,
            self.miss_pages, self.miss_cnt, self.counters,
            NB, S, MP, n_kv, block_table.stride(0), page_table.stride(0),
            page_cnt.stride(0), PAGE=self.page, BLOCK=256, num_warps=4)
        _vt_select_victims_kernel[(n_kv,)](
            self.miss_pages, self.miss_cnt,
            self.page2slot[lidx], self.slot2page[lidx], self.lru_clock[lidx],
            self.clock, self.victim_slots, self.counters, self.overflow,
            n_req, NB, S, MP, self.miss_pages.stride(0),
            self.miss_cnt.stride(0), BLOCK_S=1024, num_warps=4)
        _vt_gather_kernel[(n_kv, n_req * MP)](
            self.pool, self.hot_i16[lidx], v16, self.pool_valid[lidx],
            self.miss_pages, self.miss_cnt, self.victim_slots, self.counters,
            lidx, NB, S, MP, n_kv, self.miss_pages.stride(0),
            self.miss_cnt.stride(0),
            v16.stride(0), v16.stride(1), v16.stride(2),
            PAGE=self.page, D=self.d, num_warps=4)

    # ---- telemetry (syncs; call outside the graph, sparingly) ------------- #
    def read_counters(self) -> dict:
        c = [int(x) for x in self.counters.cpu()]
        served = c[0] + c[1]
        return {"hits": c[0], "misses": c[1], "evictions": c[2],
                "segs_pool": c[3], "segs_engine": c[4], "bypass": c[5],
                "fallback": c[6], "premirror_segs": c[7],
                "hit_rate": c[0] / served if served else float("nan"),
                "bytes_pool": c[3] * self.seg_bytes,
                "bytes_engine": c[4] * self.seg_bytes,
                "overflow": int(self.overflow.cpu()),
                "clock": int(self.clock.cpu())}


def sparse_paged_decode_batched_dram(q, kv_cache, block_table, seq_lens,
                                     st, n_req: int, scale: float,
                                     out, tier: DramValuesTier,
                                     lidx: int) -> None:
    """Batched Stage B with V served from the DRAM tier's hot buffer.

    Drop-in for sparse_decode.sparse_paged_decode_batched (same contract:
    2 fixed-shape launches, writes rows [0, n_req) of `out` in place, no
    allocation, no host sync — safe inside FULL CUDA graphs). Must run after
    tier.step(lidx, ...) for this layer/step."""
    try:
        from .sparse_decode import _merge_splits_kernel_b, _pps_min
        from .select_pages import _kv_views
    except ImportError:                            # flat-module import
        from sparse_decode import _merge_splits_kernel_b, _pps_min
        from select_pages import _kv_views
    K, V = _kv_views(kv_cache)
    _, page, n_kv, d = K.shape
    G = st.G
    split = st.split

    _vt_sparse_decode_split_kernel[(n_req, n_kv, split)](
        q, K, V, block_table, st.page_table, st.page_cnt, seq_lens,
        st.m_part, st.l_part, st.acc_part,
        tier.hot[lidx], tier.page2slot[lidx],
        scale, tier.NB, tier.S,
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


# =========================================================================== #
# P2: K-ONLY ENGINE CACHE (KVCOMP_DYN_DRAM=2) — realize the VRAM saving.      #
#                                                                             #
# The engine block pool holds K only (FullAttentionSpec.head_size_v=0 spec    #
# patch in dynkv_backend_v1.register(); kv_cache shape (nb, 1, page, n_kv,    #
# d)); num_gpu_blocks DOUBLES at the same gpu_memory_utilization. V lives in: #
#   * a bounded per-layer V-STAGING POOL v_pool (L, NV, page, n_kv, d) in     #
#     VRAM for pages not yet flushed (partial tail pages + the whole prefix   #
#     of a prefilling request), plus                                          #
#   * the P1 pinned device-mapped host pool (exact V bits of every flushed    #
#     page) served through the P1 hot-buffer/residency machinery.            #
#                                                                             #
# Lifecycle is keyed by PHYSICAL engine block id, all state device-resident,  #
# all per-step logic device kernels launched from the metadata builder       #
# OUTSIDE the captured graph (begin_step) — no host syncs anywhere:           #
#   vbo (NB,) int32          engine block -> staged v-block (-1 = not staged) #
#   v_flushed (NB,) int8     staged bits copied to the pinned pool (all L)    #
#   v_free_stack/_top        device free-list (vector-atomic push/pop)        #
#   v_slot_mapping           per-token V write slots (refreshed per step,     #
#                            persistent buffer -> graph-safe scatter)         #
# Invariant (correctness of every V read): a COMPLETE written page always     #
# has vbo >= 0 (staged) OR pool_valid = 1 for all (l, kv) (flushed): a        #
# v-block is freed only AFTER its flush copy is enqueued on the same stream.  #
# Violations are counted (verr), never silent.                                #
#                                                                             #
# Per-step (build, outside graph): invalidate_written (P1) -> clear           #
# v_flushed of rewritten pages -> flush-collect (claim + free for decode      #
# requests) -> flush-copy (v_pool -> pinned pool, all layers) -> v_slot fill  #
# -> valloc (CAS) -> v_slot scatter values.                                   #
# Per-layer in-graph: scatter K -> engine / V -> v_pool (write path, replaces #
# reshape_and_cache_flash), then decode = P1 miss-diff/victims + P2 gather    #
# (pool or v_pool source) + Stage-B with a 3-way V source (hot | staged |     #
# pinned pool zero-copy).  Prefill = gather K (engine) + V (staged/pinned)    #
# into contiguous scratch + one FA varlen call (dynkv_backend_v1).            #
# =========================================================================== #


@triton.jit
def _p2_scatter_kv_kernel(key_ptr, val_ptr, kc_ptr, vp_ptr,
                          slot_ptr, vslot_ptr, vr_ptr,
                          skt, skh, svt, svh,
                          kcb, kct, kch,
                          vpb, vpt, vph,
                          NKV: tl.constexpr, KV_PAD: tl.constexpr,
                          D: tl.constexpr, PAGE: tl.constexpr,
                          VREF: tl.constexpr):
    """Write path: K -> engine K-only cache via slot_mapping, V -> v_pool via
    v_slot_mapping. Bitwise copies (bf16 load/store, no arithmetic); negative
    slots skipped (padding semantics of reshape_and_cache_flash).

    VREF (debug): ALSO write value -> v_ref at the engine K slot (never gated on
    the staging lifecycle -> non-blind V ground truth; layout == K cache)."""
    t = tl.program_id(0)
    offs_kv = tl.arange(0, KV_PAD)
    offs_d = tl.arange(0, D)
    kmask = offs_kv < NKV
    slot = tl.load(slot_ptr + t)
    if slot >= 0:
        k = tl.load(key_ptr + t * skt + offs_kv[:, None] * skh
                    + offs_d[None, :], mask=kmask[:, None], other=0.0)
        blk = slot // PAGE
        off = slot % PAGE
        tl.store(kc_ptr + blk.to(tl.int64) * kcb + off * kct
                 + offs_kv[:, None] * kch + offs_d[None, :], k,
                 mask=kmask[:, None])
        if VREF:
            vr = tl.load(val_ptr + t * svt + offs_kv[:, None] * svh
                         + offs_d[None, :], mask=kmask[:, None], other=0.0)
            tl.store(vr_ptr + blk.to(tl.int64) * kcb + off * kct
                     + offs_kv[:, None] * kch + offs_d[None, :], vr,
                     mask=kmask[:, None])
    vs = tl.load(vslot_ptr + t)
    if vs >= 0:
        v = tl.load(val_ptr + t * svt + offs_kv[:, None] * svh
                    + offs_d[None, :], mask=kmask[:, None], other=0.0)
        vb = vs // PAGE
        voff = vs % PAGE
        tl.store(vp_ptr + vb.to(tl.int64) * vpb + voff * vpt
                 + offs_kv[:, None] * vph + offs_d[None, :], v,
                 mask=kmask[:, None])


@triton.jit
def _p2_vflush_clear_kernel(bt_ptr, sl_ptr, qsl_ptr, vfl_ptr,
                            stride_btr, PAGE: tl.constexpr):
    """Clear v_flushed for every page written this step (block reuse /
    chunked prefill: the pinned-pool copy is stale for rewritten content)."""
    r = tl.program_id(0)
    sl = tl.load(sl_ptr + r)
    ql = tl.load(qsl_ptr + r + 1) - tl.load(qsl_ptr + r)
    if (sl > 0) & (ql > 0):
        p0 = (sl - ql) // PAGE
        p1 = (sl - 1) // PAGE
        for p in range(p0, p1 + 1):
            blk = tl.load(bt_ptr + r * stride_btr + p)
            tl.store(vfl_ptr + blk, 0)


@triton.jit
def _p2_flush_collect_kernel(bt_ptr, sl_ptr, qsl_ptr,
                             vbo_ptr, vfl_ptr,
                             flist_ptr, fcnt_ptr,
                             stack_ptr, top_ptr, ctr_ptr,
                             stride_btr, MAXF, N_REQ,
                             PAGE: tl.constexpr, BLOCK: tl.constexpr):
    """Collect complete-WRITTEN pages whose staged V is not yet flushed into
    the flush list (claim via atomic_xchg on v_flushed), and for requests
    PAST PREFILL (q_len == 1 proxy) free their staged v-blocks (only ever
    after the flush claim, so the same-stream flush copy reads them first).

    Launched with grid (1,) and SERIALIZED over requests: the flush list
    index (fcnt), the overflow rollback, and the free-stack top are shared
    mutable state, and a per-request (n_req,) grid raced across concurrent
    request-programs (manifested as wrong V on multi-request long-context
    decode). One program iterating requests removes the cross-program race;
    the per-page vector atomics within a request remain lane-distinct."""
    for r in range(N_REQ):
        sl = tl.load(sl_ptr + r)
        ql = tl.load(qsl_ptr + r + 1) - tl.load(qsl_ptr + r)
        if (sl > 0) & (ql > 0):
            ctx = sl - ql                # tokens written by PRIOR steps
            np_ctx = ctx // PAGE         # complete pages with settled content
            decode = ql == 1
            for p0 in range(0, np_ctx, BLOCK):
                offs = p0 + tl.arange(0, BLOCK)
                pmask = offs < np_ctx
                blk = tl.load(bt_ptr + r * stride_btr + offs, mask=pmask,
                              other=0)
                vb = tl.load(vbo_ptr + blk, mask=pmask, other=-1)
                act = pmask & (vb >= 0)
                fl = tl.atomic_xchg(vfl_ptr + blk,
                                    tl.full([BLOCK], 1, tl.int32), mask=act)
                new = act & (fl == 0)
                # per-lane distinct flush-list indices (vector atomic)
                fptr = fcnt_ptr + offs * 0
                i = tl.atomic_add(fptr, tl.full([BLOCK], 1, tl.int32),
                                  mask=new)
                ok = new & (i < MAXF)
                tl.store(flist_ptr + i * 2 + 0, blk, mask=ok)
                tl.store(flist_ptr + i * 2 + 1, vb, mask=ok)
                over = new & (i >= MAXF)
                n_over = tl.sum(over.to(tl.int32), axis=0)
                if n_over > 0:
                    tl.atomic_add(fcnt_ptr, -n_over)
                    tl.atomic_add(ctr_ptr + 11, n_over.to(tl.int64))
                tl.store(vfl_ptr + blk, tl.zeros([BLOCK], tl.int32),
                         mask=over)   # retry next step
                if decode:
                    # free = claim the mapping; flush of these blocks is
                    # either done (fl==1 earlier) or enqueued THIS step.
                    fre = act & (over == 0)
                    old = tl.atomic_xchg(vbo_ptr + blk,
                                         tl.full([BLOCK], -1, tl.int32),
                                         mask=fre)
                    do = fre & (old >= 0)
                    tptr = top_ptr + offs * 0
                    j = tl.atomic_add(tptr, tl.full([BLOCK], 1, tl.int32),
                                      mask=do)
                    tl.store(stack_ptr + j, old, mask=do)


@triton.jit
def _p2_flush_copy_kernel(vp_ptr, pool, valid_ptr,
                          flist_ptr, fcnt_ptr, ctr_ptr,
                          vr_ptr,        # DEBUG v_ref bf16 (L,NB,page,n_kv,d)
                          NB, NV, MAXF, NKV: tl.constexpr,
                          svl, svb, svt, svh,
                          svrl, svrb, svrt, svrh,
                          PAGE: tl.constexpr, D: tl.constexpr,
                          VREF: tl.constexpr):
    """Copy flushed pages v_pool -> pinned host pool for ALL layers/KV heads
    and set pool_valid (bit-exact int16 stores).

    VREF (debug): check the flush SOURCE v_pool[l,vb] against v_ref[l,blk] —
    a mismatch means the (blk, vb) flush-list pairing (or v_pool content) is
    wrong at flush time (counted as g_flush_bad)."""
    i = tl.program_id(0)
    l = tl.program_id(1)
    cnt = tl.minimum(tl.load(fcnt_ptr), MAXF)
    if i < cnt:
        blk = tl.load(flist_ptr + i * 2 + 0).to(tl.int64)
        vb = tl.load(flist_ptr + i * 2 + 1).to(tl.int64)
        offs_t = tl.arange(0, PAGE)
        offs_d = tl.arange(0, D)
        for kv in range(NKV):
            v = tl.load(vp_ptr + l * svl + vb * svb
                        + offs_t[:, None] * svt + kv * svh + offs_d[None, :])
            pool_off = (((l * NB + blk) * NKV + kv).to(tl.int64) * (PAGE * D))
            tl.store(pool + pool_off + offs_t[:, None] * D + offs_d[None, :],
                     v.to(tl.int16, bitcast=True))
            tl.store(valid_ptr + (l * NKV + kv) * NB + blk,
                     tl.cast(1, tl.int8))
            if VREF:
                vr_off = (l.to(tl.int64) * svrl + blk * svrb)   # blk already i64
                vref = tl.load(vr_ptr + vr_off
                               + offs_t[:, None] * svrt + kv * svrh
                               + offs_d[None, :])
                nbad = tl.sum((v != vref).to(tl.int32))
                if nbad > 0:
                    tl.atomic_add(ctr_ptr + 17, tl.cast(1, tl.int64))
        if l == 0:
            tl.atomic_add(ctr_ptr + 10, tl.cast(1, tl.int64))


@triton.jit
def _p2_valloc_kernel(bt_ptr, sl_ptr, qsl_ptr,
                      vbo_ptr, stack_ptr, top_ptr, ctr_ptr,
                      stride_btr, N_REQ, PAGE: tl.constexpr):
    """Allocate v-blocks for every page written this step. Serialized over
    requests (grid (1,)): the free-stack top is shared mutable state and a
    per-request (n_req,) grid raced when popping FREED blocks (the path
    NOFLUSH never exercises), assigning one staging block to two requests
    -> silent V corruption on multi-request long-context decode. CAS still
    guards duplicate claims of a shared engine block within a request."""
    for r in range(N_REQ):
        sl = tl.load(sl_ptr + r)
        ql = tl.load(qsl_ptr + r + 1) - tl.load(qsl_ptr + r)
        if (sl > 0) & (ql > 0):
            p0 = (sl - ql) // PAGE
            p1 = (sl - 1) // PAGE
            for p in range(p0, p1 + 1):
                tl.atomic_add(ctr_ptr + 18, tl.cast(1, tl.int64))  # DEBUG iters
                blk = tl.load(bt_ptr + r * stride_btr + p)
                vb = tl.load(vbo_ptr + blk)
                if vb < 0:
                    idx = tl.atomic_add(top_ptr, -1) - 1
                    if idx < 0:
                        tl.atomic_add(top_ptr, 1)
                        tl.atomic_add(ctr_ptr + 9, tl.cast(1, tl.int64))
                    else:
                        nv = tl.load(stack_ptr + idx)
                        old = tl.atomic_cas(vbo_ptr + blk, -1, nv)
                        if old != -1:  # someone else claimed it: return ours
                            j = tl.atomic_add(top_ptr, 1)
                            tl.store(stack_ptr + j, nv)
                        else:
                            tl.atomic_add(ctr_ptr + 19, tl.cast(1, tl.int64))


@triton.jit
def _p2_vslot_kernel(bt_ptr, sl_ptr, qsl_ptr, vbo_ptr, vslot_ptr, ctr_ptr,
                     stride_btr, PAGE: tl.constexpr, BLOCK: tl.constexpr):
    """Fill v_slot_mapping for this step's tokens from the allocated
    v-blocks (runs after _p2_valloc_kernel)."""
    r = tl.program_id(0)
    tb = tl.program_id(1)
    sl = tl.load(sl_ptr + r)
    q0 = tl.load(qsl_ptr + r)
    ql = tl.load(qsl_ptr + r + 1) - q0
    if (sl <= 0) | (ql <= 0):
        return
    i = tb * BLOCK + tl.arange(0, BLOCK)
    tmask = i < ql
    pos = sl - ql + i
    p = pos // PAGE
    blk = tl.load(bt_ptr + r * stride_btr + p, mask=tmask, other=0)
    vb = tl.load(vbo_ptr + blk, mask=tmask, other=-1)
    val = tl.where(vb >= 0, vb * PAGE + pos % PAGE, -1).to(tl.int64)
    tl.store(vslot_ptr + q0 + i, val, mask=tmask)
    n_lost = tl.sum((tmask & (vb < 0)).to(tl.int64), axis=0)
    if n_lost > 0:
        tl.atomic_add(ctr_ptr + 8, n_lost)


@triton.jit
def _p2_gather_kernel(pool,            # mapped host pool int16 (full, L-major)
                      hot_ptr,         # (n_kv, S, page, d) int16 [layer slice]
                      vp_ptr,          # v_pool bf16 [layer slice]
                      vbo_ptr,         # (NB,) int32
                      valid_ptr,       # (n_kv, NB) int8 [layer slice]
                      mpage_ptr, mcnt_ptr, victim_ptr, ctr_ptr,
                      vr_ptr,          # DEBUG v_ref bf16 (L,NB,page,n_kv,d)
                      lidx, NB, S, MP, NKV, stride_tr, stride_cr,
                      svb, svt, svh,
                      svrl, svrb, svrt, svrh,
                      PAGE: tl.constexpr, D: tl.constexpr,
                      VREF: tl.constexpr):
    """P1 gather with the engine-V write-through source replaced by the
    V-staging pool (vbo indirection). pool_valid -> zero-copy DRAM read;
    staged -> v_pool read + write-through to the pool; neither -> invariant
    violation (counted, pool bits used so no crash).

    Grid (n_req * MP, n_kv): the big product rides the X dimension (2^31
    limit; Y/Z cap at 65535)."""
    j = tl.program_id(0)
    kv = tl.program_id(1)
    r = j // MP
    i = j % MP
    m = tl.load(mcnt_ptr + r * stride_cr + kv)
    if i < m:
        slot = tl.load(victim_ptr + r * stride_tr + kv * MP + i)
        if slot >= 0:
            blk = tl.load(mpage_ptr + r * stride_tr + kv * MP + i)
            vld = tl.load(valid_ptr + kv * NB + blk)
            offs_t = tl.arange(0, PAGE)
            offs_d = tl.arange(0, D)
            tile = offs_t[:, None] * D + offs_d[None, :]
            pool_off = (((lidx * NB + blk) * NKV + kv).to(tl.int64)
                        * (PAGE * D))
            hot_off = ((kv * S + slot).to(tl.int64) * (PAGE * D))
            one = tl.cast(1, tl.int64)
            if vld > 0:
                # the DRAM read: zero-copy gather over PCIe
                vpin = tl.load(pool + pool_off + tile)
                tl.store(hot_ptr + hot_off + tile, vpin)
                tl.atomic_add(ctr_ptr + 3, one)
                if VREF:  # is the PINNED source correct? (flush/pinned bug)
                    vr_off = (lidx * NB + blk).to(tl.int64) * svrb
                    vref = tl.load(vr_ptr + vr_off
                                   + offs_t[:, None] * svrt + kv * svrh
                                   + offs_d[None, :])
                    nbad = tl.sum((vpin.to(tl.bfloat16, bitcast=True)
                                   != vref).to(tl.int32))
                    if nbad > 0:
                        tl.atomic_add(ctr_ptr + 15, one)
            else:
                vb = tl.load(vbo_ptr + blk)
                if vb >= 0:
                    # staged source + lazy write-through (P1 semantics with
                    # v_pool instead of the engine V half)
                    vstg = tl.load(vp_ptr + vb.to(tl.int64) * svb + kv * svh
                                   + offs_t[:, None] * svt + offs_d[None, :])
                    v16 = vstg.to(tl.int16, bitcast=True)
                    tl.store(hot_ptr + hot_off + tile, v16)
                    tl.store(pool + pool_off + tile, v16)
                    tl.store(valid_ptr + kv * NB + blk, tl.cast(1, tl.int8))
                    tl.atomic_add(ctr_ptr + 4, one)
                    if VREF:  # is the STAGED source correct? (scatter/valloc bug)
                        vr_off = (lidx * NB + blk).to(tl.int64) * svrb
                        vref = tl.load(vr_ptr + vr_off
                                       + offs_t[:, None] * svrt + kv * svrh
                                       + offs_d[None, :])
                        nbad = tl.sum((vstg != vref).to(tl.int32))
                        if nbad > 0:
                            tl.atomic_add(ctr_ptr + 16, one)
                else:
                    # invariant violation: neither staged nor flushed
                    vlost = tl.load(pool + pool_off + tile)
                    tl.store(hot_ptr + hot_off + tile, vlost)
                    tl.atomic_add(ctr_ptr + 8, one)


@triton.jit
def _p2_sparse_decode_split_kernel(q_ptr, k_ptr, bt_ptr, tab_ptr,
                                   cnt_ptr, sl_ptr, m_ptr, l_ptr, acc_ptr,
                                   hot_ptr,      # (n_kv, S, page, d) bf16
                                   p2s_ptr,      # (n_kv, NB) int32
                                   vp_ptr,       # v_pool bf16 [layer slice]
                                   vbo_ptr,      # (NB,) int32
                                   pool,         # mapped host pool int16
                                   ctr_ptr, vr_ptr, gtl_ptr,  # DEBUG ctr+v_ref+per-layer
                                   sm_scale, lidx, NB, S,
                                   stride_qt, stride_qh,
                                   stride_kb, stride_kt, stride_kh,
                                   svb, svt, svh,
                                   svrb, svrt, svrh,
                                   stride_btr, stride_tabr, stride_tabh,
                                   stride_cntr, stride_pr,
                                   NKV: tl.constexpr,
                                   G: tl.constexpr, G_PAD: tl.constexpr,
                                   PAGE: tl.constexpr, D: tl.constexpr,
                                   SPLIT: tl.constexpr, PPS_MIN: tl.constexpr,
                                   VREF: tl.constexpr, VFROMREF: tl.constexpr,
                                   VFR_SRC: tl.constexpr):
    """Stage-B split kernel with a 3-way V source and NO engine V half:
    hot buffer (complete resident) | v_pool (staged: partial tail page,
    not-yet-flushed) | pinned host pool zero-copy (flushed, overflow
    fallback). Bit patterns identical to the P1 kernel's inputs, math
    identical -> outputs bitwise equal to DRAM=1."""
    r = tl.program_id(0)
    kh = tl.program_id(1)
    sp = tl.program_id(2)
    cnt = tl.load(cnt_ptr + r * stride_cntr + kh)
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
                mask=gmask[:, None], other=0.0)

    m_i = tl.full([G_PAD], float("-inf"), tl.float32)
    l_i = tl.zeros([G_PAD], tl.float32)
    acc = tl.zeros([G_PAD, D], tl.float32)

    for j in tl.range(j0, j1, num_stages=3):
        pt = tl.load(tab_ptr + r * stride_tabr + kh * stride_tabh + j)
        blk = tl.load(bt_ptr + r * stride_btr + pt).to(tl.int64)
        tok = pt * PAGE + offs_t
        tmask = tok < seq_len
        k = tl.load(k_ptr + blk * stride_kb + kh * stride_kh
                    + offs_t[:, None] * stride_kt + offs_d[None, :],
                    mask=tmask[:, None], other=0.0)
        # ---- V source: hot | staged v_pool | pinned pool ----
        complete = ((pt + 1) * PAGE) <= seq_len
        slot = tl.load(p2s_ptr + kh * NB + blk)
        vb = tl.load(vbo_ptr + blk)
        use_hot = complete & (slot >= 0)
        use_stg = (use_hot == 0) & (vb >= 0)
        use_pin = (use_hot == 0) & (vb < 0)
        slot_c = tl.maximum(slot, 0)
        vb_c = tl.maximum(vb, 0).to(tl.int64)
        v_h = tl.load(hot_ptr + (kh * S + slot_c).to(tl.int64) * (PAGE * D)
                      + offs_t[:, None] * D + offs_d[None, :],
                      mask=tmask[:, None] & use_hot, other=0.0)
        v_s = tl.load(vp_ptr + vb_c * svb + kh * svh
                      + offs_t[:, None] * svt + offs_d[None, :],
                      mask=tmask[:, None] & use_stg, other=0.0)
        pool_off = (((lidx * NB + blk) * NKV + kh).to(tl.int64) * (PAGE * D))
        v_p16 = tl.load(pool + pool_off + offs_t[:, None] * D
                        + offs_d[None, :],
                        mask=tmask[:, None] & use_pin, other=0)
        v_p = v_p16.to(tl.bfloat16, bitcast=True)
        v = tl.where(use_hot, v_h, tl.where(use_stg, v_s, v_p))
        if VREF:  # end-to-end: is the SERVED V correct? attribute to its source
            vr_off = (lidx * NB + blk).to(tl.int64) * svrb
            vrefp = tl.load(vr_ptr + vr_off + offs_t[:, None] * svrt
                            + kh * svrh + offs_d[None, :],
                            mask=tmask[:, None], other=0.0)
            nbad = tl.sum(((v != vrefp) & tmask[:, None]).to(tl.int32))
            if nbad > 0:
                if use_hot:
                    tl.atomic_add(ctr_ptr + 12, tl.cast(1, tl.int64))
                    tl.atomic_add(gtl_ptr + lidx, tl.cast(1, tl.int64))
                elif use_stg:
                    tl.atomic_add(ctr_ptr + 13, tl.cast(1, tl.int64))
                else:
                    tl.atomic_add(ctr_ptr + 14, tl.cast(1, tl.int64))
            if VFROMREF:      # force TRUE V (per-source) -> which source is wrong?
                sub = ((VFR_SRC == 0)
                       | ((VFR_SRC == 1) & use_hot)
                       | ((VFR_SRC == 2) & use_stg)
                       | ((VFR_SRC == 3) & use_pin))
                v = tl.where(sub, vrefp, v)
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
def _p2_prefill_gather_kernel(kc_ptr, vp_ptr, pool, vbo_ptr, valid_ptr,
                              bt_ptr, sl_ptr, cuk_ptr,
                              kout_ptr, vout_ptr, ctr_ptr,
                              lidx, NB, MAXP,
                              kcb, kct, kch,
                              svb, svt, svh,
                              stride_btr, sko_t, sko_h, svo_t, svo_h,
                              NKV: tl.constexpr,
                              PAGE: tl.constexpr, D: tl.constexpr):
    """Gather the batch's K (engine pages) and V (staged v_pool or pinned
    pool) into contiguous varlen scratch (total_k, n_kv, d) for the FA
    prefill call. Bitwise copies; no PCIe unless a prefix-cache-hit page's
    v-block was already flushed+freed (pool source, still exact bits)."""
    j = tl.program_id(0)
    kv = tl.program_id(1)
    r = j // MAXP
    p = j % MAXP
    sl = tl.load(sl_ptr + r)
    if p * PAGE < sl:
        blk = tl.load(bt_ptr + r * stride_btr + p).to(tl.int64)
        offs_t = tl.arange(0, PAGE)
        offs_d = tl.arange(0, D)
        tok = p * PAGE + offs_t
        tmask = tok < sl
        k = tl.load(kc_ptr + blk * kcb + offs_t[:, None] * kct + kv * kch
                    + offs_d[None, :], mask=tmask[:, None], other=0.0)
        dst = (tl.load(cuk_ptr + r) + tok).to(tl.int64)
        tl.store(kout_ptr + dst[:, None] * sko_t + kv * sko_h
                 + offs_d[None, :], k, mask=tmask[:, None])
        vb = tl.load(vbo_ptr + blk)
        stg = vb >= 0
        vb_c = tl.maximum(vb, 0).to(tl.int64)
        v_s = tl.load(vp_ptr + vb_c * svb + offs_t[:, None] * svt + kv * svh
                      + offs_d[None, :], mask=tmask[:, None] & stg, other=0.0)
        pool_off = ((lidx * NB + blk) * NKV + kv).to(tl.int64) * (PAGE * D)
        v_p16 = tl.load(pool + pool_off + offs_t[:, None] * D
                        + offs_d[None, :],
                        mask=tmask[:, None] & (stg == 0), other=0)
        v = tl.where(stg, v_s, v_p16.to(tl.bfloat16, bitcast=True))
        tl.store(vout_ptr + dst[:, None] * svo_t + kv * svo_h
                 + offs_d[None, :], v, mask=tmask[:, None])
        if stg == 0:
            vld = tl.load(valid_ptr + kv * NB + blk)
            if vld == 0:
                tl.atomic_add(ctr_ptr + 8, tl.cast(1, tl.int64))


class DramValuesTierP2(DramValuesTier):
    """K-only engine cache tier: P1 machinery + V-staging pool + lifecycle."""

    def __init__(self, n_layers: int, num_blocks: int, n_kv: int, page: int,
                 d: int, num_slots: int, max_reqs: int, max_pages: int,
                 dtype: torch.dtype, device, layer_names,
                 max_pool_gb: float = 80.0, nv_blocks: int = 0,
                 max_tokens: int = 8192, max_flush: int = 0):
        super().__init__(n_layers, num_blocks, n_kv, page, d, num_slots,
                         max_reqs, max_pages, dtype, device, layer_names,
                         max_pool_gb=max_pool_gb)
        dev = torch.device(device)
        if nv_blocks <= 0:
            nv_blocks = 2 * max_pages + 4 * max_reqs
        if max_flush <= 0:
            max_flush = (max_tokens + page - 1) // page + 2 * max_reqs + 64
        _mf = int(_os.environ.get("KVCOMP_DYN_DRAM_MAXF", "0"))
        if _mf > 0:
            max_flush = _mf
        self.NV = nv_blocks
        self.MAXF = max_flush
        self.max_tokens = max_tokens
        self.v_pool = torch.zeros((n_layers, nv_blocks, page, n_kv, d),
                                  dtype=dtype, device=dev)
        # DEBUG (_P2_VREF): resident non-blind V ground truth, layout == K cache
        # (L, NB, page, n_kv, d). Written unconditionally from `value` via the
        # engine K slot_mapping. Same footprint as a full V cache -> debug only.
        self.v_ref = (torch.zeros((n_layers, num_blocks, page, n_kv, d),
                                  dtype=dtype, device=dev)
                      if _P2_VREF else None)
        self._vref_dumped = False
        self._pin_dumped = False
        i32 = torch.int32
        self.vbo = torch.full((num_blocks,), -1, dtype=i32, device=dev)
        self.v_flushed = torch.zeros((num_blocks,), dtype=i32, device=dev)
        self.v_free_stack = torch.arange(nv_blocks, dtype=i32, device=dev)
        self.v_free_top = torch.full((1,), nv_blocks, dtype=i32, device=dev)
        self.v_slot_mapping = torch.full((max_tokens,), -1, dtype=torch.int64,
                                         device=dev)
        self.flush_list = torch.zeros((max_flush, 2), dtype=i32, device=dev)
        self.flush_cnt = torch.zeros((1,), dtype=i32, device=dev)
        self.cu_k = torch.zeros((max_reqs + 2,), dtype=i32, device=dev)
        self._cu_pin = torch.zeros((max_reqs + 2,), dtype=i32,
                                   pin_memory=True)
        self.k_scratch: torch.Tensor | None = None
        self.v_scratch: torch.Tensor | None = None
        elem = torch.empty(0, dtype=dtype).element_size()
        self.vpool_gib = self.v_pool.numel() * elem / 2**30

    # ---- write path (in-graph; replaces reshape_and_cache_flash) ---------- #
    def write_kv(self, lidx: int, key: torch.Tensor, value: torch.Tensor,
                 kv_cache: torch.Tensor, slot_mapping: torch.Tensor) -> None:
        n = slot_mapping.shape[0]
        if n == 0:
            return
        K = kv_cache.select(1, 0)              # (nb, page, n_kv, d)
        vp = self.v_pool[lidx]                 # (NV, page, n_kv, d)
        vr = self.v_ref[lidx] if _P2_VREF else K   # v_ref layout == K cache
        _p2_scatter_kv_kernel[(n,)](
            key, value, K, vp, slot_mapping, self.v_slot_mapping, vr,
            key.stride(0), key.stride(1), value.stride(0), value.stride(1),
            K.stride(0), K.stride(1), K.stride(2),
            vp.stride(0), vp.stride(1), vp.stride(2),
            NKV=self.n_kv, KV_PAD=triton.next_power_of_2(self.n_kv),
            D=self.d, PAGE=self.page, VREF=_P2_VREF, num_warps=4)

    # ---- once per STEP, outside the graph (metadata builder) -------------- #
    def begin_step(self, block_table, seq_lens, query_start_loc,
                   max_query_len: int, n_tokens: int,
                   capture: bool = False) -> None:
        n_req = seq_lens.shape[0]
        sbt = block_table.stride(0)
        if n_tokens > self.max_tokens:
            raise RuntimeError(
                f"DRAM P2: step has {n_tokens} tokens > v_slot_mapping "
                f"capacity {self.max_tokens}; raise the builder sizing")
        # P1 invariant: rewritten pages lose pool validity + hot residency.
        self.invalidate_written(block_table, seq_lens, query_start_loc)
        self.v_slot_mapping[:n_tokens].fill_(-1)
        if capture:
            return          # dummy tables/lens: never mutate the allocator
        if not _P2_NOFLUSH:      # diagnostic: keep all V in staging (no pinned)
            _p2_vflush_clear_kernel[(n_req,)](
                block_table, seq_lens, query_start_loc, self.v_flushed,
                sbt, PAGE=self.page, num_warps=1)
            self.flush_cnt.zero_()
            _p2_flush_collect_kernel[(1,)](
                block_table, seq_lens, query_start_loc,
                self.vbo, self.v_flushed, self.flush_list, self.flush_cnt,
                self.v_free_stack, self.v_free_top, self.counters,
                sbt, self.MAXF, n_req, PAGE=self.page, BLOCK=128, num_warps=1)
            vr = self.v_ref if _P2_VREF else self.v_pool
            _p2_flush_copy_kernel[(self.MAXF, self.L)](
                self.v_pool, self.pool, self.pool_valid,
                self.flush_list, self.flush_cnt, self.counters,
                vr,
                self.NB, self.NV, self.MAXF, NKV=self.n_kv,
                svl=self.v_pool.stride(0), svb=self.v_pool.stride(1),
                svt=self.v_pool.stride(2), svh=self.v_pool.stride(3),
                svrl=vr.stride(0), svrb=vr.stride(1),
                svrt=vr.stride(2), svrh=vr.stride(3),
                PAGE=self.page, D=self.d, VREF=_P2_VREF, num_warps=4)
            if False and _P2_VREF and not self._vref_dumped:  # DISABLED (perturbs)
                self._vref_dumped = self._vref_burst_dump()
        _p2_valloc_kernel[(1,)](
            block_table, seq_lens, query_start_loc,
            self.vbo, self.v_free_stack, self.v_free_top, self.counters,
            sbt, n_req, PAGE=self.page, num_warps=1)
        _p2_vslot_kernel[(n_req, triton.cdiv(max(max_query_len, 1), 256))](
            block_table, seq_lens, query_start_loc, self.vbo,
            self.v_slot_mapping, self.counters,
            sbt, PAGE=self.page, BLOCK=256, num_warps=2)
        if _P2_CHECKVBO:
            import torch as _t
            v = self.vbo[self.vbo >= 0]
            u = _t.unique(v).numel()
            top = int(self.v_free_top.item())
            nstg = v.numel()
            bad = (v.numel() != u) or top < 0 or top > self.NV
            # invariant: assigned staging blocks + free blocks == NV
            if bad or (nstg + top != self.NV):
                print(f"[P2-CHECK] assigned={nstg} unique={u} free_top={top} "
                      f"NV={self.NV} sum={nstg+top} (want {self.NV})", flush=True)

    def _vref_burst_dump(self) -> bool:
        """DEBUG: find the FIRST flush that copies wrong V. Cheap vectorized
        mispair scan every step; when it finds one, dump which block's TRUE V
        each mispaired v_pool[vb] actually holds (host sync). Returns True only
        once it has dumped a BAD burst (keeps scanning until then)."""
        # trigger past prefill; check HOT content vs residency over ALL layers
        if int(self.v_flushed.sum().item()) < 50:
            return False
        per_layer = []
        details = []
        for l in range(self.L):
            s2p = self.slot2page[l]          # (n_kv, S)
            hot = self.hot[l]                # (n_kv, S, page, d)
            vref = self.v_ref[l]             # (NB, page, n_kv, d)
            lbad = 0
            for kv in range(self.n_kv):
                slots = (s2p[kv] >= 0).nonzero(as_tuple=True)[0]
                if slots.numel() == 0:
                    continue
                blks = s2p[kv, slots].long()
                hv = hot[kv, slots]
                rv = vref[blks, :, kv]
                mism = (hv != rv).any(dim=(1, 2))
                lbad += int(mism.sum().item())
                if l < 2 and kv == 0 and mism.any() and len(details) < 12:
                    ref_kv0 = vref[:, :, 0, :].reshape(vref.shape[0], -1)
                    for i in mism.nonzero(as_tuple=True)[0][:4].tolist():
                        slot = int(slots[i]); blk = int(blks[i])
                        d = (ref_kv0 - hot[kv, slot].reshape(-1)).abs().sum(1)
                        owner = int(d.argmin().item()); dmin = float(d.min().item())
                        details.append(f"L{l} slot={slot} s2p={blk} "
                                       f"hot==v_ref[owner={owner}] d={dmin:.3g}")
            per_layer.append(lbad)
        if sum(per_layer) == 0:
            return False
        print(f"[VREF-DUMP] HOT wrong-content per_layer={per_layer}", flush=True)
        for s in details:
            print("  " + s, flush=True)
        return True

    def vref_pin_dump(self, lidx: int) -> None:
        """DEBUG (post-step2, RIGHT snapshot): separate whether the gather SOURCE
        (pinned) is wrong vs the DEST (hot slot via residency). Call from the
        decode forward AFTER tier.step2. Fires once, layer 0 only, past prefill."""
        if self._pin_dumped or lidx != 0:
            return
        if int(self.v_flushed.sum().item()) < 50:
            return
        dev = self.v_ref.device
        vref = self.v_ref[lidx]                     # (NB, page, n_kv, d)
        # (a) pinned SOURCE vs v_ref (valid-gated)
        pv = self.pool_valid[lidx].t() > 0          # (NB, n_kv)
        pinned = self.pool_host[lidx].to(dev)       # (NB, n_kv, page, d)
        vref_kvp = vref.permute(0, 2, 1, 3)         # (NB, n_kv, page, d)
        pin_wrong = ((pinned != vref_kvp).any(dim=(2, 3)) & pv)
        n_pin = int(pin_wrong.sum().item())
        # detailed state of the wrong pinned blocks
        wblk = pin_wrong.any(dim=1).nonzero(as_tuple=True)[0]
        print(f"[PINDUMP] wrong pinned blocks (kv0)={wblk[:20].tolist()}",
              flush=True)
        for blk in wblk[:6].tolist():
            vb = int(self.vbo[blk].item())
            vp = (self.v_pool[lidx, vb, 0, 0, :3].float().tolist()
                  if vb >= 0 else None)
            print(f"   blk={blk} vfl={int(self.v_flushed[blk].item())} "
                  f"vbo={vb} valid_kv={int((self.pool_valid[lidx,:,blk]>0).sum())} "
                  f"pinned={pinned[blk,0,0,:3].float().tolist()} "
                  f"vref={vref[blk,0,0,:3].float().tolist()} vpool={vp}",
                  flush=True)
        # (b) HOT dest vs v_ref via residency (what the decode actually reads)
        s2p = self.slot2page[lidx]                  # (n_kv, S)
        hot = self.hot[lidx]                        # (n_kv, S, page, d)
        n_hot = 0
        hot_ex = []
        for kv in range(self.n_kv):
            slots = (s2p[kv] >= 0).nonzero(as_tuple=True)[0]
            if slots.numel() == 0:
                continue
            blks = s2p[kv, slots].long()
            mism = (hot[kv, slots] != vref[blks, :, kv]).any(dim=(1, 2))
            n_hot += int(mism.sum().item())
            if kv == 0 and mism.any() and not hot_ex:
                ref0 = vref[:, :, 0, :].reshape(vref.shape[0], -1)
                for i in mism.nonzero(as_tuple=True)[0][:8].tolist():
                    slot = int(slots[i]); blk = int(blks[i])
                    d = (ref0 - hot[kv, slot].reshape(-1)).abs().sum(1)
                    owner = int(d.argmin().item()); dmin = float(d.min().item())
                    pinbad = int((pinned[blk, kv] != vref[blk, :, kv]).any().item())
                    hot_ex.append(f"slot={slot} s2p={blk} hot==vref[owner={owner}]"
                                  f" d={dmin:.3g} pinned[blk]_wrong={pinbad}")
        print(f"[PINDUMP L0 post-step2] pinned_wrong(valid)={n_pin} "
              f"HOT_wrong(resident)={n_hot}", flush=True)
        for s in hot_ex:
            print("  " + s, flush=True)
        self._pin_dumped = True

    # ---- prefill helpers --------------------------------------------------- #
    def set_prefill(self, seq_lens_cpu, n_req: int) -> int:
        """Refresh cu_seqlens_k (device) from CPU seq lens; returns total_k."""
        self._cu_pin[0] = 0
        torch.cumsum(seq_lens_cpu[:n_req].to(torch.int32), 0,
                     out=self._cu_pin[1:n_req + 1])
        total_k = int(self._cu_pin[n_req])
        self.cu_k[:n_req + 1].copy_(self._cu_pin[:n_req + 1],
                                    non_blocking=True)
        return total_k

    def ensure_scratch(self, total_k: int) -> None:
        if self.k_scratch is None or self.k_scratch.shape[0] < total_k:
            cap = max(total_k, self.MP * self.page)
            cap = (cap + 8191) // 8192 * 8192
            dev = self.v_pool.device
            self.k_scratch = torch.zeros((cap, self.n_kv, self.d),
                                         dtype=self.v_pool.dtype, device=dev)
            self.v_scratch = torch.zeros((cap, self.n_kv, self.d),
                                         dtype=self.v_pool.dtype, device=dev)

    def prefill_gather(self, lidx: int, kv_cache: torch.Tensor,
                       block_table, seq_lens, n_req: int, max_pages_b: int,
                       total_k: int):
        """Gather K/V of the whole batch into contiguous scratch; returns
        (k, v) views (total_k, n_kv, d)."""
        self.ensure_scratch(total_k)
        K = kv_cache.select(1, 0)
        vp = self.v_pool[lidx]
        ko, vo = self.k_scratch, self.v_scratch
        _p2_prefill_gather_kernel[(n_req * max_pages_b, self.n_kv)](
            K, vp, self.pool, self.vbo, self.pool_valid[lidx],
            block_table, seq_lens, self.cu_k, ko, vo, self.counters,
            lidx, self.NB, max_pages_b,
            K.stride(0), K.stride(1), K.stride(2),
            vp.stride(0), vp.stride(1), vp.stride(2),
            block_table.stride(0),
            ko.stride(0), ko.stride(1), vo.stride(0), vo.stride(1),
            NKV=self.n_kv, PAGE=self.page, D=self.d, num_warps=4)
        return ko[:total_k], vo[:total_k]

    # ---- per decode step, per layer (INSIDE the captured graph) ----------- #
    def step2(self, lidx: int, page_table, page_cnt, block_table, seq_lens,
              n_req: int) -> None:
        n_kv, S, NB, MP = self.n_kv, self.S, self.NB, self.MP
        self.clock += 1
        if _P2_NOHIT:            # diagnostic: force re-gather every step
            self.page2slot[lidx].fill_(-1)
        _vt_miss_diff_kernel[(n_req, n_kv)](
            page_table, page_cnt, block_table, seq_lens,
            self.page2slot[lidx], self.lru_clock[lidx], self.clock,
            self.miss_pages, self.miss_cnt, self.counters,
            NB, S, MP, n_kv, block_table.stride(0), page_table.stride(0),
            page_cnt.stride(0), PAGE=self.page, BLOCK=256, num_warps=4)
        _vt_select_victims_kernel[(n_kv,)](
            self.miss_pages, self.miss_cnt,
            self.page2slot[lidx], self.slot2page[lidx], self.lru_clock[lidx],
            self.clock, self.victim_slots, self.counters, self.overflow,
            n_req, NB, S, MP, self.miss_pages.stride(0),
            self.miss_cnt.stride(0), BLOCK_S=1024, num_warps=4)
        vp = self.v_pool[lidx]
        vr = self.v_ref if _P2_VREF else self.v_pool
        _p2_gather_kernel[(n_req * MP, n_kv)](
            self.pool, self.hot_i16[lidx], vp, self.vbo,
            self.pool_valid[lidx],
            self.miss_pages, self.miss_cnt, self.victim_slots, self.counters,
            vr,
            lidx, NB, S, MP, n_kv, self.miss_pages.stride(0),
            self.miss_cnt.stride(0),
            vp.stride(0), vp.stride(1), vp.stride(2),
            vr.stride(0), vr.stride(1), vr.stride(2), vr.stride(3),
            PAGE=self.page, D=self.d, VREF=_P2_VREF, num_warps=4)

    # ---- telemetry --------------------------------------------------------- #
    def read_counters(self) -> dict:
        c = super().read_counters()
        ext = [int(x) for x in self.counters[8:20].cpu()]
        c.update(verr=ext[0], valloc_fail=ext[1], flush_pages=ext[2],
                 flush_skip=ext[3],
                 gt_hot=ext[4], gt_stg=ext[5], gt_pin=ext[6],
                 g_pin_bad=ext[7], g_stg_bad=ext[8], g_flush_bad=ext[9],
                 valloc_iters=ext[10], valloc_alloc=ext[11],
                 gt_layer=self.gt_layer.cpu().tolist(),
                 v_staged=self.NV - int(self.v_free_top.cpu()))
        return c


def sparse_paged_decode_batched_dram2(q, kv_cache, block_table, seq_lens,
                                      st, n_req: int, scale: float,
                                      out, tier: DramValuesTierP2,
                                      lidx: int) -> None:
    """Batched Stage B over the K-only engine cache; V from the tier's
    hot buffer / staging pool / pinned host pool. Drop-in for
    sparse_paged_decode_batched_dram (same launch contract: 2 fixed-shape
    launches, graph-safe). Must run after tier.step2(lidx, ...)."""
    try:
        from .sparse_decode import _merge_splits_kernel_b, _pps_min
        from .select_pages import _kv_views
    except ImportError:                            # flat-module import
        from sparse_decode import _merge_splits_kernel_b, _pps_min
        from select_pages import _kv_views
    K, _ = _kv_views(kv_cache)
    _, page, n_kv, d = K.shape
    G = st.G
    split = st.split
    vp = tier.v_pool[lidx]

    vr = tier.v_ref if _P2_VREF else tier.v_pool
    _p2_sparse_decode_split_kernel[(n_req, n_kv, split)](
        q, K, block_table, st.page_table, st.page_cnt, seq_lens,
        st.m_part, st.l_part, st.acc_part,
        tier.hot[lidx], tier.page2slot[lidx],
        vp, tier.vbo, tier.pool,
        tier.counters, vr, tier.gt_layer,
        scale, lidx, tier.NB, tier.S,
        q.stride(0), q.stride(1),
        K.stride(0), K.stride(1), K.stride(2),
        vp.stride(0), vp.stride(1), vp.stride(2),
        vr.stride(1), vr.stride(2), vr.stride(3),
        block_table.stride(0), st.page_table.stride(0),
        st.page_table.stride(1), st.page_cnt.stride(0), st.m_part.stride(0),
        NKV=n_kv, G=G, G_PAD=max(16, triton.next_power_of_2(G)), PAGE=page,
        D=d, SPLIT=split, PPS_MIN=_pps_min(n_req), VREF=_P2_VREF,
        VFROMREF=_P2_VFROMREF, VFR_SRC=_P2_VFROMREF_SRC, num_warps=4)

    _merge_splits_kernel_b[(n_req, n_kv * G)](
        st.m_part, st.l_part, st.acc_part, st.page_cnt, out,
        out.stride(0), out.stride(1), st.m_part.stride(0),
        st.page_cnt.stride(0),
        G=G, D=d, SPLIT=split, SPLIT_PAD=triton.next_power_of_2(split),
        PPS_MIN=_pps_min(n_req))
