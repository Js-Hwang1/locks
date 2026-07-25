"""GO/NO-GO microbench for the DRAM tier P0 prototype (vllm/DRAM_TIER.md).

Phases:
  mech  which pinned-memory mechanism is kernel-readable (the load-bearing
        finding): torch pin_memory tensor via cudaHostGetDevicePointer +
        duck-typed wrapper, direct CPU-tensor launch, ctypes cudaHostAlloc.
  bw    sustained zero-copy gather bandwidth (random page gathers) at host
        working sets 64MB/512MB/4GB x gather sizes 2/8/32MB, vs batched
        cudaMemcpyAsync (per-page copy_ loop AND index_select->pinned staging
        ->one copy_), vs same-size gathers from HBM (ceiling).
  e2e   simulated decode step: miss_diff + select_victims + gather for miss
        streams of ~5/10/20 MB/step; per-step latency + kernel breakdown +
        content verification against the host source.
  corr  1000 random steps checked against an exact host-side LRU mirror
        (residency maps, hit/miss lists, victim choice), bitwise slot-content
        checks, same-step-hit eviction protection, overflow guard, CUDA-graph
        capturability of the step.

Run (container):
  scripts/container_exec.sh bash -lc '... python vllm/kernels/bench_dram.py'
Results -> results/qwen3-4B-vllm/bench/dram_p0.json
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time

import numpy as np
import torch
import triton
import triton.language as tl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dram_tier import (INT32_MAX, DevPtrTensor, DramTier, MappedHostPool,
                       bw_gather, host_device_pointer, _cudart)

ROOT = os.environ.get(
    "KVCOMP_ROOT",
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RESULT_PATH = os.path.join(ROOT, "results", "qwen3-4B-vllm", "bench",
                           "dram_p0.json")

# ---- geometry (matches vLLM 0.24 run config) ------------------------------ #
N_KV, PAGE, D = 8, 32, 128
DTYPE = torch.bfloat16
SEG = PAGE * D                                   # 4096 elems = one K or V half
SEG_BYTES = SEG * 2                              # 8 KB
SEGS_PER_PAGE = N_KV * 2                         # 16 -> 128 KB per page
PAGE_BYTES = SEGS_PER_PAGE * SEG_BYTES
PAGE_ELEMS = SEGS_PER_PAGE * SEG
MB = 1 << 20
GB = 1 << 30


# --------------------------------------------------------------------------- #
# helpers                                                                      #
# --------------------------------------------------------------------------- #
@triton.jit
def _probe_read_kernel(src, dst, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    tl.store(dst + offs, tl.load(src + offs, mask=mask, other=0), mask=mask)


def _event_time_ms(fn, iters: int, warmup: int = 3) -> float:
    """GPU time per call (ms) via CUDA events around a launch loop."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0, t1 = torch.cuda.Event(True), torch.cuda.Event(True)
    t0.record()
    for _ in range(iters):
        fn()
    t1.record()
    torch.cuda.synchronize()
    return t0.elapsed_time(t1) / iters


def _fill_random_bits(host: torch.Tensor, chunk_elems: int = 1 << 26) -> None:
    """Fill a pinned host tensor with random bits via GPU RNG + D2H copies."""
    flat = host.view(torch.int16).view(-1)
    g = torch.Generator(device="cuda").manual_seed(0)
    for a in range(0, flat.numel(), chunk_elems):
        b = min(a + chunk_elems, flat.numel())
        r = torch.randint(-32768, 32768, (b - a,), dtype=torch.int16,
                          device="cuda", generator=g)
        flat[a:b].copy_(r)
    torch.cuda.synchronize()


def _rand_pages(ws_pages: int, n: int, iters: int, seed: int) -> torch.Tensor:
    """(iters, n) unique-per-iter random page ids, on device."""
    rng = np.random.default_rng(seed)
    out = np.empty((iters, n), dtype=np.int32)
    for i in range(iters):
        out[i] = rng.choice(ws_pages, size=n, replace=False)
    return torch.from_numpy(out).cuda()


def _fmt(v, w=9):
    return f"{v:{w}.2f}" if isinstance(v, float) else f"{v!s:>{w}}"


# --------------------------------------------------------------------------- #
# phase 0: mechanism                                                           #
# --------------------------------------------------------------------------- #
def phase_mechanism() -> dict:
    print("\n=== phase 0: kernel-readable pinned memory mechanism ===")
    res = {}
    lib = _cudart()
    attr = ctypes.c_int(0)
    lib.cudaDeviceGetAttribute(ctypes.byref(attr), 41, 0)  # unifiedAddressing
    res["unified_addressing"] = bool(attr.value)
    lib.cudaDeviceGetAttribute(ctypes.byref(attr), 19, 0)  # canMapHostMemory
    res["can_map_host_memory"] = bool(attr.value)

    n = 1 << 20
    host = torch.arange(n, dtype=torch.int32, pin_memory=True)
    dst = torch.zeros(n, dtype=torch.int32, device="cuda")

    # (1) torch pinned tensor -> cudaHostGetDevicePointer -> wrapper launch
    try:
        dptr = host_device_pointer(host)
        res["torch_pinned_devptr_rc0"] = True
        res["devptr_equals_hostptr"] = (dptr == host.data_ptr())
        src = DevPtrTensor(dptr, torch.int32, dst.device)
        _probe_read_kernel[(triton.cdiv(n, 1024),)](src, dst, n, BLOCK=1024)
        torch.cuda.synchronize()
        ok = torch.equal(dst.cpu(), host)
        host += 3  # mutate host; re-read must see it (proves zero-copy)
        _probe_read_kernel[(triton.cdiv(n, 1024),)](src, dst, n, BLOCK=1024)
        torch.cuda.synchronize()
        live = torch.equal(dst.cpu(), host)
        res["torch_pinned_wrapper_read_ok"] = bool(ok)
        res["torch_pinned_zero_copy_live"] = bool(live)
    except Exception as exc:  # pragma: no cover
        res["torch_pinned_wrapper_read_ok"] = False
        res["torch_pinned_error"] = repr(exc)

    # (2) passing the pinned CPU tensor straight to the Triton launcher
    try:
        dst.zero_()
        _probe_read_kernel[(triton.cdiv(n, 1024),)](host, dst, n, BLOCK=1024)
        torch.cuda.synchronize()
        res["cpu_tensor_direct_launch_ok"] = bool(torch.equal(dst.cpu(), host))
    except Exception as exc:
        res["cpu_tensor_direct_launch_ok"] = False
        res["cpu_tensor_direct_launch_error"] = repr(exc)[:200]

    # (3) explicit ctypes cudaHostAlloc(cudaHostAllocMapped) fallback
    try:
        lib.cudaHostAlloc.restype = ctypes.c_int
        lib.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p),
                                      ctypes.c_size_t, ctypes.c_uint]
        hptr = ctypes.c_void_p(0)
        assert lib.cudaHostAlloc(ctypes.byref(hptr), n * 4, 2) == 0
        buf = (ctypes.c_byte * (n * 4)).from_address(hptr.value)
        hview = torch.frombuffer(buf, dtype=torch.int32)
        hview.copy_(torch.randint(0, 1 << 30, (n,), dtype=torch.int32))
        dptr2 = ctypes.c_void_p(0)
        lib.cudaHostGetDevicePointer(ctypes.byref(dptr2), hptr, 0)
        src2 = DevPtrTensor(dptr2.value, torch.int32, dst.device)
        dst.zero_()
        _probe_read_kernel[(triton.cdiv(n, 1024),)](src2, dst, n, BLOCK=1024)
        torch.cuda.synchronize()
        res["cudahostalloc_mapped_read_ok"] = bool(torch.equal(dst.cpu(), hview))
        lib.cudaFreeHost(hptr)
    except Exception as exc:
        res["cudahostalloc_mapped_read_ok"] = False
        res["cudahostalloc_error"] = repr(exc)[:200]

    for k, v in res.items():
        print(f"  {k}: {v}")
    return res


# --------------------------------------------------------------------------- #
# phase 1: bandwidth                                                           #
# --------------------------------------------------------------------------- #
def phase_bandwidth(pool: MappedHostPool, dev_clone_i16: torch.Tensor,
                    ws_list_mb, gs_list_mb, quick: bool) -> list:
    print("\n=== phase 1: gather bandwidth (GB/s, read bytes) ===")
    rows = []
    dev = torch.device("cuda")
    max_pages = max(gs * MB // PAGE_BYTES for gs in gs_list_mb)
    dst = torch.empty(max_pages * PAGE_ELEMS, dtype=torch.int16, device=dev)
    staging = torch.empty((max_pages, PAGE_ELEMS), dtype=DTYPE,
                          pin_memory=True)
    host_flat = pool.host.view(pool.num_pages, PAGE_ELEMS)
    clone_flat = dev_clone_i16.view(pool.num_pages, PAGE_ELEMS)
    dst_bf = torch.empty((max_pages, PAGE_ELEMS), dtype=DTYPE, device=dev)

    hdr = (f"  {'ws_MB':>6} {'gat_MB':>7} | {'zerocopy':>9} {'hbm_ref':>9} "
           f"{'mc_page_w':>10} {'dma_peak':>9} {'mc_staged':>10}")
    print(hdr + "\n  " + "-" * (len(hdr) - 2))
    for ws_mb in ws_list_mb:
        ws_pages = ws_mb * MB // PAGE_BYTES
        if ws_pages > pool.num_pages:
            continue
        for gs_mb in gs_list_mb:
            n_pages = gs_mb * MB // PAGE_BYTES
            if n_pages > ws_pages:
                continue
            bytes_per = n_pages * PAGE_BYTES
            iters = max(20, min(400, (256 if quick else 768) * MB // bytes_per))
            idx = _rand_pages(ws_pages, n_pages, iters, seed=ws_mb + gs_mb)
            it = [0]

            def zc():
                bw_gather(pool.dev_view, dst, idx[it[0] % iters], SEGS_PER_PAGE, SEG)
                it[0] += 1
            ms_zc = _event_time_ms(zc, iters)

            def hbm():
                bw_gather(clone_flat, dst, idx[it[0] % iters], SEGS_PER_PAGE, SEG)
                it[0] += 1
            ms_hbm = _event_time_ms(hbm, iters)

            # (c1) batched cudaMemcpyAsync: one copy_ per page, non_blocking
            mc_iters = max(4, min(50, 128 * MB // bytes_per))
            idx_cpu = [r.tolist() for r in idx[:mc_iters].cpu()]
            for pg in idx_cpu[0][:4]:  # warmup
                dst_bf[0].copy_(host_flat[pg], non_blocking=True)
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            t0 = time.perf_counter()
            e0.record()
            for i in range(mc_iters):
                for j, pg in enumerate(idx_cpu[i]):
                    dst_bf[j].copy_(host_flat[pg], non_blocking=True)
            e1.record()
            torch.cuda.synchronize()
            wall_ms = (time.perf_counter() - t0) * 1e3 / mc_iters
            ev_ms = e0.elapsed_time(e1) / mc_iters

            # (c2) CPU index_select into pinned staging + ONE memcpyAsync,
            # components timed separately (the CPU gather dominates and is
            # erratic on this cluster; the DMA half is the PCIe reference)
            idx64 = idx[:mc_iters].cpu().to(torch.int64)
            torch.index_select(host_flat, 0, idx64[0], out=staging[:n_pages])
            dst_bf[:n_pages].copy_(staging[:n_pages], non_blocking=True)
            torch.cuda.synchronize()
            t_cpu = t_dma = 0.0
            for i in range(mc_iters):
                t0 = time.perf_counter()
                torch.index_select(host_flat, 0, idx64[i],
                                   out=staging[:n_pages])
                t1 = time.perf_counter()
                dst_bf[:n_pages].copy_(staging[:n_pages], non_blocking=True)
                torch.cuda.synchronize()  # also fences staging reuse
                t_cpu += t1 - t0
                t_dma += time.perf_counter() - t1
            staged_ms = (t_cpu + t_dma) * 1e3 / mc_iters

            # pure contiguous pinned->device memcpyAsync (copy-engine peak)
            def dma():
                dst_bf[:n_pages].copy_(staging[:n_pages], non_blocking=True)
            ms_dma = _event_time_ms(dma, max(20, mc_iters))

            gbps = lambda ms: bytes_per / (ms * 1e-3) / GB
            row = {"ws_mb": ws_mb, "gather_mb": gs_mb, "pages": n_pages,
                   "zero_copy_gbps": gbps(ms_zc),
                   "hbm_ref_gbps": gbps(ms_hbm),
                   "memcpy_per_page_wall_gbps": gbps(wall_ms),
                   "memcpy_per_page_event_gbps": gbps(ev_ms),
                   "pinned_dma_peak_gbps": gbps(ms_dma),
                   "memcpy_staged_wall_gbps": gbps(staged_ms),
                   "staged_cpu_gather_gbps": gbps(t_cpu * 1e3 / mc_iters),
                   "staged_dma_gbps": gbps(t_dma * 1e3 / mc_iters),
                   "zero_copy_ms": ms_zc, "iters": iters}
            rows.append(row)
            print(f"  {ws_mb:>6} {gs_mb:>7} | {_fmt(row['zero_copy_gbps'])} "
                  f"{_fmt(row['hbm_ref_gbps'])} "
                  f"{_fmt(row['memcpy_per_page_wall_gbps'], 10)} "
                  f"{_fmt(row['pinned_dma_peak_gbps'], 9)} "
                  f"{_fmt(row['memcpy_staged_wall_gbps'], 10)}")
    # correctness of the bw kernel itself (bitwise, one gather)
    n_pages = gs_list_mb[0] * MB // PAGE_BYTES
    idx1 = _rand_pages(min(512, pool.num_pages), n_pages, 1, seed=7)[0]
    bw_gather(pool.dev_view, dst, idx1, SEGS_PER_PAGE, SEG)
    torch.cuda.synchronize()
    ref = clone_flat[idx1.long()].reshape(-1)
    assert torch.equal(dst[:ref.numel()], ref), "bw gather content mismatch"
    print("  bw-gather content check: bitwise OK")
    return rows


# --------------------------------------------------------------------------- #
# phase 2: end-to-end simulated decode steps                                   #
# --------------------------------------------------------------------------- #
def _build_stream_tables(tier: DramTier, miss_per_head: int, steps: int):
    """Page tables with ~exact miss volume: fresh pages drawn from a cyclic
    cursor (reuse distance num_pages >> S so they are guaranteed cold), plus
    the previous two steps' fresh pages re-selected (guaranteed hits)."""
    NP, cap, n_kv = tier.num_pages, tier.cap, tier.n_kv
    M = miss_per_head
    pt = torch.zeros((steps, n_kv, cap), dtype=torch.int32)
    cnt = torch.zeros((steps, n_kv), dtype=torch.int32)
    fresh_prev, fresh_prev2 = None, None
    cursor = 0
    for k in range(steps):
        fresh = torch.arange(cursor, cursor + M, dtype=torch.int32) % NP
        cursor += M
        parts = [fresh]
        if fresh_prev is not None:
            parts.append(fresh_prev)
        if fresh_prev2 is not None:
            parts.append(fresh_prev2)
        sel = torch.cat(parts)
        assert sel.numel() <= cap
        pt[k, :, :sel.numel()] = sel.unsqueeze(0)
        cnt[k, :] = sel.numel()
        fresh_prev2, fresh_prev = fresh_prev, fresh
    return pt.cuda(), cnt.cuda()


def _verify_tier_contents(tier: DramTier, clone_i16: torch.Tensor) -> bool:
    """Every resident (kv, slot): hot buffer bitwise == host pool source."""
    hot = tier.hot_i16.view(tier.n_kv, tier.S, -1)
    clone = clone_i16.view(clone_i16.shape[0], tier.n_kv, -1)
    s2p = tier.slot2page.cpu()
    for kv in range(tier.n_kv):
        res = (s2p[kv] >= 0).nonzero().squeeze(1)
        if res.numel() == 0:
            continue
        pages = s2p[kv][res].long().cuda()
        if not torch.equal(hot[kv, res.cuda()], clone[pages, kv]):
            return False
    return True


def phase_e2e(pool: MappedHostPool, dev_clone_i16: torch.Tensor,
              miss_mb_list, quick: bool) -> list:
    print("\n=== phase 2: end-to-end simulated step (miss_diff + LRU select "
          "+ zero-copy gather) ===")
    rows = []
    S, cap = 1024, 512
    warm, timed = (5, 50) if quick else (20, 200)
    hdr = (f"  {'target':>7} {'meas_MB':>8} {'hit%':>6} | {'mean_ms':>8} "
           f"{'p50_ms':>7} {'p95_ms':>7} | {'md_us':>6} {'sel_us':>7} "
           f"{'gat_ms':>7} | {'GB/s':>6}")
    print(hdr + "\n  " + "-" * (len(hdr) - 2))
    for miss_mb in miss_mb_list:
        M = round(miss_mb * MB / (N_KV * 2 * SEG_BYTES))   # miss pages/head
        tier = DramTier(pool, num_slots=S, cap=cap)
        pt, cnt = _build_stream_tables(tier, M, warm + timed)
        for k in range(warm):
            tier.step(pt[k], cnt[k])
        torch.cuda.synchronize()
        tier.counters.zero_()

        evs = [torch.cuda.Event(True) for _ in range(timed + 1)]
        evs[0].record()
        for k in range(timed):
            tier.step(pt[warm + k], cnt[warm + k])
            evs[k + 1].record()
        torch.cuda.synchronize()
        lat = np.array([evs[k].elapsed_time(evs[k + 1]) for k in range(timed)])
        ctr = tier.read_counters()
        assert ctr["overflow"] == 0, "hot buffer overflowed (S too small)"
        miss_bytes_step = ctr["bytes_copied"] / timed
        hit_rate = ctr["hits"] / max(1, ctr["hits"] + ctr["misses"])

        # per-kernel breakdown (separate pass; events between launches)
        nb = 20 if quick else 50
        bd = np.zeros(3)
        e = [torch.cuda.Event(True) for _ in range(4)]
        for k in range(nb):
            i = warm + (k % timed)
            tier.clock += 1
            e[0].record()
            from dram_tier import (_gather_kernel, _miss_diff_kernel,
                                   _select_victims_kernel)
            _miss_diff_kernel[(tier.n_kv,)](
                pt[i], cnt[i], tier.page2slot, tier.lru_clock, tier.clock,
                tier.hit_slots, tier.hit_cnt, tier.miss_pages, tier.miss_cnt,
                tier.counters, tier.num_pages, S, cap, BLOCK=256, num_warps=4)
            e[1].record()
            _select_victims_kernel[(tier.n_kv,)](
                tier.miss_pages, tier.miss_cnt, tier.page2slot,
                tier.slot2page, tier.lru_clock, tier.clock,
                tier.victim_slots, tier.counters, tier.overflow,
                tier.num_pages, S, cap, BLOCK_S=1024, num_warps=4)
            e[2].record()
            _gather_kernel[(tier.n_kv, cap, 2)](
                tier.pool.dev_view, tier.hot_i16, tier.miss_pages,
                tier.miss_cnt, tier.victim_slots, tier.n_kv, S, cap,
                SEG=SEG, num_warps=4)
            e[3].record()
            torch.cuda.synchronize()
            bd += [e[0].elapsed_time(e[1]), e[1].elapsed_time(e[2]),
                   e[2].elapsed_time(e[3])]
        bd /= nb

        ok = _verify_tier_contents(tier, dev_clone_i16)
        assert ok, "e2e: resident slot contents diverged from host source"
        gbps = miss_bytes_step / (lat.mean() * 1e-3) / GB
        row = {"target_miss_mb": miss_mb,
               "measured_miss_mb_per_step": miss_bytes_step / MB,
               "hit_rate": hit_rate,
               "step_ms_mean": float(lat.mean()),
               "step_ms_p50": float(np.percentile(lat, 50)),
               "step_ms_p95": float(np.percentile(lat, 95)),
               "breakdown_ms": {"miss_diff": bd[0], "select_victims": bd[1],
                                "gather": bd[2]},
               "effective_gbps": gbps, "contents_bitwise_ok": ok,
               "steps": timed}
        rows.append(row)
        print(f"  {miss_mb:>6}M {row['measured_miss_mb_per_step']:>8.2f} "
              f"{100 * hit_rate:>5.1f}% | {row['step_ms_mean']:>8.3f} "
              f"{row['step_ms_p50']:>7.3f} {row['step_ms_p95']:>7.3f} | "
              f"{1e3 * bd[0]:>6.1f} {1e3 * bd[1]:>7.1f} {bd[2]:>7.3f} | "
              f"{gbps:>6.2f}")
    print("  content verification vs host source: bitwise OK (all streams)")
    return rows


# --------------------------------------------------------------------------- #
# phase 3: correctness — exact LRU mirror over random steps                    #
# --------------------------------------------------------------------------- #
class _LruMirror:
    """Host-side reference for the device residency/LRU machinery."""

    def __init__(self, n_kv, np_, s):
        self.NP, self.S, self.n_kv = np_, s, n_kv
        self.p2s = np.full((n_kv, np_), -1, np.int32)
        self.s2p = np.full((n_kv, s), -1, np.int32)
        self.clk = np.zeros((n_kv, s), np.int32)
        self.C = 1
        self.overflow = 0

    def step(self, pages_per_head):
        self.C += 1
        out = []
        for kv, pages in enumerate(pages_per_head):
            slot_pre = self.p2s[kv][pages]
            hits = slot_pre[slot_pre >= 0]
            misses = pages[slot_pre < 0]
            self.clk[kv][hits] = self.C                     # touch
            victims = np.empty(len(misses), np.int32)
            for i, pg in enumerate(misses):
                if self.p2s[kv][pg] >= 0:                   # same-step dup
                    victims[i] = -1
                    continue
                ck = np.where(self.clk[kv] >= self.C, INT32_MAX, self.clk[kv])
                best = int(ck.argmin())                     # first-min index
                if ck[best] == INT32_MAX:
                    self.overflow = 1
                    victims[i] = -1
                    continue
                old = self.s2p[kv][best]
                if old >= 0:
                    self.p2s[kv][old] = -1
                self.p2s[kv][pg] = best
                self.s2p[kv][best] = pg
                self.clk[kv][best] = self.C
                victims[i] = best
            out.append((hits, misses, victims))
        return out


def phase_correctness(pool_full: MappedHostPool,
                      dev_clone_i16_full: torch.Tensor, steps: int) -> dict:
    print(f"\n=== phase 3: correctness — {steps} random steps vs exact LRU "
          "mirror ===")
    NP_C, S, cap = 4096, 512, 64
    sub = MappedHostPool(pool_full.host[:NP_C])
    clone_i16 = dev_clone_i16_full.view(pool_full.num_pages, N_KV, 2, PAGE, D)[:NP_C]
    tier = DramTier(sub, num_slots=S, cap=cap)
    mirror = _LruMirror(N_KV, NP_C, S)
    rng = np.random.default_rng(1234)

    pt_host = torch.zeros((N_KV, cap), dtype=torch.int32)
    cnt_host = torch.zeros((N_KV,), dtype=torch.int32)
    pt_dev = pt_host.cuda()
    cnt_dev = cnt_host.cuda()
    protect_ok = maps_ok = lists_ok = True
    content_checks = 0

    for k in range(steps):
        pages_per_head = []
        pt_host.zero_()
        for kv in range(N_KV):
            n = int(rng.integers(1, cap + 1))
            pages = rng.choice(NP_C, size=n, replace=False).astype(np.int32)
            if n >= 4 and rng.random() < 0.15:
                pages[n - 1] = pages[0]                 # inject same-step dup
            pages_per_head.append(pages)
            pt_host[kv, :n] = torch.from_numpy(pages)
            cnt_host[kv] = n
        pt_dev.copy_(pt_host)
        cnt_dev.copy_(cnt_host)
        tier.step(pt_dev, cnt_dev)
        ref = mirror.step(pages_per_head)

        hs, hc = tier.hit_slots.cpu().numpy(), tier.hit_cnt.cpu().numpy()
        mp, mc = tier.miss_pages.cpu().numpy(), tier.miss_cnt.cpu().numpy()
        vs = tier.victim_slots.cpu().numpy()
        for kv, (r_hits, r_misses, r_victims) in enumerate(ref):
            if not (hc[kv] == len(r_hits) and mc[kv] == len(r_misses)
                    and np.array_equal(hs[kv][:hc[kv]], r_hits)
                    and np.array_equal(mp[kv][:mc[kv]], r_misses)
                    and np.array_equal(vs[kv][:mc[kv]], r_victims)):
                lists_ok = False
            # LRU protection: no victim may be a slot hit in the same step
            if np.intersect1d(vs[kv][:mc[kv]], r_hits).size > 0 or \
               np.intersect1d(vs[kv][:mc[kv]], hs[kv][:hc[kv]]).size > 0:
                protect_ok = False
        if not np.array_equal(tier.page2slot.cpu().numpy(), mirror.p2s) or \
           not np.array_equal(tier.slot2page.cpu().numpy(), mirror.s2p) or \
           not np.array_equal(tier.lru_clock.cpu().numpy(), mirror.clk):
            maps_ok = False
        if (k + 1) % 100 == 0 or k == steps - 1:
            assert _verify_tier_contents(tier, clone_i16), \
                f"bitwise content mismatch at step {k}"
            content_checks += 1
        if not (lists_ok and maps_ok and protect_ok):
            raise AssertionError(f"mirror divergence at step {k}: "
                                 f"lists={lists_ok} maps={maps_ok} "
                                 f"protect={protect_ok}")
    ctr = tier.read_counters()
    assert ctr["overflow"] == mirror.overflow == 0

    # overflow guard: a step selecting more cold pages than S must flag,
    # not corrupt (tiny separate tier)
    tier2 = DramTier(MappedHostPool(pool_full.host[:64]), num_slots=8, cap=32)
    p = torch.arange(16, dtype=torch.int32).repeat(N_KV, 1)
    p2 = torch.zeros((N_KV, 32), dtype=torch.int32)
    p2[:, :16] = p
    c2 = torch.full((N_KV,), 16, dtype=torch.int32)
    tier2.step(p2.cuda(), c2.cuda())
    torch.cuda.synchronize()
    overflow_guard_ok = (int(tier2.overflow.cpu()) == 1
                         and int((tier2.victim_slots < 0).sum()) > 0
                         and _verify_tier_contents(
                             tier2, clone_i16[:64].contiguous()))

    # CUDA-graph capturability of the whole step
    graph_ok, graph_err = False, None
    try:
        gtier = DramTier(sub, num_slots=S, cap=cap)
        static_pt = pt_dev.clone()
        static_cnt = cnt_dev.clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                gtier.step(static_pt, static_cnt)
        torch.cuda.current_stream().wait_stream(s)
        gtier.reset()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gtier.step(static_pt, static_cnt)
        before = int(gtier.counters.sum().cpu())
        for _ in range(10):
            g.replay()
        torch.cuda.synchronize()
        graph_ok = (int(gtier.counters.sum().cpu()) > before
                    and _verify_tier_contents(gtier, clone_i16))
    except Exception as exc:  # pragma: no cover
        graph_err = repr(exc)[:300]

    out = {"steps": steps, "mirror_lists_ok": lists_ok,
           "mirror_maps_ok": maps_ok,
           "same_step_hit_never_evicted": protect_ok,
           "residency_bitwise_ok": True, "content_checks": content_checks,
           "overflow_guard_ok": bool(overflow_guard_ok),
           "cuda_graph_capture_ok": bool(graph_ok),
           "cuda_graph_error": graph_err,
           "final_counters": ctr}
    for k, v in out.items():
        print(f"  {k}: {v}")
    return out


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="small pool / few iters (smoke)")
    ap.add_argument("--phases", default="mech,bw,e2e,corr")
    ap.add_argument("--steps", type=int, default=1000)
    args = ap.parse_args()
    phases = set(args.phases.split(","))

    torch.cuda.init()
    dev_name = torch.cuda.get_device_name(0)
    print(f"gpu={dev_name} torch={torch.__version__} triton={triton.__version__}")
    results = {"meta": {
        "gpu": dev_name, "torch": torch.__version__,
        "triton": triton.__version__,
        "geometry": {"n_kv": N_KV, "page": PAGE, "d": D, "dtype": "bfloat16",
                     "seg_bytes": SEG_BYTES, "page_bytes": PAGE_BYTES},
        "date": time.strftime("%Y-%m-%d %H:%M:%S"), "quick": args.quick}}

    if "mech" in phases:
        results["mechanism"] = phase_mechanism()

    pool_gb = 1 if args.quick else 4
    num_pages = pool_gb * GB // PAGE_BYTES
    print(f"\nallocating pinned host pool: {pool_gb} GB ({num_pages} pages) "
          "+ HBM clone ...")
    host = torch.empty((num_pages, N_KV, 2, PAGE, D), dtype=DTYPE,
                       pin_memory=True)
    _fill_random_bits(host)
    pool = MappedHostPool(host)
    dev_clone_i16 = host.view(torch.int16).cuda()

    ws_list = [64, 512] if args.quick else [64, 512, 4096]
    gs_list = [2, 8] if args.quick else [2, 8, 32]
    if "bw" in phases:
        results["bandwidth"] = phase_bandwidth(pool, dev_clone_i16, ws_list,
                                               gs_list, args.quick)
    if "e2e" in phases:
        results["e2e"] = phase_e2e(pool, dev_clone_i16,
                                   [5] if args.quick else [5, 10, 20],
                                   args.quick)
    if "corr" in phases:
        results["correctness"] = phase_correctness(
            pool, dev_clone_i16, 200 if args.quick else args.steps)

    if "bandwidth" in results:
        sus = [r["zero_copy_gbps"] for r in results["bandwidth"]
               if r["ws_mb"] >= 512 and r["gather_mb"] >= 8]
        floor = min(sus) if sus else None
        results["go_no_go"] = {
            "threshold_gbps": 20.0,
            "sustained_zero_copy_floor_gbps": floor,
            "go": bool(floor and floor >= 20.0)}
        print(f"\nGO/NO-GO: sustained zero-copy floor = "
              f"{floor:.2f} GB/s (threshold 20) -> "
              f"{'GO' if results['go_no_go']['go'] else 'NO-GO'}")

    os.makedirs(os.path.dirname(RESULT_PATH), exist_ok=True)
    with open(RESULT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"results -> {RESULT_PATH}")


if __name__ == "__main__":
    main()
