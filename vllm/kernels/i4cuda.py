"""Hand-CUDA int4 fused-dequant page rescore — MEASURED NEGATIVE RESULT.

Attempted replacement for the Triton `_rescore_int4_kernel_b` (53us at
bs4/32K/mult8, ~2.4x off the 22us byte roofline). Two CUDA designs were
built and measured on H200 (2026-07-03):
  v1 one-warp-per-page (lane = token): 155us — LSU-bound on scalar
     shared-memory broadcasts (12 smem reads/byte = 768 warp-LSU ops/page).
  v2 one-BLOCK-per-page, thread = (token, channel-quarter), float4 smem,
     coalesced uint4 nibble loads (this file): 235us with 38 regs / zero
     spills / full occupancy — INSTRUCTION-PIPE-bound: per byte the fused
     dequant needs ~6 INT-pipe ops (nibble extraction) + 2 int->float
     conversions + 10 FMA; at 4.2M threads the INT + conversion pipes cost
     ~95us alone. The Triton kernel avoids exactly these costs (mantissa-OR
     bitcast dequant = no conversions; tl.dot on tensor cores = no
     CUDA-core FMA), which is WHY its 53us stands. A half2/byte-perm CUDA
     variant pencils to ~40-50us (marginal, with fp16-accumulation
     precision risk); genuinely beating Triton needs mma.sync with
     smem-staged fragments — the KERNEL_SPEC option-E (FA-fork-class,
     weeks) effort. Verdict: Triton stays the default int4 path; this
     kernel is kept for reference behind KVCOMP_DYN_I4CUDA=1 (default OFF).
     Correctness IS validated: identical selection sets (32/32 vs Triton),
     masses within 2.1e-3 (fp32 dequant grid vs Triton fp16), CUDA-graph
     capture/replay safe.

Self-contained via torch cpp_extension load_inline (no .cu file — the
plugin copy step only ships *.py). Build lands in TORCH_EXTENSIONS_DIR /
$HOME/.cache/torch_extensions (node-local /tmp under the canonical env),
one-time ~40s, hash-cached after. Launches are sync-free and
allocation-free -> safe inside FULL CUDA graph capture.
"""
from __future__ import annotations

import os

import torch

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>

#define PAGE 32
#define DMAX 128
#define GMAX 8

// ONE BLOCK PER PAGE, 128 threads: thread = (token, channel-quarter).
// Thread (t, qtr) owns bytes [16*qtr, 16*qtr+16) of token t's 64B nibble
// row = channels [16*qtr, +16) (low nibbles) and [64+16*qtr, +16) (high).
// The page's 2KB nibble tile is read as 128 coalesced uint4 loads; scale/
// zero-point and q live in shared memory read via float4 (the v1 kernel
// used scalar smem broadcasts and was LSU-bound at 3x Triton). fp32 dot
// (CUDA-core FMA floor ~18us for the m8/bs4/32K workload), token dot
// reduced over the 4 quarter-threads by shuffle, LSE over tokens via
// per-warp shuffles + a tiny smem combine.
__global__ void i4_rescore_kernel(
    const __nv_bfloat16* __restrict__ q,      // (T, H, d) row-major
    const __nv_bfloat16* __restrict__ env,    // (nb, n_kv, 2*d)
    const uint8_t* __restrict__ kq,           // (nb, n_kv, PAGE, d/2)
    const int* __restrict__ bt,               // (n_req, bt_stride)
    const int* __restrict__ sidx,             // (R, n_kv, mp)
    const int* __restrict__ acnt,             // (R, n_kv)
    const int* __restrict__ scnt,             // (R, n_kv)
    float* __restrict__ masses,               // (R, n_kv, G, mp)
    const float sm_scale,
    const int n_kv, const int G, const int d,
    const long q_st, const int bt_stride, const int mp,
    const long m_sr, const long m_sh, const long m_sg)
{
    const int r  = blockIdx.z;
    const int kh = blockIdx.y;
    const int j  = blockIdx.x;               // shortlist slot = page
    const int ns = scnt[r * n_kv + kh];
    if (j >= ns) return;

    const int tid  = threadIdx.x;            // 0..127
    const int t    = tid >> 2;               // token 0..31
    const int qtr  = tid & 3;                // channel quarter
    const int lane = tid & 31;
    const int wid  = tid >> 5;               // warp 0..3

    __shared__ float q_s[GMAX][DMAX];
    __shared__ float s_s[DMAX];
    __shared__ float z_s[DMAX];
    __shared__ float part[4][GMAX][2];       // per-warp (m, sum) partials

    const int na = acnt[r * n_kv + kh];
    const int p  = sidx[((long)r * n_kv + kh) * mp + na + j];
    const long blk = bt[(long)r * bt_stride + p];

    // stage q (bf16 -> fp32) and the env-derived scale/zp for this page
    const __nv_bfloat16* qb = q + (long)r * q_st + (long)kh * G * d;
    for (int i = tid; i < G * d; i += 128)
        q_s[i / d][i % d] = __bfloat162float(qb[i]);
    const __nv_bfloat16* e = env + ((long)blk * n_kv + kh) * 2 * d;
    if (tid < d) {
        const float lo = __bfloat162float(e[tid]);
        const float hi = __bfloat162float(e[d + tid]);
        s_s[tid] = (hi - lo) * (1.0f / 15.0f);
        z_s[tid] = lo;
    }
    __syncthreads();

    // 16 bytes of token t's nibble row (one coalesced uint4 per thread)
    const uint4 u = reinterpret_cast<const uint4*>(
        kq + (((long)blk * n_kv + kh) * PAGE + t) * (d >> 1))[qtr];
    const unsigned int words[4] = {u.x, u.y, u.z, u.w};

    float acc[GMAX];
#pragma unroll
    for (int g = 0; g < GMAX; ++g) acc[g] = 0.0f;

#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {         // 4 bytes = channels c0..c0+3
        const unsigned int word = words[wi];
        const int c0 = qtr * 16 + wi * 4;
        const float4 s4A = *reinterpret_cast<const float4*>(&s_s[c0]);
        const float4 z4A = *reinterpret_cast<const float4*>(&z_s[c0]);
        const float4 s4B = *reinterpret_cast<const float4*>(&s_s[c0 + 64]);
        const float4 z4B = *reinterpret_cast<const float4*>(&z_s[c0 + 64]);
        float kA[4], kB[4];
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const unsigned int byte = (word >> (8 * bi)) & 0xFFu;
            const float sa = (&s4A.x)[bi], za = (&z4A.x)[bi];
            const float sb = (&s4B.x)[bi], zb = (&z4B.x)[bi];
            kA[bi] = fmaf((float)(byte & 0xFu), sa, za);
            kB[bi] = fmaf((float)(byte >> 4), sb, zb);
        }
#pragma unroll
        for (int g = 0; g < GMAX; ++g) {
            if (g >= G) continue;            // predicate, NOT break: break
                                             // defeats unrolling -> acc[]
                                             // spills to local memory
            const float4 qA = *reinterpret_cast<const float4*>(&q_s[g][c0]);
            const float4 qB = *reinterpret_cast<const float4*>(
                &q_s[g][c0 + 64]);
            float a = acc[g];
            a = fmaf(qA.x, kA[0], a); a = fmaf(qB.x, kB[0], a);
            a = fmaf(qA.y, kA[1], a); a = fmaf(qB.y, kB[1], a);
            a = fmaf(qA.z, kA[2], a); a = fmaf(qB.z, kB[2], a);
            a = fmaf(qA.w, kA[3], a); a = fmaf(qB.w, kB[3], a);
            acc[g] = a;
        }
    }

    // token dot = sum over the 4 quarter-threads (adjacent lanes)
#pragma unroll
    for (int g = 0; g < GMAX; ++g) {
        if (g >= G) continue;
        acc[g] += __shfl_xor_sync(0xFFFFFFFFu, acc[g], 1);
        acc[g] += __shfl_xor_sync(0xFFFFFFFFu, acc[g], 2);
        acc[g] = acc[g] * sm_scale;          // token logit (valid at qtr==0)
    }

    // LSE: each warp holds 8 tokens' logits at lanes {0,4,...,28}; reduce
    // max/sum within the warp over stride 4 lanes, combine 4 warps in smem.
#pragma unroll
    for (int g = 0; g < GMAX; ++g) {
        if (g >= G) continue;
        float m = (qtr == 0) ? acc[g] : -INFINITY;
#pragma unroll
        for (int o = 16; o >= 4; o >>= 1)
            m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
        m = __shfl_sync(0xFFFFFFFFu, m, 0);
        float e1 = (qtr == 0) ? expf(acc[g] - m) : 0.0f;
#pragma unroll
        for (int o = 16; o >= 4; o >>= 1)
            e1 += __shfl_xor_sync(0xFFFFFFFFu, e1, o);
        if (lane == 0) { part[wid][g][0] = m; part[wid][g][1] = e1; }
    }
    __syncthreads();
    if (tid < G) {                            // thread g combines 4 warps
        const int g = tid;
        float m = fmaxf(fmaxf(part[0][g][0], part[1][g][0]),
                        fmaxf(part[2][g][0], part[3][g][0]));
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w)
            s += part[w][g][1] * expf(part[w][g][0] - m);
        masses[(long)r * m_sr + (long)kh * m_sh + (long)g * m_sg + p]
            = m + logf(s);
    }
}

void i4_rescore(torch::Tensor q, torch::Tensor env, torch::Tensor kq,
                torch::Tensor bt, torch::Tensor sidx, torch::Tensor acnt,
                torch::Tensor scnt, torch::Tensor masses,
                double sm_scale, int64_t n_req, int64_t n_kv, int64_t G,
                int64_t d, int64_t mp) {
    TORCH_CHECK(d == 128, "i4cuda: d must be 128");
    TORCH_CHECK(G <= GMAX, "i4cuda: G too large");
    TORCH_CHECK(kq.size(2) == PAGE, "i4cuda: page must be 32");
    dim3 grid((unsigned)mp, (unsigned)n_kv, (unsigned)n_req);
    dim3 block(128);
    auto stream = at::cuda::getCurrentCUDAStream();
    i4_rescore_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(env.data_ptr()),
        kq.data_ptr<uint8_t>(),
        bt.data_ptr<int>(), sidx.data_ptr<int>(),
        acnt.data_ptr<int>(), scnt.data_ptr<int>(),
        masses.data_ptr<float>(),
        (float)sm_scale, (int)n_kv, (int)G, (int)d,
        (long)q.stride(0), (int)bt.stride(0), (int)mp,
        (long)masses.stride(0), (long)masses.stride(1),
        (long)masses.stride(2));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("i4_rescore", &i4_rescore, "int4 fused-dequant page rescore");
}
"""

_MOD = None
_TRIED = False


def get() -> object | None:
    """Build (once, hash-cached) and return the extension, or None."""
    global _MOD, _TRIED
    if _TRIED:
        return _MOD
    _TRIED = True
    # default OFF: measured SLOWER than the Triton kernel (see module
    # docstring); opt-in for future mma.sync work
    if os.environ.get("KVCOMP_DYN_I4CUDA", os.environ.get(
            "KVCOMP_I4CUDA", "0")) in ("", "0"):
        return None
    try:
        from torch.utils.cpp_extension import load_inline
        _MOD = load_inline(
            name="dynkv_i4cuda",
            cpp_sources="",
            cuda_sources=_CUDA_SRC,
            extra_cuda_cflags=["-O3",
                               "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=False)
        print("[i4cuda] hand-CUDA int4 rescore ACTIVE", flush=True)
    except Exception as e:                    # noqa: BLE001
        print(f"[i4cuda] build failed ({type(e).__name__}: {e}) -> "
              "Triton int4 path", flush=True)
        _MOD = None
    return _MOD


def rescore(q: torch.Tensor, meta, block_table: torch.Tensor, st,
            n_req: int, n_kv: int, d: int, scale: float) -> bool:
    """Launch the CUDA rescore over st.shortidx[.., alwcnt:alwcnt+shortcnt).

    Returns False if the extension is unavailable (caller falls back to the
    Triton kernel). Same contract as _rescore_int4_kernel_b: writes masses
    for the shortlisted pages only; sync-free; graph-capturable.
    """
    mod = get()
    if mod is None:
        return False
    if (q.dtype != torch.bfloat16 or q.stride(-1) != 1
            or q.stride(1) != d or d != 128
            or not meta.env.is_contiguous() or not meta.kq.is_contiguous()
            or not st.shortidx.is_contiguous()):
        return False                        # layout surprise -> Triton path
    mod.i4_rescore(q, meta.env, meta.kq, block_table, st.shortidx,
                   st.alwcnt, st.shortcnt, st.masses, scale,
                   n_req, n_kv, st.G, d, st.max_pages)
    return True
