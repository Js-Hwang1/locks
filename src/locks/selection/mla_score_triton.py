"""Fused Triton page-score kernel for LOCKS on MLA models.

Computes, per page p (grid over pages), the LOCKS page score
    page_score[p] = max_h max_{t<valid[p]} (q_c[h].C8[p,t] + q_rope[h].k_rope[p,t]) * scale
without ever materializing the [H, P, page] logit tensor the eager einsum builds
(the decode-time cost the kernel removes). One latent KV head shared by all H
query heads => the head combine is a max-union. Parametric in (H, D, Dr, page)
so one kernel serves V2-Lite (16,512,64,16), V3 (128,...), V4-Flash (64,...).

Gated ranking-identical to `mla_score_torch.mla_page_score_ref`
(see `ours_doc/MLA_KERNEL_DESIGN.md`, gate `scratch_mla/gate_mla_score.py`).

This is the V-recon variant: it consumes the rank-8 *reconstruction* C8, exactly
what the validated smoke selects on. The V-factored (int4 basis) variant is a
documented follow-up.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

NEG = -1e30


@triton.jit
def _mla_page_score_kernel(
    qc_ptr, qr_ptr, c8_ptr, kr_ptr, valid_ptr, out_ptr,
    scale,
    H: tl.constexpr, D: tl.constexpr, Dr: tl.constexpr,
    PAGE: tl.constexpr, BLK_H: tl.constexpr,
):
    p = tl.program_id(0)
    d = tl.arange(0, D)
    dr = tl.arange(0, Dr)
    t = tl.arange(0, PAGE)

    # page-local blocks loaded ONCE, transposed straight from HBM to [feat, PAGE]
    # (avoids holding both C8 and its SRAM transpose -> halves shared memory).
    c8t = tl.load(c8_ptr + p * PAGE * D + d[:, None] + t[None, :] * D)      # [D, PAGE]
    krt = tl.load(kr_ptr + p * PAGE * Dr + dr[:, None] + t[None, :] * Dr)   # [Dr, PAGE]
    valid_p = tl.load(valid_ptr + p)

    page_max = tl.full((), -1e30, tl.float32)
    for h0 in tl.static_range(0, H, BLK_H):
        hh = h0 + tl.arange(0, BLK_H)
        qc = tl.load(qc_ptr + hh[:, None] * D + d[None, :])     # [BLK_H, D]
        qr = tl.load(qr_ptr + hh[:, None] * Dr + dr[None, :])   # [BLK_H, Dr]
        s_nope = tl.dot(qc, c8t, input_precision="ieee")        # [BLK_H, PAGE]
        s_rope = tl.dot(qr, krt, input_precision="ieee")        # [BLK_H, PAGE]
        approx = (s_nope + s_rope) * scale
        approx = tl.where(t[None, :] < valid_p, approx, -1e30)
        head_max = tl.max(approx, axis=1)                       # [BLK_H]
        page_max = tl.maximum(page_max, tl.max(head_max, axis=0))
    tl.store(out_ptr + p, page_max)


def mla_page_score_triton(q_c, q_rope, C8, k_rope, valid, scale, blk_h=None):
    """Return page_score [P] fp32. See module docstring / MLA_KERNEL_DESIGN.md."""
    assert C8.is_cuda, "MLA score kernel is CUDA-only"
    P, page, D = C8.shape
    H = q_c.shape[0]
    Dr = q_rope.shape[1]
    assert q_c.shape == (H, D)
    assert q_rope.shape == (H, Dr)
    assert k_rope.shape == (P, page, Dr)
    assert valid.shape == (P,)

    q_c = q_c.contiguous().float()
    q_rope = q_rope.contiguous().float()
    C8 = C8.contiguous().float()
    k_rope = k_rope.contiguous().float()
    valid = valid.contiguous().to(torch.int32)

    if blk_h is None:
        # cap the head tile so qc[BLK_H, D] + c8t[D, PAGE] fit in shared memory
        blk_h = min(H, 16)
    assert H % blk_h == 0, f"H={H} must be divisible by BLK_H={blk_h}"

    out = torch.empty(P, device=C8.device, dtype=torch.float32)
    _mla_page_score_kernel[(P,)](
        q_c, q_rope, C8, k_rope, valid, out,
        float(scale), H, D, Dr, page, blk_h,
        num_warps=4, num_stages=1,
    )
    return out
