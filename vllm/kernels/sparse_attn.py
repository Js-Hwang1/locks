"""Triton kernels for decode-time dynamic block-sparse KV attention.

Three kernels (see vllm/README.md for the pipeline and vLLM mapping):

  block_score_envelope  — stage-1 index: q x (lo, hi) per-block key envelopes
  block_rescore_exact   — stage-2: exact per-block log-mass over candidates
  sparse_paged_decode   — online-softmax attention over
                          [sinks | selected blocks | suffix | remainder slot]

Conventions: K/V contiguous (KV, T, d); block i = rows [i*B, (i+1)*B);
q is (H, d) for ONE decode token; GQA: query head h uses KV head h // G.
fp32 accumulation, bf16/fp16 loads. Each kernel has a PyTorch fp32 reference
(`*_ref`) used by vllm/test_kernels.py.
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


# --------------------------------------------------------------------------- #
# Kernel 1: envelope block scores (stage-1 shortlist)                          #
# --------------------------------------------------------------------------- #
@triton.jit
def _block_score_env_kernel(q_ptr, lo_ptr, hi_ptr, out_ptr,
                            H: tl.constexpr, KV: tl.constexpr, NB,
                            D: tl.constexpr, TILE: tl.constexpr):
    h = tl.program_id(0)
    tb = tl.program_id(1)
    kh = h // (H // KV)
    offs_b = tb * TILE + tl.arange(0, TILE)
    mask_b = offs_b < NB
    offs_d = tl.arange(0, D)
    q = tl.load(q_ptr + h * D + offs_d).to(tl.float32)              # (D,)
    lo = tl.load(lo_ptr + kh * NB * D + offs_b[:, None] * D + offs_d[None, :],
                 mask=mask_b[:, None], other=0.0).to(tl.float32)    # (TILE, D)
    hi = tl.load(hi_ptr + kh * NB * D + offs_b[:, None] * D + offs_d[None, :],
                 mask=mask_b[:, None], other=0.0).to(tl.float32)
    s = tl.sum(tl.maximum(q[None, :] * lo, q[None, :] * hi), axis=1)
    tl.store(out_ptr + h * NB + offs_b, s, mask=mask_b)


def block_score_envelope(q: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """q (H, d); lo/hi (KV, NB, d) -> scores (H, NB) fp32."""
    H, D = q.shape
    KV, NB, _ = lo.shape
    out = torch.empty(H, NB, device=q.device, dtype=torch.float32)
    TILE = 32
    _block_score_env_kernel[(H, triton.cdiv(NB, TILE))](
        q, lo, hi, out, H=H, KV=KV, NB=NB, D=D, TILE=TILE)
    return out


def block_score_envelope_ref(q, lo, hi):
    H = q.shape[0]
    KV = lo.shape[0]
    G = H // KV
    qf, lof, hif = q.float(), lo.float(), hi.float()
    lo_h = lof.repeat_interleave(G, 0)
    hi_h = hif.repeat_interleave(G, 0)
    return torch.maximum(qf[:, None, :] * lo_h, qf[:, None, :] * hi_h).sum(-1)


# --------------------------------------------------------------------------- #
# Kernel 2: exact block log-mass over shortlist candidates (stage-2)           #
# --------------------------------------------------------------------------- #
@triton.jit
def _block_rescore_kernel(q_ptr, k_ptr, cand_ptr, out_ptr, sm_scale,
                          H: tl.constexpr, KV: tl.constexpr, T, NCAND,
                          B: tl.constexpr, D: tl.constexpr):
    h = tl.program_id(0)
    c = tl.program_id(1)
    kh = h // (H // KV)
    offs_d = tl.arange(0, D)
    q = tl.load(q_ptr + h * D + offs_d).to(tl.float32)
    blk = tl.load(cand_ptr + h * NCAND + c)
    rows = blk * B + tl.arange(0, B)
    mask = rows < T
    k = tl.load(k_ptr + kh * T * D + rows[:, None] * D + offs_d[None, :],
                mask=mask[:, None], other=0.0).to(tl.float32)       # (B, D)
    s = tl.sum(q[None, :] * k, axis=1) * sm_scale
    s = tl.where(mask, s, float("-inf"))
    m = tl.max(s, axis=0)
    lse = m + tl.log(tl.sum(tl.exp(s - m), axis=0))
    tl.store(out_ptr + h * NCAND + c, lse)


def block_rescore_exact(q: torch.Tensor, K: torch.Tensor, cand: torch.Tensor,
                        block: int) -> torch.Tensor:
    """q (H, d); K (KV, T, d); cand (H, NCAND) int32 block ids -> log-mass (H, NCAND)."""
    H, D = q.shape
    KV, T, _ = K.shape
    NCAND = cand.shape[1]
    out = torch.empty(H, NCAND, device=q.device, dtype=torch.float32)
    _block_rescore_kernel[(H, NCAND)](
        q, K, cand.to(torch.int32), out, 1.0 / math.sqrt(D),
        H=H, KV=KV, T=T, NCAND=NCAND, B=block, D=D)
    return out


def block_rescore_exact_ref(q, K, cand, block):
    H, D = q.shape
    KV, T, _ = K.shape
    G = H // KV
    out = torch.empty(H, cand.shape[1], device=q.device, dtype=torch.float32)
    for h in range(H):
        kh = h // G
        for c in range(cand.shape[1]):
            b = int(cand[h, c])
            rows = torch.arange(b * block, min((b + 1) * block, T), device=q.device)
            s = (K[kh, rows].float() @ q[h].float()) / math.sqrt(D)
            out[h, c] = torch.logsumexp(s, dim=0)
    return out


# --------------------------------------------------------------------------- #
# Kernel 3: block-sparse paged decode attention (the hot path)                 #
# --------------------------------------------------------------------------- #
@triton.jit
def _sparse_decode_kernel(q_ptr, k_ptr, v_ptr, ks_ptr, vs_ptr, tab_ptr,
                          brem_ptr, vrem_ptr, o_ptr, sm_scale,
                          H: tl.constexpr, KV: tl.constexpr, T, S, NSEL,
                          N_SINK: tl.constexpr, B: tl.constexpr, D: tl.constexpr,
                          USE_REM: tl.constexpr):
    h = tl.program_id(0)
    kh = h // (H // KV)
    offs_d = tl.arange(0, D)
    q = tl.load(q_ptr + h * D + offs_d).to(tl.float32) * sm_scale

    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros([D], dtype=tl.float32)

    # --- sinks: rows [0, N_SINK) ---
    rows0 = tl.arange(0, N_SINK)
    k0 = tl.load(k_ptr + kh * T * D + rows0[:, None] * D + offs_d[None, :]).to(tl.float32)
    v0 = tl.load(v_ptr + kh * T * D + rows0[:, None] * D + offs_d[None, :]).to(tl.float32)
    s0s = tl.sum(q[None, :] * k0, axis=1)
    mn0 = tl.maximum(m_i, tl.max(s0s, axis=0))
    a0 = tl.exp(m_i - mn0)
    p0s = tl.exp(s0s - mn0)
    l_i = l_i * a0 + tl.sum(p0s, axis=0)
    acc = acc * a0 + tl.sum(p0s[:, None] * v0, axis=0)
    m_i = mn0

    # --- selected blocks ---
    for j in range(NSEL):
        blk = tl.load(tab_ptr + kh * NSEL + j)
        rows = blk * B + tl.arange(0, B)
        mask = rows < T
        k = tl.load(k_ptr + kh * T * D + rows[:, None] * D + offs_d[None, :],
                    mask=mask[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_ptr + kh * T * D + rows[:, None] * D + offs_d[None, :],
                    mask=mask[:, None], other=0.0).to(tl.float32)
        s = tl.sum(q[None, :] * k, axis=1)
        s = tl.where(mask, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    # --- suffix: question + generated tokens, fully attended ---
    for j in range(0, tl.cdiv(S, B)):
        rows = j * B + tl.arange(0, B)
        mask = rows < S
        k = tl.load(ks_ptr + kh * S * D + rows[:, None] * D + offs_d[None, :],
                    mask=mask[:, None], other=0.0).to(tl.float32)
        v = tl.load(vs_ptr + kh * S * D + rows[:, None] * D + offs_d[None, :],
                    mask=mask[:, None], other=0.0).to(tl.float32)
        s = tl.sum(q[None, :] * k, axis=1)
        s = tl.where(mask, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    # --- remainder slot: one virtual token = (Z,U) mass correction ---
    if USE_REM:
        srem = tl.load(brem_ptr + kh)                     # absolute logit (log mass)
        vr = tl.load(vrem_ptr + kh * D + offs_d).to(tl.float32)
        mnr = tl.maximum(m_i, srem)
        ar = tl.exp(m_i - mnr)
        pr = tl.exp(srem - mnr)
        l_i = l_i * ar + pr
        acc = acc * ar + pr * vr
        m_i = mnr

    tl.store(o_ptr + h * D + offs_d, acc / l_i)


def sparse_paged_decode(q, K, V, K_suf, V_suf, table, n_sink=4,
                        beta_rem=None, v_rem=None) -> torch.Tensor:
    """q (H, d); K/V (KV, T, d); K_suf/V_suf (KV, S, d); table (KV, b) int32.
    Returns o (H, d) fp32. beta_rem (KV,) log-mass + v_rem (KV, d) optional."""
    H, D = q.shape
    KV, T, _ = K.shape
    S = K_suf.shape[1]
    NSEL = table.shape[1]
    use_rem = beta_rem is not None
    if not use_rem:
        beta_rem = torch.zeros(KV, device=q.device, dtype=torch.float32)
        v_rem = torch.zeros(KV, D, device=q.device, dtype=torch.float32)
    o = torch.empty(H, D, device=q.device, dtype=torch.float32)
    _sparse_decode_kernel[(H,)](
        q, K, V, K_suf, V_suf, table.to(torch.int32),
        beta_rem.float(), v_rem.float(), o, 1.0 / math.sqrt(D),
        H=H, KV=KV, T=T, S=S, NSEL=NSEL, N_SINK=n_sink, B=32, D=D,
        USE_REM=use_rem)
    return o


def sparse_paged_decode_ref(q, K, V, K_suf, V_suf, table, n_sink=4,
                            beta_rem=None, v_rem=None, block=32):
    H, D = q.shape
    KV, T, _ = K.shape
    G = H // KV
    o = torch.empty(H, D, device=q.device, dtype=torch.float32)
    scale = 1.0 / math.sqrt(D)
    for h in range(H):
        kh = h // G
        rows = list(range(n_sink))
        for b in table[kh].tolist():
            rows += [r for r in range(b * block, min((b + 1) * block, T))]
        k = torch.cat([K[kh, rows].float(), K_suf[kh].float()])
        v = torch.cat([V[kh, rows].float(), V_suf[kh].float()])
        s = (k @ q[h].float()) * scale
        if beta_rem is not None:
            s = torch.cat([s, beta_rem[kh].view(1).float()])
            v = torch.cat([v, v_rem[kh].view(1, -1).float()])
        p = torch.softmax(s, dim=0)
        o[h] = p @ v
    return o
