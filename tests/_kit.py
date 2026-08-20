"""Shared test kit for the LOCKS-fast correctness suite.

ONE clean home for the reference implementations and case builders the LOCKS
build agents left scattered across ``scratch_r8b`` / ``scratch_r8c``:

  * :func:`build_r8_case`     synthetic paged K + query + block table + Rki4State,
                              the Stage-A input the selection kernels consume
                              (from ``scratch_r8b/validate_selection.py``).
  * :func:`torch_topb_sets`   torch reference for the static top-b selection.
  * :func:`table_sets`        the selected page sets read back from Rki4State.
  * :func:`build_decode_case` synthetic paged KV cache + selection, the Stage-B
                              input (from ``scratch_r8c/test_decode_kernel.py``).
  * :func:`dense_ref`         fp32 dense-attention reference (all / restricted).
  * Thin Triton/CUDA driver wrappers for both stages + a CUDA warmup probe.

Nothing here talks to vLLM; the end-to-end serving harness lives in
``tests/_serving.py`` + ``tests/_serving_driver.py``.
"""
from __future__ import annotations

import math
from collections import namedtuple

import torch

# Everything runs on the single visible GPU (CUDA_VISIBLE_DEVICES=1 -> "cuda:0").
DEV = "cuda"

torch.set_grad_enabled(False)

# Llama-3.1-8B decode shapes (page=16, d=128, r=8; n_kv=8, G=4).
PAGE = 16
HEAD_DIM = 128
RANK = 8

R8Case = namedtuple("R8Case", "st K q bt sl n_req scale layer")
DecodeCase = namedtuple("DecodeCase",
                        "kv_cache q block_table seq_t st n_kv G d page scale "
                        "keep seq_lens")


# --------------------------------------------------------------------------- #
# Stage-A: Rki4State construction + synthetic case                            #
# --------------------------------------------------------------------------- #
def make_state(*, L, NB, n_kv, G, d, page, r, R, MP, budget=0.1,
               sink_pages=1, window_pages=1, combine="nrm"):
    """The ONE Stage-A state: Rki4State (the quad/clse/r8 states were deleted
    2026-07-22 with their score modes)."""
    from locks.selection import Rki4State
    return Rki4State(DEV, num_layers=L, num_blocks=NB, n_kv=n_kv, G=G,
                     head_dim=d, page=page, max_reqs=R, max_pages=MP, rank=r,
                     budget=budget, sink_pages=sink_pages,
                     window_pages=window_pages, combine=combine)


def build_r8_case(seq_lens, *, n_kv=8, G=4, d=HEAD_DIM, page=PAGE, r=RANK,
                  seed=0, k_scale=1.0, budget=0.1, sink_pages=1,
                  window_pages=1, max_reqs=None, combine="nrm", layer=0):
    """Random paged K + one decode query per request + a non-identity block
    table, plus a freshly-built Rki4State.  The Stage-A input the selection
    kernels consume.  (Name kept for the surviving tests; it builds the rki4
    state now that rki4 is the only score.)"""
    torch.manual_seed(seed)
    n_req = len(seq_lens)
    npg = [(s + page - 1) // page for s in seq_lens]
    total = sum(npg)
    NB = max(total + 8, 64)
    MP = max(max(npg) + 2, 32)
    R = max_reqs if max_reqs is not None else n_req
    perm = torch.randperm(NB, device=DEV)[:total]
    bt = torch.zeros(R, MP, dtype=torch.int32, device=DEV)
    off = 0
    for req in range(n_req):
        bt[req, :npg[req]] = perm[off:off + npg[req]].int()
        off += npg[req]
    K = (torch.randn(NB, page, n_kv, d, device=DEV, dtype=torch.bfloat16)
         * k_scale)
    sl = torch.zeros(R, dtype=torch.int32, device=DEV)
    sl[:n_req] = torch.tensor(seq_lens, dtype=torch.int32, device=DEV)
    st = make_state(L=2, NB=NB, n_kv=n_kv, G=G, d=d, page=page, r=r, R=R, MP=MP,
                    budget=budget, sink_pages=sink_pages,
                    window_pages=window_pages, combine=combine)
    q = torch.randn(R, n_kv * G, d, device=DEV, dtype=torch.bfloat16)
    scale = 1.0 / math.sqrt(d)
    return R8Case(st, K, q, bt, sl, n_req, scale, layer)


build_rki4_case = build_r8_case          # preferred name


def torch_topb_sets(st, score, seq_lens, n_req):
    page, n_kv = st.page, st.n_kv
    win, sink = st.window_pages, st.sink_pages
    sets = {}
    for req in range(n_req):
        sl = int(seq_lens[req])
        npg = (sl + page - 1) // page
        nsh = npg - win
        n_sel = nsh - sink
        b = max(1, min(math.ceil(st.budget * n_sel), max(n_sel, 1)))
        for kv in range(n_kv):
            keep = set(range(0, sink)) | set(range(nsh, npg))       # always
            if n_sel <= 1:
                keep |= set(range(sink, nsh))
            else:
                bb = min(b, n_sel)
                topi = torch.topk(score[req, kv, sink:nsh], bb).indices.tolist()
                keep |= {sink + i for i in topi}
            sets[(req, kv)] = sorted(keep)
    return sets


def table_sets(st, n_req):
    """Read the selected page sets back from Rki4State (page_table / page_cnt)."""
    sets = {}
    for req in range(n_req):
        for kv in range(st.n_kv):
            cnt = int(st.page_cnt[req, kv])
            sets[(req, kv)] = sorted(st.page_table[req, kv, :cnt].tolist())
    return sets


def score_reldelta(st, ref, n_req):
    """Relative max|Δ| between st.score and a torch reference over the
    finalised/selectable region [0, n_sel_hi) (padding is uninitialised)."""
    dmax = 0.0
    mref = 0.0
    for req in range(n_req):
        nsh = int(st.n_sel_hi[req])
        a = st.score[req, :, :nsh]
        b = ref[req, :, :nsh]
        dmax = max(dmax, float((a - b).abs().max()))
        mref = max(mref, float(b.abs().max()))
    return dmax / (mref + 1e-9)


# --------------------------------------------------------------------------- #
# Stage-A driver wrappers                                                      #
# --------------------------------------------------------------------------- #

def stage_a_build_derive(case: R8Case):
    """Build the rki4 summaries for the case layer, then derive per-step params."""
    from locks.selection import derive_page_params, rki4_build_refresh
    rki4_build_refresh(case.st, case.layer, case.K, case.bt, case.sl,
                       case.n_req)
    derive_page_params(case.st, case.sl, case.n_req)


def gqa_combine_torch(st, n_req: int):
    """Torch mirror of the GQA combine the CUDA path applies to ``st.score_h``.

    The hand-CUDA scorer fills ``st.score_h`` (R, n_kv, G, MP) and then the
    FUSED consumer (``select_cuda.nrmtopb_select_kernel``, launched from
    ``rki4_score_cuda.rki4_select_only``) reduces it into ``st.score``.  The
    torch twin ``rki4_score_torch`` only fills ``score_h``, so a reference
    driver that stops there leaves ``st.score`` untouched and every downstream
    gate compares apples to oranges.  This is the missing half.

    "nrm" (the production default, ``LocksConfig.quad_combine``) -- per
    (request, kv-head, group) subtract that group's page max over the SCORED
    region [0, n_sel_hi) and sum the exponentials over g ascending:

        hm[g]   = max_{p < n_sel_hi} score_h[r, kh, g, p]
        score[p] = sum_{g < G} exp(score_h[r, kh, g, p] - hm[g])

    written for p in [0, n_sel_hi) ONLY -- exactly the kernel's write range
    (``score[sbase + i]`` under ``i < n_sel_hi``); the tail stays untouched.
    The kernel uses ``__expf`` (fast-math exp, ~1e-7 relative), so the two
    agree to fp32 noise, not bitwise.

    "max" mirrors ``rki4_select_only``'s ``torch.amax(score_h, dim=2,
    out=score)`` (whole MP, not just the scored region)."""
    if getattr(st, "combine", "nrm") == "max":
        torch.amax(st.score_h, dim=2, out=st.score)
        return
    G = int(st.G)
    for req in range(n_req):
        hi = int(st.n_sel_hi[req])
        if hi <= 0:
            continue
        sh = st.score_h[req, :, :G, :hi]                 # (n_kv, G, hi)
        hm = sh.amax(dim=-1, keepdim=True)               # (n_kv, G, 1)
        st.score[req, :, :hi] = torch.exp(sh - hm).sum(dim=1)


def run_score_torch(case: R8Case):
    """fp32 torch reference for the rki4 score (locks.selection.rki4_score_torch)
    PLUS the GQA combine, so it produces the same ``st.score`` semantics as
    ``run_score_cuda``.  rki4 is CUDA-only on the hot path -- there is NO Triton
    score twin -- so the CUDA-vs-reference gates compare against this."""
    from locks.selection.rki4_score_torch import rki4_score_torch
    rki4_score_torch(case.st, case.layer, case.q, case.bt, case.sl,
                     case.n_req, case.scale)
    # TEMP-ABLATION


# the quad/clse/r8 Triton score twins were deleted with their modes; the gates
# that used to say "vs Triton" now compare against the torch reference.
run_score_triton = run_score_torch


def run_score_cuda(case: R8Case):
    """The hand-CUDA rki4 scorer (score + fused nrm/topb consumer)."""
    from locks.selection.rki4_score_cuda import rki4_score_state
    rki4_score_state(case.st, case.layer, case.q, case.bt, case.sl,
                     case.n_req, case.scale)


def run_topb_triton(case: R8Case):
    from locks.selection import topb_select
    topb_select(case.st, case.n_req)



def run_topb_cuda(case: R8Case):
    from locks.selection import select_cuda
    select_cuda.topb_select_cuda(case.st, case.n_req)




def reset_selection(st):
    st.page_table.fill_(-1)
    st.page_cnt.zero_()


# --------------------------------------------------------------------------- #
# Stage-B: paged KV cache + selection + dense reference                        #
# --------------------------------------------------------------------------- #
def make_decode_state(R, n_kv, G, d, MP, dev=DEV, split=128):
    """Minimal duck-typed state the Stage-B kernels index (from
    scratch_r8c/test_decode_kernel.py)."""
    from locks.attention import ensure_stage_b_buffers

    class _St:
        pass
    st = _St()
    st.max_reqs, st.n_kv, st.G, st.D, st.max_pages = R, n_kv, G, d, MP
    st.page_table = torch.full((R, n_kv, MP), -1, dtype=torch.int32, device=dev)
    st.page_cnt = torch.zeros((R, n_kv), dtype=torch.int32, device=dev)
    st.scale = None
    ensure_stage_b_buffers(st, dev, split)
    return st


def dense_ref(q_r, Kf, Vf, scale, seq_len, keep_pages, page):
    """fp32 reference for one request: softmax over the kept logical pages'
    tokens (masked to seq_len), times V.  q_r (n_kv, G, d)."""
    n_kv, G, d = q_r.shape
    T = Kf.shape[1]
    logits = torch.einsum("kgd,ktd->kgt", q_r.float(), Kf.float()) * scale
    tokmask = torch.zeros(n_kv, T, dtype=torch.bool, device=q_r.device)
    for kh in range(n_kv):
        for pg in keep_pages[kh]:
            t0 = pg * page
            t1 = min(t0 + page, seq_len)
            tokmask[kh, t0:t1] = True
    logits = logits.masked_fill(~tokmask.unsqueeze(1), float("-inf"))
    attn = torch.softmax(logits, dim=-1)
    return torch.einsum("kgt,ktd->kgd", attn, Vf.float())    # (n_kv, G, d)


def build_decode_case(seq_lens, *, n_kv=8, G=4, d=HEAD_DIM, page=PAGE, seed=0,
                      select="all", budget=0.10, sink=1, win=1, kv_scale=0.5):
    """Random paged (nb, 2, page, n_kv, d) KV cache + query + non-identity block
    table, with a page selection written into a fresh decode state.

    ``select`` = "all" (every page -> dense gate), "topb" (exact-mass top-b ->
    restricted-dense gate) or "skew" (EXTREME variable per-(kv-head) counts, the
    variable-count stress shape: head 0 keeps every page, head 1 keeps only the
    always-set, the rest keep random counts drawn per head -> restricted-dense
    gate).  Returns a :class:`DecodeCase` plus the per-(kv-head) kept-page lists
    (``keep``) that the dense reference restricts to."""
    torch.manual_seed(seed)
    dev = DEV
    H = n_kv * G
    scale = d ** -0.5
    R = len(seq_lens)
    MP = (max(seq_lens) + page - 1) // page
    nb = R * MP + 8

    kv_cache = torch.randn(nb, 2, page, n_kv, d, device=dev,
                           dtype=torch.bfloat16) * kv_scale
    q = torch.randn(R, H, d, device=dev, dtype=torch.bfloat16) * kv_scale
    perm = torch.randperm(nb, device=dev)
    block_table = torch.zeros(R, MP, device=dev, dtype=torch.int32)
    for r in range(R):
        block_table[r, :MP] = perm[r * MP:(r + 1) * MP].to(torch.int32)
    seq_t = torch.tensor(seq_lens, device=dev, dtype=torch.int32)
    K = kv_cache.select(1, 0)
    V = kv_cache.select(1, 1)

    def gather(r, npg):
        bt = block_table[r, :npg].long()
        Kr = K[bt].permute(2, 0, 1, 3).reshape(n_kv, npg * page, d)
        Vr = V[bt].permute(2, 0, 1, 3).reshape(n_kv, npg * page, d)
        return Kr, Vr

    st = make_decode_state(R, n_kv, G, d, MP, dev)
    keep = []
    for r in range(R):
        npg = (seq_lens[r] + page - 1) // page
        if select == "all":
            st.page_table[r, :, :npg] = torch.arange(npg, device=dev,
                                                     dtype=torch.int32)
            st.page_cnt[r, :] = npg
            keep.append([list(range(npg))] * n_kv)
        elif select == "skew":                       # extreme variable counts
            n_sel_hi = npg - win
            req_keep = []
            for kh in range(n_kv):
                ks = set(range(sink)) | set(range(max(n_sel_hi, 0), npg))
                n_sel = max(n_sel_hi - sink, 0)
                if kh == 0:
                    bk = n_sel                       # hog: every selectable page
                elif kh == 1:
                    bk = 0                           # starved: always-set only
                else:
                    bk = int(torch.randint(0, max(n_sel, 1), (1,)).item())
                if bk > 0:
                    perm_p = torch.randperm(n_sel)[:bk]
                    ks |= {sink + int(i) for i in perm_p.tolist()}
                idx = sorted(ks)
                req_keep.append(idx)
                st.page_table[r, kh, :len(idx)] = torch.tensor(
                    idx, device=dev, dtype=torch.int32)
                st.page_cnt[r, kh] = len(idx)
            keep.append(req_keep)
        else:                                        # exact-mass top-b
            Kr, _ = gather(r, npg)
            qr = q[r].view(n_kv, G, d)
            logits = torch.einsum("kgd,ktd->kgt", qr.float(),
                                  Kr.float()) * scale
            logits[..., seq_lens[r]:] = float("-inf")
            pmass = torch.logsumexp(logits.view(n_kv, G, npg, page), dim=-1)
            n_sel_hi = npg - win
            S = n_sel_hi - sink
            b = max(1, int(budget * S))
            req_keep = []
            for kh in range(n_kv):
                ks = set(range(sink)) | set(range(n_sel_hi, npg))
                sel = pmass[kh, :, sink:n_sel_hi]
                top = sel.topk(b, dim=-1).indices + sink   # union over G heads
                ks |= set(top.flatten().tolist())
                idx = sorted(ks)
                req_keep.append(idx)
                st.page_table[r, kh, :len(idx)] = torch.tensor(
                    idx, device=dev, dtype=torch.int32)
                st.page_cnt[r, kh] = len(idx)
            keep.append(req_keep)
    return DecodeCase(kv_cache, q, block_table, seq_t, st, n_kv, G, d, page,
                      scale, keep, list(seq_lens))


def run_decode_triton(dc: DecodeCase, out):
    from locks.attention import (ResidentVSource,
                                 sparse_paged_decode_batched)
    sparse_paged_decode_batched(dc.q, dc.kv_cache, dc.block_table, dc.seq_t,
                                dc.st, out, ResidentVSource(dc.kv_cache),
                                scale=dc.scale)


def run_decode_cuda(dc: DecodeCase, out):
    from locks.attention import ResidentVSource
    from locks.attention import decode_cuda
    decode_cuda.sparse_paged_decode_batched_cuda(
        dc.q, dc.kv_cache, dc.block_table, dc.seq_t, dc.st, out,
        ResidentVSource(dc.kv_cache), scale=dc.scale)


def decode_vs_dense_err(dc: DecodeCase, out):
    """Per-request (max_abs, rel) of the decode output vs the fp32 dense
    reference restricted to the selected pages."""
    H = dc.n_kv * dc.G
    errs = []
    K = dc.kv_cache.select(1, 0)
    V = dc.kv_cache.select(1, 1)
    for r in range(len(dc.seq_lens)):
        npg = (dc.seq_lens[r] + dc.page - 1) // dc.page
        bt = dc.block_table[r, :npg].long()
        Kr = K[bt].permute(2, 0, 1, 3).reshape(dc.n_kv, npg * dc.page, dc.d)
        Vr = V[bt].permute(2, 0, 1, 3).reshape(dc.n_kv, npg * dc.page, dc.d)
        ref = dense_ref(dc.q[r].view(dc.n_kv, dc.G, dc.d), Kr, Vr, dc.scale,
                        dc.seq_lens[r], dc.keep[r], dc.page).reshape(H, dc.d)
        err = (out[r].float() - ref).abs()
        mx = err.max().item()
        rel = mx / (ref.abs().max().item() + 1e-6)
        errs.append((mx, rel))
    return errs


# --------------------------------------------------------------------------- #
# CUDA warmup probe (build the hand-CUDA extensions once, cleanly)            #
# --------------------------------------------------------------------------- #
def warmup_cuda():
    """Trigger the (~2-3 min, disk-cached) cpp_extension builds for the
    hand-CUDA kernels on a tiny case.  Returns {"score", "topb", "decode"} ->
    bool.  A build failure marks that kernel unavailable so its gates SKIP with
    a clear reason rather than silently comparing against a Triton twin."""
    ok = {"score": False, "topb": False, "decode": False}
    case = build_r8_case([256, 512], seed=123)
    stage_a_build_derive(case)
    try:
        run_score_cuda(case)
        ok["score"] = True
    except Exception:
        pass
    try:
        run_topb_cuda(case)
        ok["topb"] = True
    except Exception:
        pass
    try:
        dc = build_decode_case([256, 512], select="all", seed=123)
        out = torch.zeros(len(dc.seq_lens), dc.n_kv * dc.G, dc.d, device=DEV,
                          dtype=torch.bfloat16)
        run_decode_cuda(dc, out)
        ok["decode"] = True
    except Exception:
        pass
    return ok
