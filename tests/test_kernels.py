"""Kernel bitwise gates (1 GPU) — the trustworthy, batch-noise-free regression
net for any change to the hand-CUDA Hopper kernels.

Gates (THE RELIABLE INVARIANTS):
  * CUDA r8i4 score       -> top-b SETS bit-identical to the Triton selector's
                             selected top-b SETS identical -> the golden math).
  * (the quad/clse/r8 score gates were deleted 2026-07-22 with their modes)
                             page_table/page_cnt byte-equal (the CUDA scorer).
  * CUDA topb_select      == Triton topb_select on the SAME score: page_table +
                             page_cnt BYTE-equal (isolates the selector).
  * decode(all pages)     == fp32 dense attention          (both backends).
  * decode(top-b pages)   == fp32 dense restricted to them (both backends).
  * CUDA decode           == Triton decode at MATCHED split-K (Δ small).
  * kernel determinism    same inputs twice -> byte-identical score.

Fixtures come from conftest: ``cuda_score`` / ``cuda_topb`` / ``cuda_decode``
skip a gate cleanly if that extension failed to build.
"""
from __future__ import annotations

import importlib.util as _ilu
import os
import sys as _sys
from pathlib import Path as _P

import pytest

torch = pytest.importorskip("torch")


def _sib(name):
    """Load a sibling helper (``_kit``) by explicit path under a unique module
    name, so a neighbouring test tree that also ships a ``_kit.py``
    (tests/distributed/) can never shadow ours via sys.path ordering."""
    key = "locks_tests_" + name
    if key not in _sys.modules:
        spec = _ilu.spec_from_file_location(key, _P(__file__).with_name(name + ".py"))
        mod = _ilu.module_from_spec(spec)
        _sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return _sys.modules[key]


kit = _sib("_kit")

pytestmark = pytest.mark.kernels

# (name, kwargs) for build_r8_case — covers multi-req, single-long, GQA, big-K.
SCORE_SHAPES = [
    ("multi_req", dict(seq_lens=[512, 700, 256], n_kv=8, G=4, seed=0)),
    ("single_long", dict(seq_lens=[2048], n_kv=8, G=4, seed=2)),
    ("gqa8x8", dict(seq_lens=[1024, 400], n_kv=8, G=8, seed=3)),
    ("bigK_scale", dict(seq_lens=[768], n_kv=8, G=4, seed=4, k_scale=6.0)),
]
DECODE_SHAPES = [
    ("multi_req", dict(seq_lens=[2000, 1500, 2048, 999], n_kv=8, G=4)),
    ("single", dict(seq_lens=[2048], n_kv=8, G=4, seed=1)),
    ("gqa8x8", dict(seq_lens=[1536, 800], n_kv=8, G=8, seed=2)),
]

SCORE_REL_TOL = 2e-3      # fp32 tl.dot / int8-TC accumulation vs einsum noise
DECODE_DENSE_TOL = 5e-2   # split-K online-softmax vs fp32 dense (scratch_r8c)
DECODE_CROSS_TOL = 5e-3   # CUDA vs Triton decode at matched split-K


def _ids(shapes):
    return [s[0] for s in shapes]


# --------------------------------------------------------------------------- #
# Stage A — score + select                                                     #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kw", [s[1] for s in SCORE_SHAPES], ids=_ids(SCORE_SHAPES))
def test_cuda_score_topb_sets_match_triton(require_gpu, locks_importable,
                                           cuda_score, cuda_topb, kw):
    """CUDA r8i4 score -> the selected top-b SETS are bit-identical to Triton's,
    and page_table / page_cnt are byte-equal.  (Raw scores differ by ~1e-4
    tensor-core noise; the SETS are the certified-selection contract.)"""
    case = kit.build_r8_case(**kw)
    kit.stage_a_build_derive(case)

    kit.run_score_triton(case)
    kit.run_topb_triton(case)
    sets_t = kit.table_sets(case.st, case.n_req)
    tab_t = case.st.page_table.clone()
    cnt_t = case.st.page_cnt.clone()
    score_t = case.st.score.clone()

    case.st.score.zero_()
    kit.reset_selection(case.st)
    kit.run_score_cuda(case)
    rel = kit.score_reldelta(case.st, score_t, case.n_req)
    kit.run_topb_cuda(case)
    sets_c = kit.table_sets(case.st, case.n_req)

    mism = [k for k in sets_t if sets_c[k] != sets_t[k]]
    assert not mism, (f"CUDA-vs-Triton top-b SET mismatch at {mism[:4]} "
                      f"({len(mism)} groups); score rel|Δ|={rel:.2e}")
    assert torch.equal(case.st.page_table, tab_t), "page_table not byte-equal"
    assert torch.equal(case.st.page_cnt, cnt_t), "page_cnt not byte-equal"
    assert rel < SCORE_REL_TOL, f"CUDA score rel|Δ| vs Triton = {rel:.2e}"


@pytest.mark.parametrize("kw", [s[1] for s in SCORE_SHAPES], ids=_ids(SCORE_SHAPES))
def test_cuda_topb_byte_eq_triton(require_gpu, locks_importable, cuda_topb, kw):
    """Isolate the selector: on the SAME (Triton) score, CUDA topb_select and
    Triton topb_select write byte-identical page_table + page_cnt."""
    case = kit.build_r8_case(**kw)
    kit.stage_a_build_derive(case)
    kit.run_score_triton(case)            # fixed score buffer for both selectors

    kit.run_topb_triton(case)
    tab_t = case.st.page_table.clone()
    cnt_t = case.st.page_cnt.clone()

    kit.reset_selection(case.st)
    kit.run_topb_cuda(case)
    assert torch.equal(case.st.page_table, tab_t), "topb page_table not byte-equal"
    assert torch.equal(case.st.page_cnt, cnt_t), "topb page_cnt not byte-equal"


def test_cuda_score_is_deterministic(require_gpu, locks_importable, cuda_score):
    """Same inputs N times -> byte-identical CUDA score AND byte-identical
    selection (no race / nondeterminism).  This is the project's hardest rule:
    selected pages must be identical, always.

    ``st.score`` and ``st.score_h`` are allocated ``torch.empty`` and the
    kernels write ONLY [0, n_sel_hi) (the tail is scratch that no consumer
    reads, see ``select_cuda.nrmtopb_select_kernel``: ``score[sbase + i]`` under
    ``i < n_sel_hi``).  The pre-2026-07-22 version of this gate zeroed the whole
    buffer BETWEEN the two calls, so its full-tensor ``torch.equal`` compared
    the kernel output against whatever the caching allocator had left in the
    never-written tail -- it passed in isolation and failed once earlier gates
    had dirtied the pool (measured: 192 differing elements, ALL outside
    [0, n_sel_hi), zero inside; ours_doc/SUITE_NUMERIC_2026-07-22.md).  Zero
    before EVERY call instead (the ``test_tailopt._run_sel`` convention): the
    full-tensor bitwise comparison is then honest AND still full-tensor."""
    case = kit.build_r8_case(seq_lens=[900, 1200], seed=7)
    kit.stage_a_build_derive(case)
    nsh = case.st.n_sel_hi[:case.n_req].tolist()

    case.st.score.zero_()
    case.st.score_h.zero_()
    kit.reset_selection(case.st)          # page_table is torch.empty too
    kit.run_score_cuda(case)
    a = case.st.score.clone()
    a_h = case.st.score_h.clone()
    a_tab = case.st.page_table.clone()
    a_cnt = case.st.page_cnt.clone()

    for i in range(4):
        case.st.score.zero_()
        case.st.score_h.zero_()
        kit.reset_selection(case.st)
        kit.run_score_cuda(case)
        assert torch.equal(case.st.score, a), \
            f"CUDA r8i4 score is nondeterministic (repeat {i})"
        assert torch.equal(case.st.score_h, a_h), \
            f"CUDA r8i4 per-head score_h is nondeterministic (repeat {i})"
        assert torch.equal(case.st.page_table, a_tab), \
            f"CUDA r8i4 SELECTED PAGES are nondeterministic (repeat {i})"
        assert torch.equal(case.st.page_cnt, a_cnt), \
            f"CUDA r8i4 page_cnt is nondeterministic (repeat {i})"

    # ...and a FRESH state object on the same inputs selects the same pages
    # (no dependence on buffer history / allocation address).
    case2 = kit.build_r8_case(seq_lens=[900, 1200], seed=7)
    kit.stage_a_build_derive(case2)
    kit.reset_selection(case2.st)
    kit.run_score_cuda(case2)
    for r in range(case.n_req):
        assert torch.equal(case2.st.score[r, :, :nsh[r]], a[r, :, :nsh[r]]), \
            "CUDA r8i4 score depends on the state object"
    assert torch.equal(case2.st.page_table, a_tab), \
        "CUDA r8i4 selection depends on the state object"
    assert torch.equal(case2.st.page_cnt, a_cnt), "page_cnt depends on state"


# --------------------------------------------------------------------------- #
# Stage A — NRM GQA combine (the production default) + CLSE score mode          #
# --------------------------------------------------------------------------- #
def test_quad_combine_default_is_nrm(locks_importable):
    """Production default: the GQA combine is nrm (the +5.8pt AIME / LongBench-
    safe win; group-max was the WORST combine).  Pins the DEFAULT so a silent
    revert to group-max is caught; 'max' stays a valid opt-in for ablation."""
    from locks.config import LocksConfig
    assert LocksConfig().quad_combine == "nrm", "nrm must be the default combine"
    assert LocksConfig(quad_combine="max").quad_combine == "max",         "group-max must stay reachable for ablation"
    with pytest.raises(ValueError):
        LocksConfig(quad_combine="softmax")


@pytest.mark.parametrize("backend", ["triton", "cuda"])
@pytest.mark.parametrize("kw", [s[1] for s in DECODE_SHAPES], ids=_ids(DECODE_SHAPES))
def test_decode_all_pages_equals_dense(request, require_gpu, locks_importable,
                                       backend, kw):
    """decode over ALL pages == full fp32 dense attention (the split-K / online-
    softmax / merge math gate)."""
    if backend == "cuda":
        request.getfixturevalue("cuda_decode")
    dc = kit.build_decode_case(select="all", **kw)
    out = torch.zeros(len(dc.seq_lens), dc.n_kv * dc.G, dc.d, device=kit.DEV,
                      dtype=torch.bfloat16)
    (kit.run_decode_cuda if backend == "cuda" else kit.run_decode_triton)(dc, out)
    errs = kit.decode_vs_dense_err(dc, out)
    worst = max(m for m, _ in errs)
    assert worst < DECODE_DENSE_TOL, f"{backend} all-pages max_abs={worst:.3e}"


@pytest.mark.parametrize("backend", ["triton", "cuda"])
@pytest.mark.parametrize("kw", [s[1] for s in DECODE_SHAPES], ids=_ids(DECODE_SHAPES))
def test_decode_topb_equals_restricted_dense(request, require_gpu,
                                             locks_importable, backend, kw):
    """decode over the selected top-b pages == fp32 dense RESTRICTED to exactly
    those pages (the sparse-masking gate: attends exactly the selected set)."""
    if backend == "cuda":
        request.getfixturevalue("cuda_decode")
    dc = kit.build_decode_case(select="topb", budget=0.10, **kw)
    out = torch.zeros(len(dc.seq_lens), dc.n_kv * dc.G, dc.d, device=kit.DEV,
                      dtype=torch.bfloat16)
    (kit.run_decode_cuda if backend == "cuda" else kit.run_decode_triton)(dc, out)
    errs = kit.decode_vs_dense_err(dc, out)
    worst = max(m for m, _ in errs)
    assert worst < DECODE_DENSE_TOL, f"{backend} top-b max_abs={worst:.3e}"


@pytest.mark.parametrize("kw", [s[1] for s in DECODE_SHAPES], ids=_ids(DECODE_SHAPES))
def test_cuda_decode_matches_triton_matched_split(require_gpu, locks_importable,
                                                  cuda_decode, kw):
    """CUDA decode == Triton decode at MATCHED split-K (same pps_min): the tiny
    residual is bf16/fp16 tensor-core rounding, not a math divergence."""
    dc = kit.build_decode_case(select="topb", budget=0.10, **kw)
    n_req = len(dc.seq_lens)
    out_t = torch.zeros(n_req, dc.n_kv * dc.G, dc.d, device=kit.DEV,
                        dtype=torch.bfloat16)
    kit.run_decode_triton(dc, out_t)
    # Force the CUDA split kernel onto the Triton wrapper's pps_min so the two
    # accumulate over the same contiguous page chunks (matched split-K).
    pps = 4 if n_req == 1 else 16
    prev = os.environ.get("LOCKS_CUDA_PPS")
    os.environ["LOCKS_CUDA_PPS"] = str(pps)
    try:
        out_c = torch.zeros_like(out_t)
        kit.run_decode_cuda(dc, out_c)
    finally:
        if prev is None:
            os.environ.pop("LOCKS_CUDA_PPS", None)
        else:
            os.environ["LOCKS_CUDA_PPS"] = prev
    d = (out_c.float() - out_t.float()).abs()
    mx = d.max().item()
    rel = mx / (out_t.float().abs().max().item() + 1e-6)
    assert mx < DECODE_CROSS_TOL, (f"CUDA vs Triton decode max_abs={mx:.3e} "
                                   f"rel={rel:.3e} (pps_min={pps})")


@pytest.mark.parametrize("sel", ["all", "topb"])
@pytest.mark.parametrize("kw", [s[1] for s in DECODE_SHAPES], ids=_ids(DECODE_SHAPES))
def test_cuda_decode_fused_equals_dense(request, require_gpu, locks_importable,
                                        cuda_decode, sel, kw):
    """The merge-FOLDED fused decode (``LOCKS_CUDA_FUSED=1`` -> one launch, no
    split-K partials / no merge) == fp32 dense (all-pages) / restricted-dense
    (top-b), AND == the split+merge CUDA path.  Guards the fused epilogue's
    cross-page-group flash-combine."""
    prev = os.environ.get("LOCKS_CUDA_FUSED")
    os.environ["LOCKS_CUDA_FUSED"] = "1"
    try:
        dc = kit.build_decode_case(select=sel, budget=0.10, **kw)
        out_f = torch.zeros(len(dc.seq_lens), dc.n_kv * dc.G, dc.d,
                            device=kit.DEV, dtype=torch.bfloat16)
        kit.run_decode_cuda(dc, out_f)          # dispatch -> fused
    finally:
        if prev is None:
            os.environ.pop("LOCKS_CUDA_FUSED", None)
        else:
            os.environ["LOCKS_CUDA_FUSED"] = prev
    errs = kit.decode_vs_dense_err(dc, out_f)
    worst = max(m for m, _ in errs)
    assert worst < DECODE_DENSE_TOL, f"fused {sel} vs dense max_abs={worst:.3e}"
    # also byte-close to the split+merge CUDA path on the SAME selection
    out_c = torch.zeros_like(out_f)
    kit.run_decode_cuda(dc, out_c)              # dispatch -> split+merge (n_req<8)
    mx = (out_f.float() - out_c.float()).abs().max().item()
    assert mx < DECODE_CROSS_TOL, f"fused vs split+merge max_abs={mx:.3e}"


@pytest.mark.parametrize("backend", ["triton", "cuda", "fused"])
@pytest.mark.parametrize("kw", [s[1] for s in DECODE_SHAPES], ids=_ids(DECODE_SHAPES))
def test_decode_skewed_variable_counts_match_dense(request, require_gpu,
                                                   locks_importable, backend,
                                                   kw):
    """VARIABLE per-unit page counts: with EXTREME per-(kv-head) count skew --
    one head keeps every page, one keeps only sink+window, the rest random
    counts -- every decode path (Triton split, CUDA split+merge, CUDA fused)
    still equals the fp32 dense reference restricted to exactly the selected
    sets.  Guards the data-dependent ``page_cnt`` loop bounds under the widest
    per-unit count spread the selector can produce."""
    if backend != "triton":
        request.getfixturevalue("cuda_decode")
    prev = os.environ.get("LOCKS_CUDA_FUSED")
    if backend == "fused":
        os.environ["LOCKS_CUDA_FUSED"] = "1"
    try:
        dc = kit.build_decode_case(select="skew", **kw)
        out = torch.zeros(len(dc.seq_lens), dc.n_kv * dc.G, dc.d,
                          device=kit.DEV, dtype=torch.bfloat16)
        (kit.run_decode_triton if backend == "triton"
         else kit.run_decode_cuda)(dc, out)
    finally:
        if backend == "fused":
            if prev is None:
                os.environ.pop("LOCKS_CUDA_FUSED", None)
            else:
                os.environ["LOCKS_CUDA_FUSED"] = prev
    errs = kit.decode_vs_dense_err(dc, out)
    worst = max(m for m, _ in errs)
    cnts = dc.st.page_cnt[:len(dc.seq_lens)]
    assert worst < DECODE_DENSE_TOL, (
        f"{backend} skewed-count decode max_abs={worst:.3e} "
        f"(cnt min={int(cnts.min())} max={int(cnts.max())})")


# --------------------------------------------------------------------------- #
# Steady-state finalize-tail rebuild (scratch_deepopt3 iter 2)                #
# --------------------------------------------------------------------------- #
# Contract: on a steady finalize step, ``*_build_tail`` (batched all-layer,
# sync-free) must reproduce the full ``*_build_refresh`` state for the pages it
# touches, up to (a) int8-quant last-lsb (batched cublas may differ in final-ulp
# fp32 before the round) and (b) a PER-COLUMN EIGENVECTOR SIGN (eigh sign is
# arbitrary and ulp-sensitive across batch shapes; the score is invariant: V
# enters SQUARED in quad, and c/Vk columns flip JOINTLY in r8 so c·(Vkᵀq) is
# unchanged).  Layers get DIFFERENT K tensors so a layer-indexing bug cannot
# cancel.
TAIL_SEQS = [
    ("boundary_mix", [512, 700, 256]),   # 512/256 exactly at a page boundary
    ("all_boundary", [1024, 2048]),
    ("short_row", [768, 8]),             # 8 < page -> clamps to page 0
]

# r8i4 requantization band for the page score.  DERIVED (2026-07-22,
# ours_doc/SUITE_NUMERIC_2026-07-22.md), NOT relaxed to make a red test green:
#
#   * r8i4 stores the rank-8 basis V as int4 with per-column step
#     s_V = absmax_d(V[:,r])/7, so round-to-nearest costs |dV| <= absmax(V)/14
#     = 7.1% of the column scale.  The coefficients C are int8 (step
#     absmax/127 -> 0.39%) and mu is int8, so the int4 BASIS dominates by 18x.
#     The deleted r8 mode this gate's old 1e-2 was calibrated on stored the
#     basis in int8: that 18x is exactly why the number did not transfer.
#   * Two FROM-SCRATCH builds of the same page may retain different rank-8
#     eigenbases: the 16x16 page gram comes from a batched GEMM whose reduction
#     order depends on the batch shape, and cusolver's syev rotates arbitrarily
#     inside near-degenerate clusters (measured boundary ratio S2[-9]/S2[-8] =
#     0.88-0.92 on the pages that trip this gate).  The rotation is exactly
#     score-invariant in real arithmetic; the int4 GRID is not rotation
#     invariant, so the two builds carry independent errors of the size above.
#   * Measured over 4 shapes x 8 seeds x 3 layers, H200:
#       refresh vs bulk        max 1.94e-2  median 9.1e-3
#       bulk(97) vs bulk(8192) max 1.52e-2  median 8.8e-3   <- SAME statistic,
#           and both of those are from-scratch builds, so this spread cannot be
#           staleness
#       refresh vs refresh     0 exactly    (the path IS deterministic)
#   * Injected-defect signal, same shape (scratch_suite_numeric/
#     falsifier_stale.py): ONE stale page out of 192 -> 3.08e-1; a stale LAYER
#     -> 5.70e-1.
#   * Like-for-like baseline: the SAME sweep run against the deleted int8-basis
#     r8 mode at commit fbd79d6 gives a worst spread of 3.85e-3, i.e. the int4
#     basis widens it 5.0x -- which is where this gate's old 1e-2 came from
#     (2.6x head-room over 3.85e-3).
#   Band 5e-2 keeps EXACTLY that head-room ratio on the measured r8i4 maximum
#   (2.6x above 1.94e-2), and sits 6.2x below the smallest injected-defect
#   signal.  Two-sided, unlike the old number.
#   * For scale: the r8i4 estimator's own deviation from the EXACT fp32 page
#     LSE is 1.9e-1 to 3.2e-1 relative, so 5e-2 is ~20% of the method's own
#     error.
# The gate that actually catches a bad summary is the rotation-invariant
# reconstruction-quality check below (RECON_REL_TOL), which separates natural
# spread from the stale-page signal by 3 orders of magnitude.
R8I4_SCORE_REQUANT_BAND = 5e-2
# bulk/tail vs refresh per-page reconstruction-error RATIO - 1.
#   natural spread (4 shapes x 8 seeds x tail+bulk):        max 7.3e-4
#   injected stale page / stale layer:                      1.38 / 1.47
# 5e-3 sits 7x above the natural maximum and 280x below the defect signal.
RECON_REL_TOL = 5e-3
RECON_ABS_MAX = 0.80       # a rank-8 int4 summary of iid-normal pages sits at
                           # ~0.57-0.61; > 0.8 means the summary is garbage


def _recon_rel(st, K_layers, blocks):
    """Per (layer, block, kv-head) relative reconstruction error
    ||dequant(C).dequant(V)^T - dc||_F / ||dc||_F, where dc is the TRUE centered
    page from the live K.  This is the object the score actually reads and it is
    invariant to the eigenbasis sign/order/rotation ambiguity, so it separates
    "a legitimately different but equally good basis" (ratio ~ 1) from a stale,
    mis-indexed or mis-quantized summary (ratio far from 1)."""
    from locks.selection.r8i4_state import RNK as _RNK
    out = []
    for lidx, K in enumerate(K_layers):
        v4 = st.pp_v4[lidx, blocks].to(torch.int16)      # (n,n_kv,RNK,d/2)
        vs = st.pp_vs[lidx, blocks].float()
        c8 = st.pp_c8[lidx, blocks].float()              # (n,n_kv,page,RNK)
        cs = st.pp_cs[lidx, blocks].float()
        n, n_kv, r, dh = v4.shape
        Vq = torch.empty(n, n_kv, r, dh * 2, device=v4.device,
                         dtype=torch.float32)
        Vq[..., 0::2] = (((v4 & 0xF) ^ 8) - 8).float()   # lo nibble = even d
        Vq[..., 1::2] = ((((v4 >> 4) & 0xF) ^ 8) - 8).float()
        assert r == _RNK
        rec = (c8 * cs[..., None]) @ (Vq * vs[..., None])   # (n,n_kv,page,d)
        Kp = K[blocks].permute(0, 2, 1, 3).float()          # (n,n_kv,page,d)
        dc = Kp - Kp.mean(2, keepdim=True)
        num = (rec - dc).flatten(2).norm(dim=-1)
        den = dc.flatten(2).norm(dim=-1).clamp_min(1e-9)
        out.append(num / den)
    return torch.cat(out)


def _tail_vs_force(mode, seq_lens, which="tail"):
    """r8i4 build-lifecycle equivalence: the incremental path (tail / delta)
    must reproduce the from-scratch bulk rebuild bit for bit.  ``mode`` is kept
    as a parameter so the surviving call sites read unchanged, but r8i4 is the
    only score since 2026-07-22."""
    L = 3
    case = kit.build_r8i4_case(seq_lens, seed=11)
    from locks.selection import r8i4_build_bulk as bulk
    from locks.selection import r8i4_build_refresh as refresh
    from locks.selection import r8i4_build_tail as tail
    fields = ("pp_v4", "pp_vs", "pp_c8", "pp_cs", "pp_mu8", "pp_mus", "pp_tag")
    mk = lambda: kit.make_state(  # noqa: E731
        L=L, NB=case.K.shape[0], n_kv=8, G=4, d=kit.HEAD_DIM,
        page=kit.PAGE, r=kit.RANK, R=case.st.max_reqs, MP=case.st.max_pages)

    torch.manual_seed(77)
    K_layers = [torch.randn_like(case.K) for _ in range(L)]
    st_ref, st_tail = mk(), mk()
    for lidx in range(L):
        refresh(st_ref, lidx, K_layers[lidx], case.bt, case.sl, case.n_req,
                force=True)

    sl64 = case.sl[:case.n_req].to(torch.int64)
    fin1 = (sl64 // kit.PAGE - 1).clamp(min=0)
    if which == "tail":
        # rows that "just crossed" a boundary (sl % page == 0), as the builder
        # gate selects them; their last finalized page is what the tail builds.
        rows = torch.nonzero((sl64 % kit.PAGE == 0)
                             & (sl64 >= kit.PAGE)).squeeze(-1)
        assert rows.numel() > 0
        n = tail(st_tail, K_layers, case.bt, case.sl, case.n_req, rows)
        assert n == L * rows.numel()
        blocks = case.bt[rows].to(torch.int64).gather(
            1, fin1[rows][:, None]).squeeze(1)
    else:                                    # bulk: ALL finalized pages
        max_fin = int((sl64 // kit.PAGE).max().item())
        n = bulk(st_tail, K_layers, case.bt, case.sl, case.n_req, max_fin,
                 chunk_pairs=97)             # force the slicing path too
        assert n == L * case.n_req * max_fin
        pidx = torch.arange(max_fin, device=sl64.device)
        valid = pidx[None, :] < (sl64 // kit.PAGE)[:, None]
        blocks = case.bt[:case.n_req, :max_fin].to(torch.int64)[valid]
    assert blocks.numel() > 0

    # Eigenvector columns are defined only up to PER-COLUMN SIGN, ORDER, and
    # (at near-degenerate eigenvalues) an arbitrary ROTATION of the eigenspace
    # -- all ulp-sensitive across batch shapes and all SCORE-invariant. The
    # rotation-invariant state objects the score actually reads are:
    #   quad:  M = V·diag(sig2)·Vᵀ      (the quadratic form)
    #   r8:    Rec = c·Vkᵀ              (the reconstructed centered K)
    # Compare those (dequantized), plus the alignment-free fields directly.
    # r8i4 stores the basis as packed int4 with per-column scales, so the
    # rotation-invariant reconstruction C·Vt is awkward to form in a test.
    # The invariant that actually matters is the one the SCORE reads, and it is
    # gated directly below; here we compare only the ALIGNMENT-FREE fields,
    # which carry no eigenbasis sign/rotation ambiguity at all.
    def _codes(f, a, b):
        # mu has no eigh ambiguity: ulp-level cublas noise flips at most ONE
        # int8 lsb on a tiny fraction of codes.
        d = (a - b).abs()
        assert d.max().item() <= 1, f"{f}: code diff {d.max().item()}"
        frac = (d > 0).float().mean().item()
        assert frac < 5e-2, f"{f}: {frac:.2e} codes differ"

    _codes("pp_mu8", getattr(st_ref, "pp_mu8")[:, blocks].float(),
           getattr(st_tail, "pp_mu8")[:, blocks].float())
    a = getattr(st_ref, "pp_mus")[:, blocks].float()
    b = getattr(st_tail, "pp_mus")[:, blocks].float()
    assert torch.allclose(a, b, rtol=5e-3, atol=2e-4), "pp_mus"
    a = getattr(st_ref, "pp_tag")[:, blocks].float()
    b = getattr(st_tail, "pp_tag")[:, blocks].float()
    assert torch.equal(a, b), "tag mismatch (copied bytes must be exact)"

    # ROTATION-INVARIANT QUALITY GATE (2026-07-22): the eigenbasis the two paths
    # retain may legitimately differ (sign / order / rotation inside a
    # near-degenerate cluster), but the RECONSTRUCTION ERROR against the true
    # centered page may not: a stale summary, a layer/block indexing slip or a
    # broken quantization all move it by O(1) while a rotation moves it by
    # <1e-4.  This is the gate that would catch a build-once-and-store defect;
    # it is 35x tighter than the score band below.
    ublk = torch.unique(blocks)
    q_ref = _recon_rel(st_ref, K_layers, ublk)
    q_inc = _recon_rel(st_tail, K_layers, ublk)
    assert float(q_ref.max()) < RECON_ABS_MAX, \
        f"refresh reconstruction is not a summary: {float(q_ref.max()):.3f}"
    ratio = (q_inc / q_ref.clamp_min(1e-9))
    assert float((ratio - 1.0).abs().max()) < RECON_REL_TOL, (
        f"{which} summary QUALITY differs from refresh: reconstruction-error "
        f"ratio in [{float(ratio.min()):.6f}, {float(ratio.max()):.6f}] "
        f"(refresh max {float(q_ref.max()):.5f}, {which} max "
        f"{float(q_inc.max()):.5f}) -- a rotated basis stays within "
        f"{RECON_REL_TOL:.0e}; a stale or mis-indexed summary does not")

    # semantic gate: the two states must SCORE the same at the REBUILT pages
    # (sign flips cancel exactly; the 1-lsb code flips must stay in the quant
    # noise floor). tail: the crossing rows' tail page; bulk: the whole scored
    # region of every request (bulk built every finalized page).
    from locks.selection import derive_page_params
    derive_page_params(st_ref, case.sl, case.n_req)
    derive_page_params(st_tail, case.sl, case.n_req)
    from locks.selection.r8i4_score_cuda import r8i4_score_state as _score
    nsh = st_ref.n_sel_hi[:case.n_req].to(torch.int64)

    def _pick(score_t):
        if which == "tail":
            ok = torch.nonzero(fin1[rows] < nsh[rows]).squeeze(-1)
            return score_t[rows[ok], :, fin1[rows[ok]]].clone()
        vals = []
        for req in range(case.n_req):
            vals.append(score_t[req, :, :nsh[req].clamp_min(0)])
        return torch.cat([v.reshape(-1) for v in vals])

    for lidx in range(L):
        _score(st_ref, lidx, case.q, case.bt, case.sl, case.n_req, case.scale)
        s_ref = _pick(st_ref.score)
        _score(st_tail, lidx, case.q, case.bt, case.sl, case.n_req, case.scale)
        s_tail = _pick(st_tail.score)
        if s_ref.numel() == 0:
            continue
        scale = s_ref.abs().max().clamp_min(1e-6)
        rel = ((s_ref - s_tail).abs().max() / scale).item()
        # Band = the r8i4 int4 REQUANTIZATION spread of a rotated basis, derived
        # at R8I4_SCORE_REQUANT_BAND above.  It is a backstop, not the gate:
        # the sharp one is the reconstruction-quality check.
        assert rel < R8I4_SCORE_REQUANT_BAND, \
            f"layer {lidx}: {which}-vs-refresh score rel {rel:.2e}"


@pytest.mark.parametrize("seqs", [s[1] for s in TAIL_SEQS], ids=_ids(TAIL_SEQS))
def test_r8i4_build_tail_matches_refresh(require_gpu, locks_importable, seqs):
    _tail_vs_force("r8", seqs)


@pytest.mark.parametrize("seqs", [s[1] for s in TAIL_SEQS], ids=_ids(TAIL_SEQS))
def test_r8i4_build_bulk_matches_refresh(require_gpu, locks_importable, seqs):
    _tail_vs_force("r8", seqs, which="bulk")


@pytest.mark.parametrize("defect", ["stale_page", "stale_layer"])
def test_r8i4_lifecycle_gates_reject_a_stale_summary(require_gpu,
                                                     locks_importable, defect):
    """FALSIFIER for the two tolerances above: they must FIRE on the defect
    class they exist for -- a stored summary that no longer describes the live
    K (the build-once-and-store failure mode).  Without this, widening a
    tolerance to cover the legitimate int4 requantization band could quietly
    make the gate blind, which is the exact failure the 2026-07-22 numeric
    investigation was asked to avoid.

    Injects ONE stale page out of ~192, and separately a whole stale LAYER,
    into an otherwise correct bulk build."""
    L = 3
    case = kit.build_r8i4_case([1024, 2048], seed=11)
    from locks.selection import derive_page_params, r8i4_build_bulk
    from locks.selection import r8i4_build_refresh as refresh
    mk = lambda: kit.make_state(  # noqa: E731
        L=L, NB=case.K.shape[0], n_kv=8, G=4, d=kit.HEAD_DIM, page=kit.PAGE,
        r=kit.RANK, R=case.st.max_reqs, MP=case.st.max_pages)
    torch.manual_seed(77)
    K_layers = [torch.randn_like(case.K) for _ in range(L)]
    st_ref, st_bad = mk(), mk()
    for lidx in range(L):
        refresh(st_ref, lidx, K_layers[lidx], case.bt, case.sl, case.n_req,
                force=True)
    sl64 = case.sl[:case.n_req].to(torch.int64)
    max_fin = int((sl64 // kit.PAGE).max().item())
    r8i4_build_bulk(st_bad, K_layers, case.bt, case.sl, case.n_req, max_fin,
                    chunk_pairs=97)
    pidx = torch.arange(max_fin, device=sl64.device)
    valid = pidx[None, :] < (sl64 // kit.PAGE)[:, None]
    ublk = torch.unique(case.bt[:case.n_req, :max_fin].to(torch.int64)[valid])

    fields = ("pp_v4", "pp_vs", "pp_c8", "pp_cs", "pp_mu8", "pp_mus")
    if defect == "stale_page":                 # a missed rebuild on one block
        b0, b1 = int(ublk[3]), int(ublk[7])
        for f in fields:
            getattr(st_bad, f)[:, b0] = getattr(st_bad, f)[:, b1]
    else:                                      # layer 1 kept layer 0's summary
        for f in fields:
            getattr(st_bad, f)[1] = getattr(st_bad, f)[0]

    ratio = (_recon_rel(st_bad, K_layers, ublk)
             / _recon_rel(st_ref, K_layers, ublk).clamp_min(1e-9))
    hit = float((ratio - 1.0).abs().max())
    assert hit > RECON_REL_TOL, (
        f"{defect}: reconstruction gate is BLIND -- ratio-1 {hit:.2e} "
        f"<= tol {RECON_REL_TOL:.0e}")

    derive_page_params(st_ref, case.sl, case.n_req)
    derive_page_params(st_bad, case.sl, case.n_req)
    from locks.selection.r8i4_score_cuda import r8i4_score_state as _score
    nsh = st_ref.n_sel_hi[:case.n_req].to(torch.int64)
    worst = 0.0
    for lidx in range(L):
        _score(st_ref, lidx, case.q, case.bt, case.sl, case.n_req, case.scale)
        a = st_ref.score.clone()
        _score(st_bad, lidx, case.q, case.bt, case.sl, case.n_req, case.scale)
        for req in range(case.n_req):
            h = int(nsh[req])
            if h <= 0:
                continue
            sc = a[req, :, :h].abs().max().clamp_min(1e-6)
            worst = max(worst, float((a[req, :, :h]
                                      - st_bad.score[req, :, :h])
                                     .abs().max() / sc))
    assert worst > R8I4_SCORE_REQUANT_BAND, (
        f"{defect}: score band is BLIND -- rel {worst:.2e} <= band "
        f"{R8I4_SCORE_REQUANT_BAND:.0e}")


# --------------------------------------------------------------------------- #
# Delta rebuild on batch-composition changes (scratch_deepopt3 iter 6)         #
# --------------------------------------------------------------------------- #
# Contract: ``*_build_delta`` = ONE batched all-layer TAG SCAN over every
# finalized page; ONLY blocks whose stored tag mismatches the live K (in any
# layer) rebuild -- never-built pages are stale via NaN-init tags, row
# shuffles / drain steps / same-content block reuse cost zero rebuilds, and
# content changes (slot reuse) are caught at the original tag-trust level.
def _delta_case(mode):
    """r8i4 tag-scan delta lifecycle.  ``mode`` kept as a parameter so the
    surviving call sites read unchanged; r8i4 is the only score."""
    L = 3
    case = kit.build_r8i4_case([512, 704], seed=13)
    from locks.selection import r8i4_build_bulk as bulk
    from locks.selection import r8i4_build_delta as delta
    mk = lambda: kit.make_state(  # noqa: E731
        L=L, NB=case.K.shape[0], n_kv=8, G=4, d=kit.HEAD_DIM,
        page=kit.PAGE, r=kit.RANK, R=case.st.max_reqs, MP=case.st.max_pages)
    mu_f, tag_f = "pp_mu8", "pp_tag"

    torch.manual_seed(99)
    K_layers = [torch.randn_like(case.K) for _ in range(L)]
    st = mk()
    n_req = case.n_req
    sl1 = case.sl.clone()                      # final lens [512, 704]
    sl0 = sl1.clone()
    sl0[:n_req] -= 64                          # earlier lens (4 pages fewer)
    fin0 = sl0[:n_req].to(torch.int64) // kit.PAGE
    fin1 = sl1[:n_req].to(torch.int64) // kit.PAGE
    mf0, mf1 = int(fin0.max()), int(fin1.max())
    bulk(st, K_layers, case.bt, sl0, n_req, mf0)     # consistent built state
    return (case, st, K_layers, delta, sl1, fin0, fin1, mf1, mu_f, tag_f,
            n_req)


def _corrupt(st, mu_f, layer, block):
    getattr(st, mu_f)[layer, block] ^= 0x7F        # flip mu code bits


@pytest.mark.parametrize("mode", ["quad", "r8"])
def test_build_delta_rebuilds_only_stale(require_gpu, locks_importable, mode):
    """New (never-built) pages rebuild; built pages with valid tags are
    SKIPPED (a deliberate mu corruption survives)."""
    (case, st, K_layers, delta, sl1, fin0, fin1, mf1, mu_f, tag_f,
     n_req) = _delta_case(mode)
    old_blk = int(case.bt[0, 1])
    _corrupt(st, mu_f, 1, old_blk)
    old_bytes = getattr(st, mu_f)[1, old_blk].clone()
    n = delta(st, K_layers, case.bt, sl1, n_req, mf1)
    expected = 3 * int((fin1 - fin0).sum())
    assert n == expected, f"delta built {n} != {expected}"
    assert torch.equal(getattr(st, mu_f)[1, old_blk], old_bytes), \
        "tag-valid page must be skipped"
    new_blk = int(case.bt[1, int(fin0[1])])
    for lidx in range(3):
        want = K_layers[lidx][new_blk, kit.PAGE - 1, :, :st.tagw] \
            .to(getattr(st, tag_f).dtype)
        assert torch.equal(getattr(st, tag_f)[lidx, new_blk], want)


@pytest.mark.parametrize("mode", ["quad", "r8"])
def test_build_delta_content_change_rebuilds(require_gpu, locks_importable,
                                             mode):
    """A built block whose K CONTENT changed (slot reuse writing new data)
    goes tag-stale in that layer -> the block rebuilds in all layers."""
    (case, st, K_layers, delta, sl1, fin0, fin1, mf1, mu_f, tag_f,
     n_req) = _delta_case(mode)
    old_blk = int(case.bt[0, 1])
    K_layers[1][old_blk] += 1.0                    # content (and tag) change
    _corrupt(st, mu_f, 2, old_blk)
    old_bytes = getattr(st, mu_f)[2, old_blk].clone()
    n = delta(st, K_layers, case.bt, sl1, n_req, mf1)
    expected = 3 * (int((fin1 - fin0).sum()) + 1)
    assert n == expected, f"delta built {n} != {expected}"
    assert not torch.equal(getattr(st, mu_f)[2, old_blk], old_bytes), \
        "stale block must rebuild in every layer"


@pytest.mark.parametrize("mode", ["quad", "r8"])
def test_build_delta_row_shuffle_zero_work(require_gpu, locks_importable,
                                           mode):
    """Row condensation / drain shuffles move rows, not blocks: with
    unchanged content the delta must rebuild NOTHING."""
    (case, st, K_layers, delta, sl1, fin0, fin1, mf1, mu_f, tag_f,
     n_req) = _delta_case(mode)
    bt2 = case.bt.clone()
    bt2[0], bt2[1] = case.bt[1].clone(), case.bt[0].clone()
    sl2 = sl1.clone()
    sl2[0], sl2[1] = sl1[1].item(), sl1[0].item()
    sl2[:n_req] -= 64                              # back at the BUILT lens
    mf = int((sl2[:n_req].to(torch.int64) // kit.PAGE).max())
    n = delta(st, K_layers, bt2, sl2, n_req, mf)
    assert n == 0, f"row shuffle must cost zero rebuilds, got {n}"


@pytest.mark.parametrize("mode", ["quad", "r8"])
def test_build_delta_shrunken_batch_safe(require_gpu, locks_importable, mode):
    """Shorter batch than ever built: in-bounds, zero rebuilds when tags are
    still valid."""
    (case, st, K_layers, delta, sl1, fin0, fin1, mf1, mu_f, tag_f,
     n_req) = _delta_case(mode)
    sl2 = sl1.clone()
    sl2[:n_req] = 96
    mf2 = int((sl2[:n_req].to(torch.int64) // kit.PAGE).max())
    n = delta(st, K_layers, case.bt, sl2, n_req, mf2)
    assert n == 0, f"built prefix pages are tag-valid, got {n}"
