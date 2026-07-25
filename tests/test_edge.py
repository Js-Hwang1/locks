"""Edge-case gates (1 GPU) — short-ctx dense fallback, budget sweep, sink/window,
GQA fan-outs, ragged + padded batches, empty selections.

These are kernel-level (synthetic paged K/KV, no engine) so they are fast and
batch-noise-free.  Each selection edge is checked two ways: the Triton selector
matches the torch top-b reference AND the hand-CUDA selector is byte-identical to
Triton on the same score.
"""
from __future__ import annotations

import importlib.util as _ilu
import sys as _sys
from pathlib import Path as _P

import pytest

torch = pytest.importorskip("torch")


def _sib(name):
    """Load the sibling ``_kit`` by explicit path (immune to a neighbouring
    tests/distributed/_kit.py under any sys.path ordering)."""
    key = "locks_tests_" + name
    if key not in _sys.modules:
        spec = _ilu.spec_from_file_location(key, _P(__file__).with_name(name + ".py"))
        mod = _ilu.module_from_spec(spec)
        _sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return _sys.modules[key]


kit = _sib("_kit")

pytestmark = pytest.mark.edge


# --------------------------------------------------------------------------- #
def _triton_select(case):
    kit.stage_a_build_derive(case)
    kit.run_score_triton(case)
    kit.run_topb_triton(case)


def _assert_matches_torch_ref(case):
    got = kit.table_sets(case.st, case.n_req)
    want = kit.torch_topb_sets(case.st, case.st.score, case.sl, case.n_req)
    mism = [k for k in want if got[k] != want[k]]
    assert not mism, f"topb sets != torch ref at {mism[:4]} ({len(mism)} groups)"


def _assert_cuda_topb_byte_eq(case):
    """Re-run selection with the CUDA selector on the SAME score; byte-equal."""
    tab_t = case.st.page_table.clone()
    cnt_t = case.st.page_cnt.clone()
    kit.reset_selection(case.st)
    kit.run_topb_cuda(case)
    assert torch.equal(case.st.page_table, tab_t), "CUDA topb page_table diverged"
    assert torch.equal(case.st.page_cnt, cnt_t), "CUDA topb page_cnt diverged"


# --------------------------------------------------------------------------- #
# Short context: n_selectable <= 1 -> attend ALL pages (exact dense fallback). #
# --------------------------------------------------------------------------- #
def test_short_ctx_dense_fallback_triton(require_gpu, locks_importable):
    # sink=1,window=1: seq_len 32 -> 2 pages (nsh=1,n_sel=0); 48 -> 3 (n_sel=1).
    case = kit.build_r8_case([32, 48], seed=11)
    _triton_select(case)
    for req in range(case.n_req):
        npg = int(case.st.n_pages[req])
        for kv in range(case.st.n_kv):
            cnt = int(case.st.page_cnt[req, kv])
            assert cnt == npg, (f"short-ctx req{req} kv{kv}: kept {cnt} of {npg} "
                                "pages (must attend ALL when n_sel<=1)")
    _assert_matches_torch_ref(case)


def test_short_ctx_dense_fallback_cuda(require_gpu, locks_importable, cuda_topb):
    case = kit.build_r8_case([32, 48], seed=11)
    _triton_select(case)
    _assert_cuda_topb_byte_eq(case)


# --------------------------------------------------------------------------- #
# Budget sweep {0.02, 0.1, 1.0}.                                               #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("budget", [0.02, 0.1, 1.0])
def test_budget_sweep_triton(require_gpu, locks_importable, budget):
    case = kit.build_r8_case([1024, 700], budget=budget, seed=20)
    _triton_select(case)
    _assert_matches_torch_ref(case)
    if budget == 1.0:                       # b == n_selectable -> keep everything
        for req in range(case.n_req):
            npg = int(case.st.n_pages[req])
            for kv in range(case.st.n_kv):
                assert int(case.st.page_cnt[req, kv]) == npg, \
                    "budget=1.0 must keep all pages"


@pytest.mark.parametrize("budget", [0.02, 0.1, 1.0])
def test_budget_sweep_cuda_byte_eq(require_gpu, locks_importable, cuda_topb,
                                   budget):
    case = kit.build_r8_case([1024, 700], budget=budget, seed=20)
    _triton_select(case)
    _assert_cuda_topb_byte_eq(case)


# --------------------------------------------------------------------------- #
# Sink / window > 1 always-keep edges.                                         #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("sink,window", [(2, 2), (1, 3), (4, 1)])
def test_sink_window_always_kept(require_gpu, locks_importable, sink, window):
    case = kit.build_r8_case([1500, 640], sink_pages=sink, window_pages=window,
                             budget=0.1, seed=30)
    _triton_select(case)
    _assert_matches_torch_ref(case)
    for req in range(case.n_req):
        npg = int(case.st.n_pages[req])
        nsh = int(case.st.n_sel_hi[req])
        always = set(range(sink)) | set(range(nsh, npg))
        for kv in range(case.st.n_kv):
            kept = set(case.st.page_table[req, kv,
                                          :int(case.st.page_cnt[req, kv])].tolist())
            assert always <= kept, (f"req{req} kv{kv}: missing always-kept pages "
                                    f"{sorted(always - kept)}")


@pytest.mark.parametrize("sink,window", [(2, 2), (1, 3), (4, 1)])
def test_sink_window_cuda_byte_eq(require_gpu, locks_importable, cuda_topb,
                                  sink, window):
    case = kit.build_r8_case([1500, 640], sink_pages=sink, window_pages=window,
                             budget=0.1, seed=30)
    _triton_select(case)
    _assert_cuda_topb_byte_eq(case)


# --------------------------------------------------------------------------- #
# GQA fan-outs (n_kv < H): the score group-max + decode group tile.           #
# --------------------------------------------------------------------------- #
GQA = [("kv8_g4", dict(n_kv=8, G=4)), ("kv8_g8", dict(n_kv=8, G=8)),
       ("kv4_g8", dict(n_kv=4, G=8)), ("kv8_g2", dict(n_kv=8, G=2))]


@pytest.mark.parametrize("gk", [g[1] for g in GQA], ids=[g[0] for g in GQA])
def test_gqa_selection(require_gpu, locks_importable, gk):
    case = kit.build_r8_case([1024, 512], seed=40, **gk)
    _triton_select(case)
    _assert_matches_torch_ref(case)


@pytest.mark.parametrize("gk", [g[1] for g in GQA], ids=[g[0] for g in GQA])
def test_gqa_cuda_score_sets(require_gpu, locks_importable, cuda_score,
                             cuda_topb, gk):
    """The CUDA scorer's group-max union yields the same selected sets under
    every GQA fan-out."""
    case = kit.build_r8_case([1024, 512], seed=40, **gk)
    kit.stage_a_build_derive(case)
    kit.run_score_triton(case)
    kit.run_topb_triton(case)
    sets_t = kit.table_sets(case.st, case.n_req)
    case.st.score.zero_()
    kit.reset_selection(case.st)
    kit.run_score_cuda(case)
    kit.run_topb_cuda(case)
    sets_c = kit.table_sets(case.st, case.n_req)
    mism = [k for k in sets_t if sets_c[k] != sets_t[k]]
    assert not mism, f"GQA {gk}: CUDA score sets diverge at {mism[:4]}"


# --------------------------------------------------------------------------- #
# Ragged batch (wide seq spread) — selection + CUDA byte-eq.                   #
# --------------------------------------------------------------------------- #
def test_ragged_batch(require_gpu, locks_importable, cuda_topb):
    case = kit.build_r8_case([64, 3000, 300, 1200], seed=50)
    _triton_select(case)
    _assert_matches_torch_ref(case)
    _assert_cuda_topb_byte_eq(case)


# --------------------------------------------------------------------------- #
# Padded request rows: state sized to max_reqs > n_req; the extra rows must    #
# stay pristine (page_cnt 0) — no over-launch clobbering persistent buffers.   #
# --------------------------------------------------------------------------- #
def test_padded_request_rows_untouched(require_gpu, locks_importable, cuda_topb):
    case = kit.build_r8_case([512, 700], max_reqs=4, seed=60)
    assert case.st.max_reqs == 4 and case.n_req == 2
    _triton_select(case)
    assert int(case.st.page_cnt[2:].sum()) == 0, \
        "Triton selection wrote into padded request rows"
    # CUDA selector on the same score: real rows byte-eq, padded rows still 0.
    tab_t = case.st.page_table.clone()
    cnt_t = case.st.page_cnt.clone()
    kit.reset_selection(case.st)
    kit.run_topb_cuda(case)
    assert torch.equal(case.st.page_table[:2], tab_t[:2])
    assert torch.equal(case.st.page_cnt[:2], cnt_t[:2])
    assert int(case.st.page_cnt[2:].sum()) == 0, \
        "CUDA selection wrote into padded request rows"


# --------------------------------------------------------------------------- #
# Empty selection (page_cnt==0): decode must write zeros, never NaN.           #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("backend", ["triton", "cuda"])
def test_decode_empty_selection_writes_zero(request, require_gpu,
                                            locks_importable, backend):
    if backend == "cuda":
        request.getfixturevalue("cuda_decode")
    dc = kit.build_decode_case([2000, 1500, 999], select="all", seed=70)
    last = len(dc.seq_lens) - 1
    dc.st.page_cnt[last].zero_()               # simulate a padded / empty request
    dc.st.page_table[last].fill_(-1)
    out = torch.zeros(len(dc.seq_lens), dc.n_kv * dc.G, dc.d, device=kit.DEV,
                      dtype=torch.bfloat16)
    (kit.run_decode_cuda if backend == "cuda" else kit.run_decode_triton)(dc, out)
    assert not torch.isnan(out).any(), f"{backend} decode produced NaN"
    assert torch.count_nonzero(out[last]) == 0, \
        f"{backend} decode: empty-selection request must be all-zero"
    # the other requests still produced real (nonzero) output
    assert torch.count_nonzero(out[0]) > 0
