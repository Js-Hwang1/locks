"""TAIL-OPT (v0.1.2 delta) gates: the latency-consistency pass's fusions.

What this file pins (everything else is covered by the existing suite, which
exercises the new defaults automatically -- the fused nrm+topb IS the default
path of the rki4 nrm gate, merge2 IS the default
merge of every decode gate, and gather_fused IS the default tier plan of every
mem gate):

  * fused nrm+topb (score-kernel hmax handshake + single-pass combine + radix
    top-b in ONE launch) == the unfused (CUDA nrm kernel + CUDA topb) chain:
    st.score BITWISE, page_table/page_cnt BYTE-equal.
  * the hmax handshake buffer returns to its f2u(-inf) rest state after every
    fused step (the graph-replay invariant), and back-to-back steps with
    different q stay independent.
  * CUDA merge2 (4 units/CTA, PDL edges) == Triton merge within the decode
    cross tolerance, and is deterministic.
  * tier gather_fused (setup + fused plan + fetch, 3 launches) leaves a
    BITWISE-identical residency state to gather (add_ + miss_diff + victims +
    fetch, 4 launches).
"""
from __future__ import annotations

import os

import pytest
import torch

import _kit as kit
import _kit_mem as mkit

pytestmark = pytest.mark.kernels

DECODE_CROSS_TOL = 5e-3


class _env:
    """Temporarily set env vars (None = unset)."""

    def __init__(self, **kv):
        self.kv = kv
        self.old = {}

    def __enter__(self):
        for k, v in self.kv.items():
            self.old[k] = os.environ.get(k)
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)

    def __exit__(self, *a):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _run_sel(case, mode="rki4"):
    """CUDA score (+combine) + topb through the public entries.  Zeros
    st.score first so the never-written stale tail region [n_sel_hi, MP) is
    identically 0 across runs (it is scratch, never consumed by decode; only
    a full-tensor torch.equal would see it) -> the bitwise comparisons below
    test the MEANINGFUL region without a stale-tail false negative."""
    case.st.score.zero_()
    kit.reset_selection(case.st)
    kit.run_score_cuda(case)
    kit.run_topb_cuda(case)


def test_fused_nrmtopb_bitwise_eq_unfused(require_gpu, locks_importable,
                                          cuda_topb):
    """Fusion ON (default) == fusion OFF (the v0.1.1 chain): score bitwise,
    page_table/page_cnt byte-equal.  The fused kernel must reproduce the
    separate CUDA nrm kernel's exact float sequence and the topb kernel's
    exact selection bytes."""
    kw = dict(n_kv=8, G=4, seed=3, combine="nrm")
    case = kit.build_rki4_case([61 * kit.PAGE + 5, 40 * kit.PAGE, 512], **kw)
    kit.stage_a_build_derive(case)

    with _env(LOCKS_FUSE_NRMTOPB="0"):
        _run_sel(case)
    score_u = case.st.score.clone()
    tab_u = case.st.page_table.clone()
    cnt_u = case.st.page_cnt.clone()

    case.st.score.zero_()
    kit.reset_selection(case.st)
    with _env(LOCKS_FUSE_NRMTOPB="1"):
        _run_sel(case)
    torch.cuda.synchronize()

    assert torch.equal(case.st.score, score_u), \
        f"rki4: fused nrm+topb score not bitwise-equal to unfused"
    assert torch.equal(case.st.page_table, tab_u), \
        f"rki4: fused page_table not byte-equal"
    assert torch.equal(case.st.page_cnt, cnt_u), \
        f"rki4: fused page_cnt not byte-equal"


def test_fused_nrmtopb_hmax_rest_state(require_gpu, locks_importable,
                                       cuda_topb):
    """The hmax handshake path (opt-in via LOCKS_HMAX_MIN_REQ): after every
    fused step the handshake buffer is back at f2u(-inf) (the consumer resets
    what the score kernel published) -> graph replays start from the identical
    state; two steps with different q don't leak maxima into each other.
    LOCKS_HMAX_MIN_REQ=1 forces write_hm=1 so the atomicMax reduce + reset
    cycle is exercised (it is off by default, a measured net-negative)."""
    from locks.selection.rki4_score_cuda import _F2U_NEGINF
    seqs = [900 - 20 * i for i in range(4)]
    case = kit.build_rki4_case(seqs, n_kv=8, G=4, seed=5, combine="nrm")
    kit.stage_a_build_derive(case)
    with _env(LOCKS_FUSE_NRMTOPB="1", LOCKS_HMAX_MIN_REQ="1"):
        _run_sel(case, "quad")
        torch.cuda.synchronize()
        hm = case.st._nrmtopb_hmax
        assert (hm[:case.n_req] == _F2U_NEGINF).all(), \
            "hmax not reset to rest state after the fused step"
        # step 2 with a different q: run fused, then compare against a fresh
        # unfused run of the SAME q (any hmax leak would corrupt the combine)
        case.q.mul_(-1.3)
        _run_sel(case, "quad")
        score_f = case.st.score.clone()
        tab_f = case.st.page_table.clone()
    case.st.score.zero_()
    kit.reset_selection(case.st)
    with _env(LOCKS_FUSE_NRMTOPB="0"):
        _run_sel(case, "quad")
    torch.cuda.synchronize()
    assert torch.equal(case.st.score, score_f), "hmax leak across steps"
    assert torch.equal(case.st.page_table, tab_f), "selection leak"


def test_fused_nrmtopb_graph_capture_matches_eager(require_gpu,
                                                   locks_importable,
                                                   cuda_topb):
    """The fused score->nrmtopb pair captures into a CUDA graph and replays
    byte-identically (fixed shapes, no host sync, no alloc, hmax rest-state
    invariant across replays)."""
    case = kit.build_rki4_case([1024, 700], n_kv=8, G=4, seed=9, combine="nrm")
    kit.stage_a_build_derive(case)
    st = case.st
    with _env(LOCKS_FUSE_NRMTOPB="1"):
        def _run():
            _run_sel(case, "quad")
        _run()                                       # eager ref + builds
        tab_e = st.page_table.clone()
        cnt_e = st.page_cnt.clone()
        score_e = st.score.clone()
        kit.reset_selection(st)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                _run()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _run()
        st.page_table.fill_(-5)
        st.page_cnt.fill_(-5)
        st.score.zero_()
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
    assert torch.equal(st.page_table, tab_e), "fused graph replay != eager"
    assert torch.equal(st.page_cnt, cnt_e), "fused graph replay != eager (cnt)"
    assert torch.equal(st.score, score_e), "fused graph replay != eager (score)"


# (test_cuda_merge2_matches_triton_merge removed 2026-07-21, cleanup Wave 1:
# the merge2 kernel was deleted in P2, so LOCKS_CUDA_CMERGE=2 fell through to
# the same path as =0 and the test compared a path to itself.  See
# ours_doc/REFUTED_ARMS_INDEX.md; recover from tag pre-cleanup-2026-07-21.)


# (test_clse_kh4_bitwise_eq_kh2 and test_kh1_bitwise_eq_kh2 removed 2026-07-22,
# suite retarget: BOTH pinned the KH slab width of the deleted quad/CLSE i8-w
# kernel (`quad_score_cuda._I8W_KH`, env QI8W_KH).  The rki4 scorer has no slab
# width -- its grid is (req, kv-head, zsplit) with ONE kv-head per CTA -- so
# there is no rki4 equivalent of the constant, QI8W_KH is read nowhere in
# src/locks, and after the retarget the KH=4-vs-KH=2 gate compared a path to
# itself while the KH=1 gate raised AttributeError.  Same precedent as
# test_cuda_merge2_matches_triton_merge above; recover the quad originals from
# commit fbd79d6.)


def _tier_state(sim):
    r = sim.tier.residency
    return dict(p2s=r.page2slot.clone(), s2p=r.slot2page.clone(),
                lru=r.lru_clock.clone(), clock=r.clock.clone(),
                valid=r.pool_valid.clone(), hot=r.hot.clone(),
                hotk=(r.hot_k.clone() if r.hot_k is not None else None),
                mcnt=r.miss_cnt.clone(), fcnt=r.fetch_cnt.clone())


def _drive(sim, fused: bool, budget=0.10, steps=4, seed=17):
    torch.manual_seed(seed)
    q = torch.randn(sim.R, sim.n_kv * sim.G, sim.d, device=sim.dev)
    with _env(LOCKS_TIER_FUSED="1" if fused else "0"):
        sim.prefill()
        for _ in range(steps):
            sim.decode_advance()
            scores = {l: sim.layer_scores(l, q)[0] for l in range(sim.L)}
            sel = mkit.ref_static_select(scores, sim.sl, sim.page, budget,
                                         1, 1, sim.MP)
            for l in range(sim.L):
                sim.tier.step(l, sel[l].page_table, sel[l].page_cnt,
                              sim.bt, sim.sl_t, sim.R)
    torch.cuda.synchronize()
    return _tier_state(sim)


def test_tier_k5_union_serves_mirror_bytes(require_gpu, locks_importable):
    """P4 replacement of the fused-vs-unfused STATE-equality gate (the fused
    plan kernel was DELETED with the K5 rewrite; LOCKS_KERNEL_REDESIGN.md 4.5).

    The K5 control plane (atomic CLOCK claims + async copy-engine promote)
    makes the residency TRAJECTORY intentionally nondeterministic (which slot
    a miss lands in depends on atomic arrival order and transfer fencing) --
    residency is a performance artifact, bitwise-free by construction. The
    contract the decode consumes is the BYTE one: for every COMPLETE written
    page, the 3-way union (hot | staged | pinned) serves the mirror's exact
    bytes, and the maps satisfy I2/I3 (+ the in-flight owner extension).
    That is what this gate checks after a multi-step K5 drive."""
    sim = mkit.TierSim([1200, 700], 6, L=2, hot_slots=96, chunk=512,
                       offload_k=True, seed=2)
    _drive(sim, fused=False)          # env knob is dead; drives the K5 path
    res, stg, tier = sim.tier.residency, sim.tier.staging, sim.tier
    res.assert_maps_inverse()
    stg.assert_free_partition()
    page = sim.page
    for r in range(sim.R):
        npg_complete = sim.sl[r] // page
        for p in range(npg_complete):
            blk = int(sim.bt[r, p])
            for l in range(sim.L):
                for kv in range(sim.n_kv):
                    expect = sim.cache[l][blk, 1, :, kv, :]      # mirror V
                    slot = int(res.page2slot[l, kv, blk])
                    vb = int(stg.vbo[blk])
                    if slot >= 0 and int(res.owner[l, kv, slot]) == 0:
                        actual = res.hot[l, kv, slot]
                    elif vb >= 0:
                        actual = stg.v_pool[l, vb, :, kv, :]
                    elif int(res.pool_valid[l, kv, blk]) == 1:
                        actual = tier.pool.host[l, blk, kv].to(expect.device)
                    else:
                        raise AssertionError(
                            f"I1: complete page r{r} p{p} blk{blk} l{l} kv{kv} "
                            "is neither hot, staged nor flushed")
                    assert torch.equal(actual, expect), \
                        f"union bytes != mirror at r{r} p{p} blk{blk} l{l} kv{kv}"
