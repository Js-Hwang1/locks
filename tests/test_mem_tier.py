"""MEM tiered decode gates (locks.tier.mem_dynamic_decode), STATIC selection.

What is being proven, cheapest first:

  * the mem tiered decode (gather + V_SRC==1/K_SRC==1 3-way load) is BITWISE
    equal to the resident decode given the SAME selection -- across the
    per-unit counts a static top-b produces, multi-step lifecycle (chunked
    prefill -> decode), matched-mns batches (1/2/4), forced eviction (pinned
    zero-copy fallback), mem-kv AND mem-v, kernel AND copy-engine DMA
    transports;
  * the tier invariants I1-I4 hold every step;
  * the whole per-layer gather+decode pipeline is CUDA-graph capturable and
    replays bitwise-correctly.

The mem tiered decode is SELECTION-AGNOSTIC (it consumes only st.page_table /
st.page_cnt), so these gates drive it over the static per-unit top-b counts --
the only budget path after the dynamic-budget mode was retired (a paper
negative: ~0 task headroom over static; see task #44).

All gates are kernel-level (synthetic paged KV or the real-K dump), no vLLM
engine -- they run under ``-m kernels``.
"""
from __future__ import annotations

import importlib.util as _ilu
import sys as _sys
from pathlib import Path as _P

import pytest

torch = pytest.importorskip("torch")


def _sib(name):
    key = "locks_tests_" + name
    if key not in _sys.modules:
        spec = _ilu.spec_from_file_location(
            key, _P(__file__).with_name(name + ".py"))
        mod = _ilu.module_from_spec(spec)
        _sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return _sys.modules[key]


kit = _sib("_kit")
mkit = _sib("_kit_mem")

pytestmark = pytest.mark.kernels

REPO = _P(__file__).resolve().parents[1]
REAL_DUMP = REPO / "tmp_qkstage" / "qkdump_sharp.pt"

DENSE_TOL = 5e-2          # split-K online-softmax vs fp32 dense (same as fast)


# --------------------------------------------------------------------------- #
# helpers                                                                      #
# --------------------------------------------------------------------------- #
def _rand_scores(layers, R, n_kv, MP, seq_lens, page, *, seed=0, temp=3.0):
    """Engineered per-unit page scores with strong skew (so the static top-b
    picks GENUINELY DIFFERENT page sets per unit): iid gaussians @ ``temp``."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    out = {}
    for l in layers:
        s = torch.randn(R, n_kv, MP, generator=g, device="cuda") * temp
        for r, sl in enumerate(seq_lens):
            npg = (sl + page - 1) // page
            s[r, :, npg:] = float("-inf")
        out[l] = s
    return out


def _make_sim_state(sim):
    st = kit.make_decode_state(sim.R, sim.n_kv, sim.G, sim.d, sim.MP)
    return st


def _layer_compare(sim, st, sel, l, q, fetch, impl="ptrsel"):
    """Run mem tiered decode vs resident decode on the SAME selection; return
    (out_mem, out_res)."""
    from locks.attention import ResidentVSource, sparse_paged_decode_batched
    from locks.tier import mem_dynamic_decode
    st.page_table.copy_(sel[l].page_table)
    st.page_cnt.copy_(sel[l].page_cnt)
    H = sim.n_kv * sim.G
    out_mem = torch.zeros(sim.R, H, sim.d, device=sim.dev,
                          dtype=torch.bfloat16)
    out_res = torch.zeros_like(out_mem)
    mem_dynamic_decode(q, sim.cache[l], sim.bt, sim.sl_t, st, out_mem,
                       sim.tier, l, scale=sim.scale, fetch=fetch, impl=impl)
    sparse_paged_decode_batched(q, sim.cache[l], sim.bt, sim.sl_t, st,
                                out_res, ResidentVSource(sim.cache[l]),
                                scale=sim.scale)
    return out_mem, out_res


def _decode_steps_bitwise(sim, budget, n_steps, fetch, *, sel_seed=0,
                          check_invariants=True):
    """Drive ``n_steps`` decode steps; per (step, layer): static top-b
    selection (skewed scores -> varied per-unit page sets), mem decode vs
    resident decode BITWISE. Alternates the two tiered decode impls (ptrsel /
    shared V_SRC seam) so BOTH stay gated."""
    layers = list(range(sim.L))
    H = sim.n_kv * sim.G
    st = _make_sim_state(sim)
    for step in range(n_steps):
        sim.decode_advance()
        scores = _rand_scores(layers, sim.R, sim.n_kv, sim.MP, sim.sl,
                              sim.page, seed=sel_seed + step)
        sel = mkit.ref_static_select(scores, sim.sl, sim.page, budget, 1, 1,
                                     sim.MP)
        q = torch.randn(sim.R, H, sim.d, device=sim.dev,
                        dtype=torch.bfloat16) * 0.5
        impl = "ptrsel" if step % 2 == 0 else "shared"
        for l in layers:
            out_mem, out_res = _layer_compare(sim, st, sel, l, q, fetch,
                                              impl=impl)
            assert torch.equal(out_mem, out_res), (
                f"mem decode != resident decode BITWISE at step {step} layer "
                f"{l} impl={impl} (max|d|="
                f"{(out_mem.float() - out_res.float()).abs().max():.3e})")
        if check_invariants:
            sim.assert_invariants()


# --------------------------------------------------------------------------- #
# bitwise mem-vs-resident through the full tier lifecycle                      #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("offload_k", [True, False], ids=["memkv", "memv"])
def test_mem_tier_bitwise_vs_resident(require_gpu, locks_importable,
                                      offload_k):
    """Chunked prefill -> 6 decode steps; per (step, layer) the mem tiered
    decode over the static per-unit counts == resident decode BITWISE; I1-I4
    hold every step."""
    sim = mkit.TierSim([1500, 730], 8, L=2, hot_slots=192, chunk=512,
                       offload_k=offload_k, seed=0)
    sim.prefill()
    _decode_steps_bitwise(sim, 0.10, 6, "kernel")


@pytest.mark.parametrize("offload_k", [True, False], ids=["memkv", "memv"])
def test_mem_tier_cuda_decode_bitwise_vs_resident_cuda(require_gpu,
                                                       locks_importable,
                                                       offload_k):
    """The hand-CUDA decode's V_SRC==1 tiered arm (FINAL-OPT: per-page
    ptr-select hot | staged | pinned, int16 pure-bit addressing) is BITWISE
    equal to the RESIDENT hand-CUDA decode at matched dispatch -- same kernel
    math, tier-identical bytes -- through the multi-step lifecycle, mem-kv and
    mem-v, forced eviction included (small hot buffer -> pinned fallback)."""
    from locks.attention import ResidentVSource
    from locks.attention.decode_cuda import sparse_paged_decode_batched_cuda
    from locks.tier import mem_dynamic_decode
    sim = mkit.TierSim([1500, 730], 8, L=2, hot_slots=96, chunk=512,
                       offload_k=offload_k, seed=3)
    sim.prefill()
    layers = list(range(sim.L))
    H = sim.n_kv * sim.G
    st = _make_sim_state(sim)
    st.D = sim.d
    for step in range(4):
        sim.decode_advance()
        scores = _rand_scores(layers, sim.R, sim.n_kv, sim.MP, sim.sl,
                              sim.page, seed=900 + step)
        sel = mkit.ref_static_select(scores, sim.sl, sim.page, 0.15, 1, 1,
                                     sim.MP)
        q = torch.randn(sim.R, H, sim.d, device=sim.dev,
                        dtype=torch.bfloat16) * 0.5
        for l in layers:
            st.page_table.copy_(sel[l].page_table)
            st.page_cnt.copy_(sel[l].page_cnt)
            out_mem = torch.zeros(sim.R, H, sim.d, device=sim.dev,
                                  dtype=torch.bfloat16)
            out_res = torch.zeros_like(out_mem)
            mem_dynamic_decode(q, sim.cache[l], sim.bt, sim.sl_t, st, out_mem,
                               sim.tier, l, scale=sim.scale, fetch="kernel",
                               impl="cuda")
            sparse_paged_decode_batched_cuda(
                q, sim.cache[l], sim.bt, sim.sl_t, st, out_res,
                ResidentVSource(sim.cache[l]), scale=sim.scale)
            assert torch.equal(out_mem, out_res), (
                f"CUDA tiered decode != CUDA resident decode BITWISE at step "
                f"{step} layer {l} (max|d|="
                f"{(out_mem.float() - out_res.float()).abs().max():.3e})")
        sim.assert_invariants()


@pytest.mark.parametrize("mns", [1, 2, 4])
def test_mem_tier_matched_mns(require_gpu, locks_importable, mns):
    """Matched-mns strict gate (the scratch_dram_repro pattern at module
    level): at the SAME batch size, the tier-served decode must be BITWISE
    equal to the resident decode -- the V (and K) source is the only
    variable. mns in {1,2,4}."""
    seqs = [1200 + 173 * i for i in range(mns)]
    sim = mkit.TierSim(seqs, 8, L=2, hot_slots=256, chunk=512,
                       offload_k=True, seed=42 + mns)
    sim.prefill()
    _decode_steps_bitwise(sim, 0.10, 6, "kernel", sel_seed=100 + mns)


def test_mem_tier_dma_transport(require_gpu, locks_importable):
    """The copy-engine DMA transport (cudaMemcpy2DAsync coalesced runs +
    kernel for staged) delivers byte-identical pages -> decode BITWISE equal
    to resident."""
    sim = mkit.TierSim([1500, 900], 8, L=2, hot_slots=192, chunk=512,
                       offload_k=True, seed=5)
    sim.prefill()
    _decode_steps_bitwise(sim, 0.10, 4, "dma", sel_seed=50)


def test_mem_tier_eviction_pinned_path(require_gpu, locks_importable):
    """hot_slots far below the working set -> forced exact-LRU eviction and
    pinned zero-copy reads inside the decode (use_pin arm); still BITWISE."""
    sim = mkit.TierSim([2100], 8, L=2, hot_slots=24, chunk=512,
                       offload_k=True, seed=9)
    sim.prefill()
    _decode_steps_bitwise(sim, 0.20, 6, "kernel", sel_seed=77)
    # the gate is only meaningful if the hot buffer was used AND overflowed
    # into the pinned-decode fallback (selection >> hot_slots per unit).
    s2p = sim.tier.residency.slot2page
    assert int((s2p >= 0).sum()) > 0, "hot buffer never used"
    assert int(sim.tier.residency.overflow.item()) == 1, (
        "hot_slots=24 with ~26 selected pages/unit should overflow the "
        "victim search (the pinned-decode fallback must have been exercised)")
    assert int(sim.tier.staging.overflow.item()) == 0, "I1 valloc underflow"


def test_mem_tier_vs_restricted_dense(require_gpu, locks_importable):
    """The mem tiered decode == fp32 dense attention RESTRICTED to exactly the
    selected pages (attends exactly the static-selected sets)."""
    sim = mkit.TierSim([1100, 640], 4, L=2, hot_slots=192, chunk=512,
                       offload_k=True, seed=3)
    sim.prefill()
    sim.decode_advance()
    layers = list(range(sim.L))
    H = sim.n_kv * sim.G
    st = _make_sim_state(sim)
    scores = _rand_scores(layers, sim.R, sim.n_kv, sim.MP, sim.sl, sim.page,
                          seed=13)
    sel = mkit.ref_static_select(scores, sim.sl, sim.page, 0.10, 1, 1, sim.MP)
    q = torch.randn(sim.R, H, sim.d, device=sim.dev,
                    dtype=torch.bfloat16) * 0.5
    for l in layers:
        out_mem, _ = _layer_compare(sim, st, sel, l, q, "kernel")
        for r in range(sim.R):
            sl_r = sim.sl[r]
            npg = (sl_r + sim.page - 1) // sim.page
            keep = mkit.selection_sets(sel[l], r, sim.n_kv)
            Kr = sim.K_full[r, l, :, :npg * sim.page]
            Vr = sim.V_full[r, l, :, :npg * sim.page]
            ref = kit.dense_ref(q[r].view(sim.n_kv, sim.G, sim.d), Kr, Vr,
                                sim.scale, sl_r, keep, sim.page)
            err = (out_mem[r].float() - ref.reshape(H, sim.d)).abs().max()
            assert err < DENSE_TOL, (
                f"layer {l} req {r}: mem decode vs restricted dense "
                f"max|d|={err:.3e}")


def test_mem_tier_padded_rows(require_gpu, locks_importable):
    """Rows beyond n_req (padded uniform-decode batches) stay untouched:
    page_cnt==0 rows decode to zeros and no state is clobbered."""
    sim = mkit.TierSim([900, 500], 4, L=1, hot_slots=128, chunk=512,
                       offload_k=True, seed=21)
    sim.prefill()
    sim.decode_advance()
    st = _make_sim_state(sim)
    scores = _rand_scores([0], sim.R, sim.n_kv, sim.MP, sim.sl, sim.page,
                          seed=2)
    sel = mkit.ref_static_select(scores, sim.sl, sim.page, 0.10, 1, 1, sim.MP)
    # emulate a padded batch: zero the second row's counts
    sel[0].page_cnt[1].zero_()
    sel[0].page_table[1].fill_(-1)
    q = torch.randn(sim.R, sim.n_kv * sim.G, sim.d, device=sim.dev,
                    dtype=torch.bfloat16)
    out_mem, out_res = _layer_compare(sim, st, sel, 0, q, "kernel")
    assert torch.equal(out_mem, out_res)
    assert torch.equal(out_mem[1], torch.zeros_like(out_mem[1])), \
        "empty selection must decode to zeros"


# --------------------------------------------------------------------------- #
# CUDA-graph capture/replay of the gather+decode pipeline                      #
# --------------------------------------------------------------------------- #
def test_mem_tier_graph_capture(require_gpu, locks_importable):
    """The per-layer (gather_plan + fetch-kernel + tiered decode + merge)
    pipeline captures into a CUDA graph and replays bitwise-equal to the
    resident decode across steps (selection refreshed OUTSIDE the graph into
    the persistent st buffers, like the real builder)."""
    from locks.attention import ResidentVSource, sparse_paged_decode_batched
    from locks.tier import mem_dynamic_decode
    sim = mkit.TierSim([1300, 800], 10, L=2, hot_slots=192, chunk=512,
                       offload_k=True, seed=17)
    sim.prefill()
    st = _make_sim_state(sim)
    H = sim.n_kv * sim.G
    q_buf = torch.zeros(sim.R, H, sim.d, device=sim.dev, dtype=torch.bfloat16)
    out_buf = torch.zeros(sim.R, H, sim.d, device=sim.dev,
                          dtype=torch.bfloat16)
    layers = list(range(sim.L))

    def _select(step_seed):
        scores = _rand_scores(layers, sim.R, sim.n_kv, sim.MP, sim.sl,
                              sim.page, seed=step_seed)
        return mkit.ref_static_select(scores, sim.sl, sim.page, 0.10, 1, 1,
                                      sim.MP)

    # ---- warmup steps (compile all kernels, warm the hot cache) ----------- #
    for w in range(2):
        sim.decode_advance()
        sel = _select(w)
        q_buf.normal_()
        for l in layers:
            st.page_table.copy_(sel[l].page_table)
            st.page_cnt.copy_(sel[l].page_cnt)
            mem_dynamic_decode(q_buf, sim.cache[l], sim.bt, sim.sl_t, st,
                               out_buf, sim.tier, l, scale=sim.scale,
                               fetch="kernel")
    # sl_t address must be persistent across replays: keep ONE tensor
    sl_buf = sim.sl_t.clone()

    # ONE graph PER LAYER (the real pipeline refreshes st tables between
    # layers, outside the graph -- like the builder refreshes selection state).
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for l in layers:
            mem_dynamic_decode(q_buf, sim.cache[l], sim.bt, sl_buf, st,
                               out_buf, sim.tier, l, scale=sim.scale,
                               fetch="kernel")
    torch.cuda.current_stream().wait_stream(side)
    graphs = []
    for l in layers:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            mem_dynamic_decode(q_buf, sim.cache[l], sim.bt, sl_buf, st,
                               out_buf, sim.tier, l, scale=sim.scale,
                               fetch="kernel")
        graphs.append(g)

    for step in range(3):
        sim.decode_advance()
        sl_buf.copy_(sim.sl_t)
        sel = _select(100 + step)
        q_buf.normal_()
        for l in layers:
            st.page_table.copy_(sel[l].page_table)
            st.page_cnt.copy_(sel[l].page_cnt)
            graphs[l].replay()
            torch.cuda.synchronize()
            out_ref = torch.zeros_like(out_buf)
            sparse_paged_decode_batched(
                q_buf, sim.cache[l], sim.bt, sl_buf, st, out_ref,
                ResidentVSource(sim.cache[l]), scale=sim.scale)
            assert torch.equal(out_buf, out_ref), (
                f"graph replay != resident at step {step} layer {l}")


# --------------------------------------------------------------------------- #
# K7 (sec 22c): bs=1 PLAN protocol -- thin classify + deferred assignment      #
# --------------------------------------------------------------------------- #
def _force_v7(monkeypatch, on: bool):
    """_K5_V7 is read at module import; tests flip the module attribute."""
    import locks.tier.k5 as k5mod
    monkeypatch.setattr(k5mod, "_K5_V7", bool(on))
    monkeypatch.setenv("LOCKS_TIER_SIDE", "1")


def test_mem_tier_k7_side_bs1_bitwise(require_gpu, locks_importable,
                                      monkeypatch):
    """K7 live gate: single request, SIDE/PLAN schedule, _k5c + per-step
    assign active (no _k5b launches). Mem decode BITWISE equal to resident
    every (step, layer); I1-I4 + R1-R6 hold every step."""
    _force_v7(monkeypatch, True)
    sim = mkit.TierSim([2100], 8, L=2, hot_slots=192, chunk=512,
                       offload_k=True, seed=31)
    sim.prefill()
    _decode_steps_bitwise(sim, 0.10, 6, "kernel", sel_seed=55)


def test_mem_tier_k7_giveup_overflow_latch(require_gpu, locks_importable,
                                           monkeypatch):
    """K7 thrash gate (the eviction test's contract under the new protocol):
    hot_slots far below the working set forces assign GIVE-UPS (bounded
    one-lap ticket draw) -> pages stay pinned-in-place, still BITWISE, and
    the overflow latch fires exactly like the legacy probe exhaustion."""
    _force_v7(monkeypatch, True)
    sim = mkit.TierSim([2100], 8, L=2, hot_slots=24, chunk=512,
                       offload_k=True, seed=9)
    sim.prefill()
    _decode_steps_bitwise(sim, 0.20, 6, "kernel", sel_seed=77)
    s2p = sim.tier.residency.slot2page
    assert int((s2p >= 0).sum()) > 0, "hot buffer never used"
    assert int(sim.tier.residency.overflow.item()) == 1, (
        "hot_slots=24 with ~26 selected pages/unit must trip the assign "
        "give-up latch (pinned-decode fallback exercised)")
    assert int(sim.tier.staging.overflow.item()) == 0, "I1 valloc underflow"


# --------------------------------------------------------------------------- #
# K7B (bs>1 campaign phase 2): the K7 protocol at n_req > 1                    #
# --------------------------------------------------------------------------- #
class _KernelSpy:
    """Launch counter shim for a Triton JITFunction module global (the K8
    'path spy' precedent): k5_step resolves ``_k5b_kernel``/``_k5c_kernel``
    at call time, so monkeypatching the module attribute counts launches."""

    def __init__(self, real):
        self._real = real
        self.calls = 0

    def __getitem__(self, grid):
        self.calls += 1
        return self._real[grid]


def _force_v7b(monkeypatch, on: bool):
    """K7 forced ON (side/plan schedule) + the K7B batch extension flag."""
    import locks.tier.k5 as k5mod
    _force_v7(monkeypatch, True)
    monkeypatch.setattr(k5mod, "_K5_V7B", bool(on))
    b = _KernelSpy(k5mod._k5b_kernel)
    c = _KernelSpy(k5mod._k5c_kernel)
    monkeypatch.setattr(k5mod, "_k5b_kernel", b)
    monkeypatch.setattr(k5mod, "_k5c_kernel", c)
    return b, c


@pytest.mark.parametrize("mns", [2, 4])
@pytest.mark.parametrize("v7b", [True, False], ids=["k7b", "legacy"])
def test_mem_tier_k7b_side_batch_bitwise(require_gpu, locks_importable,
                                         monkeypatch, mns, v7b):
    """K7B live gate at batch: mns requests under the SIDE/PLAN schedule.
    v7b=True routes every layer through _k5c (thin classify, direct mailbox
    append; _k5b NEVER launches -- spy-verified) with the per-step
    _k5_assign covering all sequences at the next prologue; v7b=False is
    the legacy k5a+k5b batch protocol under the same schedule (the phase-1
    ctl arm).  Both must stay BITWISE equal to the resident decode at every
    (step, layer) and hold I1-I4 + R1-R6 each step; the hot pipeline must
    actually install pages (classify -> assign -> transport -> promote)."""
    spy_b, spy_c = _force_v7b(monkeypatch, v7b)
    seqs = [1400 + 211 * i for i in range(mns)]
    sim = mkit.TierSim(seqs, 8, L=2, hot_slots=256, chunk=512,
                       offload_k=True, seed=60 + mns)
    sim.prefill()
    _decode_steps_bitwise(sim, 0.10, 6, "kernel", sel_seed=200 + mns)
    if v7b:
        assert spy_b.calls == 0, \
            f"_k5b launched {spy_b.calls}x under K7B (batch gate not taken)"
        assert spy_c.calls > 0, "_k5c never launched under K7B at batch"
    else:
        assert spy_b.calls > 0, "legacy ctl arm must launch _k5b at batch"
        assert spy_c.calls == 0, "_k5c must not launch with V7B off at batch"
    s2p = sim.tier.residency.slot2page
    assert int((s2p >= 0).sum()) > 0, (
        "hot buffer never installed a page at batch -- the "
        "classify->assign->transport->promote pipeline is dead")


def test_mem_tier_k7b_giveup_overflow_latch_batch(require_gpu,
                                                  locks_importable,
                                                  monkeypatch):
    """K7B thrash gate at batch (the bs=1 give-up test's contract at
    n_req=2): hot_slots far below the batch working set forces assign
    GIVE-UPS -> pages stay pinned-in-place, still BITWISE, latch fires."""
    spy_b, spy_c = _force_v7b(monkeypatch, True)
    sim = mkit.TierSim([2100, 1700], 8, L=2, hot_slots=24, chunk=512,
                       offload_k=True, seed=9)
    sim.prefill()
    _decode_steps_bitwise(sim, 0.20, 6, "kernel", sel_seed=88)
    assert spy_b.calls == 0
    s2p = sim.tier.residency.slot2page
    assert int((s2p >= 0).sum()) > 0, "hot buffer never used"
    assert int(sim.tier.residency.overflow.item()) == 1, (
        "hot_slots=24 with 2 requests' working sets must trip the assign "
        "give-up latch (pinned-decode fallback exercised)")
    assert int(sim.tier.staging.overflow.item()) == 0, "I1 valloc underflow"


def _fresh_checker_res(dev="cuda"):
    """Small synthetic Residency for checker-injection tests (no engine)."""
    from locks.tier.residency import Residency
    return Residency(num_layers=1, num_blocks=64, n_kv=2, hot_slots=8,
                     page=16, d=32, max_reqs=1, max_pages=8,
                     dtype=torch.bfloat16, device=dev)


def test_k5_checker_injections(require_gpu, locks_importable):
    """N1-N10 (HERO_PLAN sec 20 + sec 22c change 3): every injected
    corruption class RAISES; the R4 exemption and the R6 gen-guard fire ONLY
    in their gated configurations (the non-weakening proof)."""
    res = _fresh_checker_res()
    l, kv = 0, 0

    def clean():
        res.page2slot.fill_(-1)
        res.slot2page.fill_(-1)
        res.owner.zero_()
        res.gen.zero_()

    def raises(pend=None, inc=None):
        with pytest.raises(AssertionError):
            res.assert_maps_inverse(pending_evict=pend, pending_incoming=inc)

    def passes(pend=None, inc=None):
        res.assert_maps_inverse(pending_evict=pend, pending_incoming=inc)

    # baseline: settled consistent state passes
    clean()
    res.slot2page[l, kv, 0] = 7
    res.page2slot[l, kv, 7] = 0
    passes()

    # N1 (R2): two settled slots hold the same page
    clean()
    res.slot2page[l, kv, 0] = 5
    res.slot2page[l, kv, 1] = 5
    res.page2slot[l, kv, 5] = 0
    raises()

    # N2 (R3): page advertised at a slot that records a different page
    clean()
    res.slot2page[l, kv, 0] = 7
    res.page2slot[l, kv, 7] = 0
    res.page2slot[l, kv, 9] = 0          # 9 claims slot 0, slot holds 7
    raises()

    # N3 (R1): settled page maps elsewhere
    clean()
    res.slot2page[l, kv, 0] = 7
    res.page2slot[l, kv, 7] = 3
    raises()

    # N4 (R4): claimed slot's page resident elsewhere
    clean()
    res.owner[l, kv, 2] = 1
    res.slot2page[l, kv, 2] = 7
    res.slot2page[l, kv, 3] = 7          # also settled at 3 (owner-free)
    res.page2slot[l, kv, 7] = 3
    raises()

    # N5 (R5): incoming page of a queued (assigned) evict is advertised
    clean()
    res.slot2page[l, kv, 0] = 9
    res.page2slot[l, kv, 9] = 0
    res.owner[l, kv, 4] = 1
    raises(pend={(l, kv, 4): (9, 0)}, inc=[(l, kv, 9)])

    # N6 (R4): genuine PLAN transient WITHOUT its queued evict record
    clean()
    res.owner[l, kv, 5] = 1
    res.slot2page[l, kv, 5] = 11
    res.page2slot[l, kv, 11] = 5         # old page legitimately resident
    raises(pend={}, inc=[])
    # N7: same transient under the LEGACY schedule (pending_evict=None)
    raises()
    # N6-positive (non-weakening): WITH the matching assigned record + the
    # incoming page PENDING + owner held + current gen -> the ONLY pass.
    res.page2slot[l, kv, 20] = -2        # incoming page is PENDING
    passes(pend={(l, kv, 5): (20, 0)}, inc=[(l, kv, 20)])

    # N8 (R5): in-flight page advertised at its own destination
    clean()
    res.owner[l, kv, 6] = 1
    res.page2slot[l, kv, 13] = 6
    res.slot2page[l, kv, 6] = 13
    raises(pend={(l, kv, 6): (13, 0)}, inc=[(l, kv, 13)])

    # N9 (R6): assigned, CURRENT-generation row whose owner claim is FREE
    clean()
    res.page2slot[l, kv, 15] = -2
    raises(pend={(l, kv, 3): (15, 0)}, inc=[(l, kv, 15)])
    # gen-stale variant (invalidate superseded the transfer): owner may be
    # legitimately free -> must PASS (the R6 gate's negative side)
    res.gen[15] = 1                      # entry gen 0 != current 1
    passes(pend={(l, kv, 3): (15, 0)}, inc=[(l, kv, 15)])

    # N10 (R5 over RAW-MAIL rows -- K7's unassigned entries): a queued row
    # with NO slot whose page got advertised must still raise.
    clean()
    res.slot2page[l, kv, 1] = 17
    res.page2slot[l, kv, 17] = 1
    raises(pend={}, inc=[(l, kv, 17)])


# --------------------------------------------------------------------------- #
# real Llama-3.1-8B K (the realism gate)                                       #
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not REAL_DUMP.exists(), reason="qkdump_sharp.pt missing")
def test_mem_tier_real_llama_k(require_gpu, locks_importable):
    """Real Llama-3.1-8B RULER K (28K ctx) + real decode queries: chunked
    prefill through the tier, static selection from the REAL masses, mem decode
    BITWISE equal to resident every step."""
    d0 = torch.load(REAL_DUMP, map_location="cpu", weights_only=False)
    layers_avail = sorted(d0["k"].keys())
    use_layers = layers_avail[:3]                       # bound VRAM
    T0 = int(d0["meta"]["T0"])
    n_dec = 6
    T_need = T0 + n_dec + 1
    K = torch.stack([d0["k"][l][:, :T_need].to(torch.bfloat16)
                     for l in use_layers])              # (L, n_kv, T, d)
    n_kv, d = K.shape[1], K.shape[-1]
    K_full = K.unsqueeze(0)                             # (1, L, n_kv, T, d)
    sim = mkit.TierSim([T0], n_dec + 1, L=len(use_layers), n_kv=n_kv, G=4,
                       d=d, hot_slots=768, chunk=4096, offload_k=True,
                       seed=1234, K_full=K_full, max_pool_gb=64.0)
    sim.prefill()
    st = _make_sim_state(sim)
    budget = 0.10
    for step in range(n_dec):
        sim.decode_advance()
        # real query for this decode step, all q heads (32 = 8kv x G4)
        q = torch.stack([
            d0["q"][l][step].to(torch.bfloat16) for l in use_layers]).to(
                sim.dev)
        scores = {}
        for li, l in enumerate(use_layers):
            s, _ = sim.layer_scores(li, q[li:li + 1])
            scores[li] = s
        sel = mkit.ref_static_select(scores, sim.sl, sim.page, budget, 1, 1,
                                     sim.MP)
        for li in range(len(use_layers)):
            out_mem, out_res = _layer_compare(sim, st, sel, li,
                                              q[li:li + 1], "kernel")
            assert torch.equal(out_mem, out_res), (
                f"real-K bitwise FAILED step {step} layer {use_layers[li]}")
        sim.assert_invariants()
