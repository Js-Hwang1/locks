"""Hand-CUDA tiered decode gates: locks_decode_*<1> (V_SRC==1 / K_SRC==1).

The mem tier serves K/V through the compile-time ``V_SRC==1`` seam
(``decode_cuda.py::tier_page`` -- the per-page 3-way ptr-select hot | staged |
pinned, int16 pure-bit addressing).  These gates exercise that arm across every
kernel entry point (split / split2 / fused) and every source arm, and prove:

  1. BITWISE gate (the absolute one): the CUDA tiered decode (``<1>``) is
     ``torch.equal`` to the CUDA RESIDENT decode (``<0>``) at matched dispatch.
     Same kernel / split / merge; the ONLY difference is where the K/V bytes are
     read from, and the tier guarantees byte-identical bytes, so the outputs
     must be byte-identical (this catches any addressing bug in tier_page).
  2. CROSS-KERNEL reference: the CUDA tiered decode matches the Triton tiered
     reference (``mem_decode_ptrsel`` / ``_mem_decode_split_kernel``) to within
     split-K reassociation (byte-identical at bs1, ~2.4e-4 at bs>1).
  3. SENTINEL guard: a wrong-arch / failed-launch cubin returns NO cuda error
     and leaves the output buffer STALE, so a no-op masquerades as a working
     kernel.  We stamp a sentinel into the output and assert it was overwritten.

All arms of tier_page() are covered: hot-hit (gather warms the hot buffer),
pinned zero-copy (no gather -> flushed pages read from the pinned host pool over
UVA), staged tails, and page_cnt==0 units.  mem-v (k_tier=0) and mem-kv
(k_tier=1).  Kernel-level (synthetic paged KV), runs under ``-m kernels``.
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

SENT = 31337.0             # bf16-representable output sentinel
TRI_TOL = 5e-3             # CUDA tiered vs Triton tiered (split reassociation)


def _state(sim):
    st = kit.make_decode_state(sim.R, sim.n_kv, sim.G, sim.d, sim.MP)
    st.D = sim.d
    return st


def _skew_scores(sim, layers, seed):
    """Strong per-unit skew so the static top-b picks genuinely different page
    sets per (layer, kv-head) unit (variable page_cnt)."""
    g = torch.Generator(device=sim.dev).manual_seed(seed)
    scores = {}
    for l in layers:
        s = torch.randn(sim.R, sim.n_kv, sim.MP, generator=g,
                        device=sim.dev) * 3.0
        for r in range(sim.R):
            npg = (sim.sl[r] + sim.page - 1) // sim.page
            s[r, :, npg:] = float("-inf")
        scores[l] = s
    return scores


def _run_and_gate(sim, st, sel, l, q, *, gather, zero_unit=None):
    """Run CUDA <1> (sentinel-stamped) vs CUDA <0> vs Triton ptrsel; assert."""
    from locks.attention import ResidentVSource
    from locks.attention.decode_cuda import sparse_paged_decode_batched_cuda
    from locks.tier.decode_mem import mem_decode_ptrsel
    n_req = sim.R
    H = sim.n_kv * sim.G
    st.page_table.copy_(sel[l].page_table)
    st.page_cnt.copy_(sel[l].page_cnt)
    if zero_unit is not None:
        r0, kv0 = zero_unit
        st.page_cnt[r0, kv0] = 0
        st.page_table[r0, kv0].fill_(-1)
    if gather:
        sim.tier.step(l, st.page_table, st.page_cnt, sim.bt, sim.sl_t, n_req)

    out1 = torch.full((sim.R, H, sim.d), SENT, device=sim.dev,
                      dtype=torch.bfloat16)
    sparse_paged_decode_batched_cuda(q, sim.cache[l], sim.bt, sim.sl_t, st,
                                     out1, sim.tier.vsource(l), scale=sim.scale)
    # SENTINEL: the kernel must have written the buffer (a dead cubin leaves it).
    assert not torch.equal(out1, torch.full_like(out1, SENT)), (
        f"sentinel NOT overwritten at layer {l}: the tiered decode wrote "
        "nothing (dead/wrong-arch cubin masquerading as a working kernel)")

    out0 = torch.empty_like(out1)
    sparse_paged_decode_batched_cuda(q, sim.cache[l], sim.bt, sim.sl_t, st,
                                     out0, ResidentVSource(sim.cache[l]),
                                     scale=sim.scale)
    # BITWISE: CUDA tiered == CUDA resident (same kernel, tier-identical bytes).
    assert torch.equal(out1, out0), (
        f"CUDA tiered <1> != CUDA resident <0> BITWISE at layer {l} "
        f"(max|d|={(out1.float()-out0.float()).abs().max():.3e})")

    outt = torch.empty_like(out1)
    mem_decode_ptrsel(q, sim.cache[l], sim.bt, sim.sl_t, st, outt, sim.tier, l,
                      scale=sim.scale)
    # CROSS-KERNEL reference: the CUDA tiered arm agrees with the Triton tiered
    # reference to within split-K reassociation.  (Not strict bitwise across
    # kernels: tensor-core mma vs tl.dot, and fused/split2 fold the merge
    # differently.  The STRICT bitwise gate above is vs the resident CUDA
    # decode, which shares the kernel and so must be byte-identical.)
    d = (out1.float() - outt.float()).abs().max().item()
    assert d < TRI_TOL, (
        f"CUDA tiered vs Triton ptrsel max|d|={d:.3e} > {TRI_TOL} at layer {l}")
    return out1


# --------------------------------------------------------------------------- #
# split / split2 / fused x mem-v / mem-kv x n_req in {1, 2, 4}                  #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("offload_k", [False, True], ids=["memv", "memkv"])
# ("split2" param removed 2026-07-21, cleanup Wave 1: LOCKS_CUDA_SPLIT2's
# reader was deleted in P2, so that cell re-tested the plain split path.)
@pytest.mark.parametrize("force", ["split", "fused"])
@pytest.mark.parametrize("seqs", [[1500], [1500, 730],
                                  [1500, 1230, 980, 730]],
                         ids=["bs1", "bs2", "bs4"])
def test_cuda_tiered_bitwise_all_kernels(require_gpu, locks_importable,
                                         offload_k, force, seqs, monkeypatch):
    """Every kernel entry point's tiered arm (locks_decode_split<1>,
    locks_decode_split2<1>, locks_decode_fused<1>) is BITWISE equal to the
    resident CUDA decode and matches the Triton reference, mem-v and mem-kv,
    n_req in {1,2,4}, hot-hit (gather warms the hot buffer)."""
    if force == "split":
        monkeypatch.setenv("LOCKS_CUDA_FUSED", "0")
    elif force == "fused":
        monkeypatch.setenv("LOCKS_CUDA_FUSED", "1")
    sim = mkit.TierSim(seqs, 8, L=2, hot_slots=256, chunk=512,
                       offload_k=offload_k, seed=17 + len(seqs))
    sim.prefill()
    sim.decode_advance()
    st = _state(sim)
    layers = list(range(sim.L))
    sel = mkit.ref_static_select(_skew_scores(sim, layers, 40), sim.sl,
                                 sim.page, 0.15, 1, 1, sim.MP)
    q = torch.randn(sim.R, sim.n_kv * sim.G, sim.d, device=sim.dev,
                    dtype=torch.bfloat16) * 0.5
    for l in layers:
        _run_and_gate(sim, st, sel, l, q, gather=True)


# --------------------------------------------------------------------------- #
# pinned zero-copy fallback (no gather -> flushed pages read from the host pool) #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("offload_k", [False, True], ids=["memv", "memkv"])
def test_cuda_tiered_pinned_fallback_bitwise(require_gpu, locks_importable,
                                             offload_k):
    """No gather: complete flushed pages fall to the PINNED host pool (use_pin,
    UVA zero-copy).  The CUDA tiered arm's pinned read is still BITWISE equal to
    the resident decode (the arm the hot buffer exists to avoid, but which must
    stay correct)."""
    sim = mkit.TierSim([1500, 730], 8, L=2, hot_slots=256, chunk=512,
                       offload_k=offload_k, seed=5)
    sim.prefill()
    sim.decode_advance()
    st = _state(sim)
    sel = mkit.ref_static_select(_skew_scores(sim, [0, 1], 41), sim.sl,
                                 sim.page, 0.15, 1, 1, sim.MP)
    q = torch.randn(sim.R, sim.n_kv * sim.G, sim.d, device=sim.dev,
                    dtype=torch.bfloat16) * 0.5
    for l in range(sim.L):
        # force fully-cold: clear residency so nothing is hot -> use_pin
        sim.tier.residency.page2slot[l].fill_(-1)
        sim.tier.residency.slot2page[l].fill_(-1)
        _run_and_gate(sim, st, sel, l, q, gather=False)


# --------------------------------------------------------------------------- #
# page_cnt == 0 unit through the CUDA tiered path                              #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("offload_k", [False, True], ids=["memv", "memkv"])
def test_cuda_tiered_zero_count_unit(require_gpu, locks_importable, offload_k):
    """A unit with page_cnt==0 (padded / empty selection) decodes to zeros in
    BOTH the tiered and resident CUDA paths, and the rest stays bitwise."""
    sim = mkit.TierSim([1500, 730], 8, L=1, hot_slots=256, chunk=512,
                       offload_k=offload_k, seed=8)
    sim.prefill()
    sim.decode_advance()
    st = _state(sim)
    sel = mkit.ref_static_select(_skew_scores(sim, [0], 42), sim.sl, sim.page,
                                 0.15, 1, 1, sim.MP)
    q = torch.randn(sim.R, sim.n_kv * sim.G, sim.d, device=sim.dev,
                    dtype=torch.bfloat16) * 0.5
    out = _run_and_gate(sim, st, sel, 0, q, gather=True, zero_unit=(1, 3))
    # the zeroed unit's output rows must be exactly zero
    zblock = out[1].view(sim.n_kv, sim.G, sim.d)[3]
    assert torch.equal(zblock, torch.zeros_like(zblock)), \
        "page_cnt==0 unit did not decode to zeros"
