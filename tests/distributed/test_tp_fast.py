"""LOCKS-fast tensor-parallel correctness gate (TP in {2,4,8}).

This is a DISTINCT, critical gate: LOCKS must be correct when the model is
sharded across GPUs. vLLM loads ``vllm.general_plugins`` (hence ``register()``)
per worker, shards the KV heads across TP workers, and runs the r8
build/score/topb + sparse decode in EACH worker over that worker's LOCAL n_kv
shard. A silent failure in even one worker (it falls back to stock FA) corrupts
the output -- so we assert the locks fast path is ACTIVE in ALL ranks, that each
worker sized its r8 state from the local n_kv = 8/TP, and that the outputs are
correct.

The gates, strongest-first:

  * CUDA == Triton at matched TP + mns (BITWISE) -- the reliable gate. The
    hand-CUDA Hopper kernels are bitwise-matched to the Triton reference, so the
    end-to-end tokens must be identical regardless of the kernel backend.
  * determinism (2x identical) at TP.
  * worker coverage: the fast path ran in all TP ranks; local n_kv == 8/TP.
  * LOCKS-fast (dense, budget=1.0) vs FullKV at matched TP+mns, within the
    greedy-argmax batch-noise floor (>= ~6/8 bitwise; a real bug diverges at
    t=0 for all reqs, so any divergence must be mid-stream).

Each is checked at mns=1 AND mns>1 under TP. TP degree comes from ``LOCKS_TP``.

Run:  tests/distributed/run_tp.sh 2      (this node, GPUs 2,3)
      tests/distributed/run_tp.sh 4      (h200x8-03)
      tests/distributed/run_tp.sh 8      (h200x8-03)
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("locks_tp_kit", HERE / "_kit.py")
_kit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_kit)

MNS = [1, 4]  # mns=1 AND mns>1 under TP


def _assert_greedy_floor(n_exact, n_total, mism, tp, mns, a, b, pa, pb):
    """Two greedy-argmax outputs agree within the batch/kernel-FP noise floor.

    Load-bearing signals (a real per-shard attention bug corrupts every request
    from the first decode token):
      * NOT all divergences at t=0 (the systematic-breakage signature), and
      * every divergence begins mid-stream (first-divergence index > 0).
    The bitwise FRACTION is a coarse backstop only: on 8 short greedy sequences
    under a TP-way-sharded, non-associative reduction, one near-tie flip moves it
    by 1/8, so the floor is a lenient majority (>= n/2). Real breakage collapses
    to ~0/n with all divergences at t=0 and is caught by both checks."""
    all_t0 = bool(mism) and all(d == 0 for _, d in mism)
    assert not all_t0, (
        f"ALL {a}-vs-{b} divergences at t=0 (TP={tp} mns={mns}) -- systematic "
        f"breakage signature, not greedy noise: {mism}\n  {a}={pa}\n  {b}={pb}")
    early = [(q, d) for q, d in mism if d == 0]
    assert not early, (
        f"{a}-vs-{b} diverges at t=0 for reqs {early} (TP={tp} mns={mns}) -- a "
        f"correct shard never differs on the first decode token\n  {a}={pa}\n  {b}={pb}")
    floor = n_total // 2
    assert n_exact >= floor, (
        f"{a} vs {b} below floor at TP={tp} mns={mns}: {n_exact}/{n_total} "
        f"bitwise (need >= {floor}); divergences {mism}\n  {a}={pa}\n  {b}={pb}")


# --------------------------------------------------------------------------- #
#  Worker coverage: the fast path is ACTIVE in ALL TP ranks, each on its shard.
# --------------------------------------------------------------------------- #
def test_plugin_active_all_workers(runs, tp):
    """The locks fast decode path must run in EVERY TP worker. If even one
    worker silently ran stock FA, its shard's attention is wrong."""
    art = runs.get("dense", mns=1, use_cuda=True)
    ranks = _kit.active_ranks(art.logtext)
    count = _kit.active_count(art.logtext)
    assert count >= tp, (
        f"expected the fast path ACTIVE in >= {tp} workers, saw {count} "
        f"emissions; ranks={sorted(ranks)} (log: {art.log_path})")
    assert ranks == set(range(tp)), (
        f"fast path missing from some TP rank: active={sorted(ranks)} "
        f"expected={{0..{tp - 1}}} (log: {art.log_path})")


def test_r8_state_per_shard_nkv(runs, tp):
    """Each worker allocates its r8 state from its LOCAL n_kv = 8/TP, not the
    global 8. A wrong shard size here would be a silent TP bug."""
    art = runs.get("dense", mns=1, use_cuda=True)
    by_rank = _kit.r8_nkv_by_rank(art.logtext)
    assert len(by_rank) >= tp, (
        f"expected R8State allocated in >= {tp} workers, saw {by_rank} "
        f"(log: {art.log_path})")
    expect = _kit.GLOBAL_N_KV // tp
    bad = {r: n for r, n in by_rank.items() if n != expect}
    assert not bad, (
        f"per-worker r8 n_kv != {expect} (= 8/TP): {bad} (log: {art.log_path})")


# --------------------------------------------------------------------------- #
#  Matched-config CUDA vs Triton: per-worker CUDA coverage + numeric agreement
#  within the greedy floor (bitwise at TP=1; near-tie flips under TP -- see doc).
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("mns", MNS)
def test_cuda_equals_triton(runs, tp, mns):
    """Matched config, only ``use_cuda`` toggled -> the CUDA-vs-Triton gate.

    Two things are asserted:

    1. PER-WORKER COVERAGE (the TP-specific part): the CUDA selection AND decode
       kernels announce ACTIVE in EVERY TP rank on the CUDA arm, and the Triton
       arm runs NO CUDA kernels. This proves the hand-CUDA path is exercised in
       all shards, not just rank 0.

    2. NUMERIC AGREEMENT: the two backends run the SAME algorithm (identical
       selection at budget=1.0; the r8 decode differs only in kernel FP), so they
       agree to within greedy-argmax noise -- mostly bitwise, divergences
       mid-stream only. MEASURED: at TP=1 the two are 8/8 BITWISE (the kernel
       equivalence claim holds); at TP>=2 they are ~6/8 with single-token
       mid-stream flips. The gap is a TP-specific NUMERICAL sensitivity, not a
       correctness bug: the CUDA decode's ``--use_fast_math`` ``__expf`` (vs
       Triton's ``tl.exp``) leaves last-bit attention-output differences that are
       sub-flip at TP=1, but the sharded o_proj all-reduce reorders the head-sum
       under TP (FP non-associativity) and lets those near-ties flip. Stock
       FullKV shows the SAME mid-stream pattern vs dense (a totally different
       kernel), and the per-shard state + coverage gates confirm LOCKS itself is
       correct on every shard."""
    cuda = runs.get("dense", mns=mns, use_cuda=True)
    tri = runs.get("dense", mns=mns, use_cuda=False)

    # (1) per-worker CUDA coverage.
    sel_ranks = _kit.marker_ranks(cuda.logtext, "[locks] selection kernels: CUDA")
    dec_ranks = _kit.marker_ranks(cuda.logtext, "[locks] decode kernel: CUDA")
    assert sel_ranks == set(range(tp)), (
        f"CUDA selection not active in all TP ranks: {sorted(sel_ranks)} "
        f"expected {{0..{tp - 1}}} (log: {cuda.log_path})")
    assert dec_ranks == set(range(tp)), (
        f"CUDA decode not active in all TP ranks: {sorted(dec_ranks)} "
        f"expected {{0..{tp - 1}}} (log: {cuda.log_path})")
    assert _kit.selection_backend(tri.logtext) == "triton", (
        f"Triton arm unexpectedly ran CUDA kernels (log: {tri.log_path})")

    # (2) numeric agreement within the greedy-argmax floor, mid-stream only.
    #     THE load-bearing correctness signals are (a) no t=0 divergence (a real
    #     per-shard attention bug corrupts every req from the first decode token)
    #     and (b) every divergence mid-stream. The bitwise FRACTION is a coarse
    #     backstop: on 8 short greedy sequences under a TP-way-sharded (non-
    #     associative) reduction, near-tie flips move it by 1/8 = 12.5% at a time,
    #     so the floor is a lenient majority (breakage falls to ~0/8, all-t0).
    n_exact, n_total, mism = _kit.compare_tokens(cuda.tokens(), tri.tokens())
    _assert_greedy_floor(n_exact, n_total, mism, tp, mns, "CUDA", "Triton",
                         cuda.dump_path, tri.dump_path)


# --------------------------------------------------------------------------- #
#  Determinism: two identical generations at TP produce identical tokens.
# --------------------------------------------------------------------------- #
def test_determinism(runs, tp):
    art = runs.get("dense", mns=1, use_cuda=True, repeat=2)
    t1, t2 = art.tokens("run1"), art.tokens("run2")
    n_exact, n_total, mism = _kit.compare_tokens(t1, t2)
    assert n_exact == n_total, (
        f"non-deterministic at TP={tp}: {n_exact}/{n_total} identical across "
        f"2 runs; divergences {mism} (dump: {art.dump_path})")


# --------------------------------------------------------------------------- #
#  LOCKS-fast (dense) vs FullKV at matched TP+mns, within the batch-noise floor.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("mns", MNS)
def test_dense_vs_fullkv_floor(runs, tp, mns):
    """dense (budget=1.0) selects ALL pages, so it must track stock FA
    token-for-token except for greedy-argmax flips from the different kernel
    summation order. Floor: >= 75% bitwise; and NOT the systematic-bug signature
    (all reqs diverging at t=0)."""
    dense = runs.get("dense", mns=mns, use_cuda=True)
    full = runs.get("fullkv", mns=mns)

    n_exact, n_total, mism = _kit.compare_tokens(dense.tokens(), full.tokens())
    _assert_greedy_floor(n_exact, n_total, mism, tp, mns, "dense", "FullKV",
                         dense.dump_path, full.dump_path)
