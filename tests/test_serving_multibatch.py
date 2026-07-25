"""Multi-batch (mns=2,4) end-to-end serving gates.

LOCKS-fast keeps K AND V resident, so mns>1 (several requests decoding in one
step, sharing the persistent selection + split-K partial buffers) must be clean.
This is exactly the regression a multi-request buffer-indexing bug would trip: it
would flip the FIRST decoded token of the affected requests (a t=0 divergence),
which the floor gate below rejects outright.

Gates (per mns):
  * matched-mns CUDA vs Triton — integration under a real multi-request batch:
    no t=0 divergence + high bitwise majority (measured 5-6/6; see the single-
    batch file for why the strict byte-for-byte net is the kernel suite).
  * determinism at mns>1 — the same config twice is byte-identical (guards a
    batch-order / shared-buffer race; measured 6/6).
"""
from __future__ import annotations

import importlib.util as _ilu
import sys as _sys
from pathlib import Path as _P

import pytest


def _sib(name):
    """Load the sibling ``_serving`` helper by explicit path (immune to a
    neighbouring tests/distributed/ helper of the same basename)."""
    key = "locks_tests_" + name
    if key not in _sys.modules:
        spec = _ilu.spec_from_file_location(key, _P(__file__).with_name(name + ".py"))
        mod = _ilu.module_from_spec(spec)
        _sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return _sys.modules[key]


serving = _sib("_serving")

pytestmark = pytest.mark.serving


@pytest.mark.parametrize("mns", [2, 4])
def test_matched_mns_cuda_vs_triton(serving_ready, mns):
    """Multi-batch integration: CUDA vs Triton at mns={2,4}.  A shared-buffer or
    batch-indexing regression would diverge at t=0 (rejected); benign decode
    rounding flips at most a mid-stream argmax."""
    cuda = serving.run_serving(mode="sparse", use_cuda=1, mns=mns)
    trit = serving.run_serving(mode="sparse", use_cuda=0, mns=mns)
    rows = serving.diff_tokens(trit, cuda)
    n_exact, n = serving.assert_greedy_floor(
        rows, min_frac=0.66, label=f"matched-mns={mns} CUDA vs Triton")
    print(f"\n[matched-mns={mns}] {n_exact}/{n} bitwise :: "
          + serving.summarize(rows))


def test_determinism_mns2(serving_ready):
    """mns=2 run twice -> byte-identical (shared-buffer / batch-order race
    guard).  Asserted strict: the LOCKS-fast path is reproducible run-to-run."""
    a = serving.run_serving(mode="sparse", use_cuda=1, mns=2)
    b = serving.run_serving(mode="sparse", use_cuda=1, mns=2, nocache=True)
    rows = serving.diff_tokens(a, b)
    bad = {k: r for k, r in rows.items() if not r["exact"]}
    assert not bad, "non-deterministic mns=2 decode: " + serving.summarize(rows)


def test_matched_mns2_quad(serving_ready):
    """quad score mode (the production default LocksConfig.score) under a real
    multi-request batch: CUDA vs Triton at mns=2.  Also the serving exercise of
    the steady-state finalize-tail rebuild + padded-row gate (nreq=6 pads to
    the capture size), which the r8-default gates above share."""
    cuda = serving.run_serving(mode="sparse", use_cuda=1, mns=2, score="quad")
    trit = serving.run_serving(mode="sparse", use_cuda=0, mns=2, score="quad")
    rows = serving.diff_tokens(trit, cuda)
    n_exact, n = serving.assert_greedy_floor(
        rows, min_frac=0.66, label="matched-mns=2 quad CUDA vs Triton")
    print(f"\n[matched-mns=2 quad] {n_exact}/{n} bitwise :: "
          + serving.summarize(rows))
