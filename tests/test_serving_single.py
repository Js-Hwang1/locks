"""Single-batch (mns=1) end-to-end serving gates — real Llama-3.1-8B in vLLM on
RULER-16K, greedy + ignore_eos (deterministic token dumps).

WHY these are FLOOR gates, not byte-for-byte: the strict, batch-noise-free
bitwise regression net is the KERNEL suite (``test_kernels.py``) — CUDA vs Triton
selection is byte-equal and their decode matches to <5e-3.  End-to-end, the two
decode kernels still differ by ~1e-4 tensor-core rounding, which GREEDY decoding
occasionally amplifies into a single benign MID-STREAM token flip (measured: the
SAME request/position, req0@11, flips under BOTH cuda-vs-triton AND dense-vs-
FullKV — it is an argmax near-tie in that prompt, not a kernel bug).  So the
reliable end-to-end contract is: NO divergence at t=0 (a real decode bug flips
the first token for many/all requests) + a high bitwise majority + exact
determinism.

Gates:
  * matched-mns CUDA vs Triton — integration: same selection + wired decode, no
    t=0 divergence, >= 66% bitwise (measured 5-6/6).
  * dense(budget=1.0) vs FullKV — r8 selecting ALL pages tracks stock
    FlashAttention: no t=0 divergence, >= 60% bitwise (measured 5/6).
  * determinism — the same config run twice is byte-identical (measured 6/6).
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

MNS = 1


def test_matched_mns_cuda_vs_triton(serving_ready):
    """LOCKS-fast with the hand-CUDA Hopper kernels vs the Triton reference at
    the same mns: same page selection (byte-equal at the kernel level) + wired
    decode.  No t=0 divergence and a high bitwise majority (the ~1e-4 CUDA-vs-
    Triton decode-rounding flips at most a benign mid-stream argmax)."""
    cuda = serving.run_serving(mode="sparse", use_cuda=1, mns=MNS)
    trit = serving.run_serving(mode="sparse", use_cuda=0, mns=MNS)
    rows = serving.diff_tokens(trit, cuda)
    n_exact, n = serving.assert_greedy_floor(
        rows, min_frac=0.66, label=f"matched-mns={MNS} CUDA vs Triton")
    print(f"\n[matched-mns={MNS}] {n_exact}/{n} bitwise :: "
          + serving.summarize(rows))


def test_dense_vs_fullkv_floor(serving_ready):
    """dense (r8 selects ALL pages) vs FullKV within the greedy-argmax floor.

    Deliberately NOT bitwise (bf16 attention re-association flips some argmaxes);
    the hard signal is that NO request diverges at t=0 (a real bug would)."""
    full = serving.run_serving(mode="fullkv", mns=MNS)
    dense = serving.run_serving(mode="dense", use_cuda=1, mns=MNS)
    rows = serving.diff_tokens(full, dense)
    n_exact, n = serving.assert_greedy_floor(
        rows, min_frac=0.6, label="dense vs FullKV")
    print(f"\n[dense-vs-fullkv] {n_exact}/{n} bitwise :: "
          + serving.summarize(rows))


def test_determinism(serving_ready):
    """Same sparse config run twice (independent engines) -> byte-identical
    tokens.  This one IS asserted strict: the LOCKS-fast path is fully
    reproducible run-to-run."""
    a = serving.run_serving(mode="sparse", use_cuda=1, mns=MNS)
    b = serving.run_serving(mode="sparse", use_cuda=1, mns=MNS, nocache=True)
    rows = serving.diff_tokens(a, b)
    bad = {k: r for k, r in rows.items() if not r["exact"]}
    assert not bad, "non-deterministic decode: " + serving.summarize(rows)

