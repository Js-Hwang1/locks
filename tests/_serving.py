"""End-to-end serving harness helpers for the LOCKS-fast tests.

``run_serving(**opts)`` launches ``tests/_serving_driver.py`` as a subprocess
(one vLLM engine per config, so ``LOCKS_CONFIG`` / the CUDA-vs-Triton latch stay
isolated), parses the token dump, and memoises it for the pytest session (so the
matched-mns gate and the determinism/floor gates can share the same expensive
engine runs).  ``diff_tokens`` reports per-request bitwise match + first
divergence, the primitive both the gold gate and the greedy-floor gate build on.

The subprocess inherits the container env from ``tests/run.sh`` (PYTHONPATH over
``/tmp/kvcomp_vllm24`` + ``src``, the HF cache, GPU pin); nothing here re-enters
the container.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DRIVER = Path(__file__).resolve().parent / "_serving_driver.py"

# One dump dir for the whole session (container-private /tmp is fine: parent and
# subprocess share it). Override with LOCKS_TEST_DUMPDIR to inspect artifacts.
_DUMPDIR = Path(os.environ.get("LOCKS_TEST_DUMPDIR")
                or tempfile.mkdtemp(prefix="locks_serving_"))
_CACHE: dict = {}
_SEQ = [0]

# Default engine size for the tests: RULER-16K, small batch/gen so a full config
# sweep is minutes not hours. Overridable via env for a heavier gate.
DEFAULTS = dict(length=int(os.environ.get("LOCKS_TEST_LENGTH", "16384")),
                nreq=int(os.environ.get("LOCKS_TEST_NREQ", "6")),
                gen=int(os.environ.get("LOCKS_TEST_GEN", "24")),
                sink=1, window=1, budget=0.1, score="r8",
                gpu_blocks=int(os.environ.get("LOCKS_TEST_GPU_BLOCKS", "12000")),
                gpu_util=float(os.environ.get("LOCKS_TEST_GPU_UTIL", "0.55")),
                eager=os.environ.get("LOCKS_TEST_EAGER", "0") == "1")

_TIMEOUT = int(os.environ.get("LOCKS_TEST_TIMEOUT", "2400"))


def _key(opts: dict) -> tuple:
    fields = ("mode", "use_cuda", "budget", "mns", "nreq", "gen", "length",
              "sink", "window", "eager", "score")
    return tuple(opts.get(f) for f in fields)


def run_serving(*, mode, use_cuda=1, mns=1, nocache=False, timeout=None,
                **over):
    """Run one engine config and return its parsed token dump ``dict``.

    ``mode`` in {fullkv, dense, sparse}; ``use_cuda`` 1/0 selects the hand-CUDA
    vs Triton hot kernels.  Results are memoised by config for the session unless
    ``nocache`` (the determinism gate wants a genuinely independent second run).
    """
    opts = dict(DEFAULTS)
    opts.update(over)
    opts.update(mode=mode, use_cuda=int(use_cuda), mns=int(mns))
    key = _key(opts)
    if not nocache and key in _CACHE:
        return _CACHE[key]

    _SEQ[0] += 1
    out = _DUMPDIR / f"dump_{_SEQ[0]:03d}_{mode}_cuda{opts['use_cuda']}_mns{mns}.json"
    cmd = [sys.executable, str(DRIVER),
           "--mode", mode, "--use-cuda", str(opts["use_cuda"]),
           "--budget", str(opts["budget"]), "--mns", str(mns),
           "--length", str(opts["length"]), "--nreq", str(opts["nreq"]),
           "--gen", str(opts["gen"]), "--sink", str(opts["sink"]),
           "--window", str(opts["window"]),
           "--gpu-blocks", str(opts["gpu_blocks"]),
           "--gpu-util", str(opts["gpu_util"]), "--out", str(out),
           "--score", str(opts["score"])]
    if opts["eager"]:
        cmd.append("--eager")

    # Pin vLLM's general-plugin allowlist to `locks` (P6 audit #29): the shared
    # /tmp/kvcomp_vllm24 stack co-installs competing baseline plugins
    # (rkv_backend/lse_backend/snapkv_backend dist-infos); with the default
    # allowlist they ALL load and the last get_attn_backend_cls patch wins ->
    # cudaErrorStreamCaptureInvalidated at boot (hits fullkv too). The driver
    # already materialises the `locks` entry point; pin it so only that loads.
    env = dict(os.environ)
    env["VLLM_PLUGINS"] = "locks"
    proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True,
                          timeout=timeout or _TIMEOUT, env=env)
    if proc.returncode != 0 or not out.exists():
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-40:])
        raise RuntimeError(
            f"serving run failed (rc={proc.returncode}) mode={mode} "
            f"use_cuda={opts['use_cuda']} mns={mns}\n--- driver output tail ---\n"
            f"{tail}")
    dump = json.loads(out.read_text())
    if not nocache:
        _CACHE[key] = dump
    return dump


# --------------------------------------------------------------------------- #
# token-dump diff (from scratch_r8c/compare_locks.py)                          #
# --------------------------------------------------------------------------- #
def diff_tokens(ref: dict, cmp: dict):
    """Per-request: (exact, matched_prefix, n, first_div).  ``first_div`` is the
    0-based index of the first mismatch (-1 if none)."""
    ta, tb = ref["tokens"], cmp["tokens"]
    keys = sorted(set(ta) & set(tb), key=int)
    rows = {}
    for k in keys:
        xa, xb = ta[k], tb[k]
        n = min(len(xa), len(xb))
        first = next((i for i in range(n) if xa[i] != xb[i]), -1)
        pref = first if first >= 0 else n
        exact = (first == -1 and len(xa) == len(xb))
        rows[int(k)] = dict(exact=exact, matched_prefix=pref, n=n,
                            first_div=first)
    return rows


def summarize(rows: dict) -> str:
    n_exact = sum(1 for r in rows.values() if r["exact"])
    parts = [f"{n_exact}/{len(rows)} bitwise"]
    for k, r in sorted(rows.items()):
        if not r["exact"]:
            parts.append(f"req{k}:div@{r['first_div']}/{r['n']}")
    return "  ".join(parts)


def assert_greedy_floor(rows: dict, *, min_frac: float, label: str):
    """Assert two greedy-decode token dumps agree within the greedy-argmax noise
    floor: (1) NO request diverges at the first decoded token -- a real decode
    bug flips t=0 for many/all requests -- and (2) at least ``min_frac`` of
    requests are bitwise-identical.  Returns (n_exact, n).

    This is the reliable END-TO-END contract: CUDA and Triton share the exact
    same page selection and are bit-*matched* at the kernel level (see the
    kernel gates), but their decode kernels differ by ~1e-4 tensor-core rounding,
    which greedy decoding occasionally amplifies into a benign MID-STREAM token
    flip.  The strict byte-for-byte net lives in ``test_kernels.py``.
    """
    import math
    n = len(rows)
    assert n > 0, f"{label}: no overlapping requests to compare"
    n_exact = sum(1 for r in rows.values() if r["exact"])
    early = [k for k, r in rows.items()
             if not r["exact"] and r["first_div"] == 0]
    assert not early, (f"{label}: diverges at t=0 on req {sorted(early)} "
                       f"(decode bug -- a real bug flips the first token): "
                       + summarize(rows))
    floor = max(1, math.ceil(min_frac * n))
    assert n_exact >= floor, (f"{label}: only {n_exact}/{n} bitwise "
                              f"(floor {floor}): " + summarize(rows))
    return n_exact, n
