"""Fixtures for the LOCKS multi-GPU (tensor-parallel) correctness gate.

SELF-CONTAINED: does not use the sibling ``tests/conftest.py`` fixtures. The
tensor-parallel kit (``tests/distributed/_kit.py``) is loaded under a UNIQUE
module name via importlib so the shared basename ``_kit`` never collides with the
sibling single-GPU kit in ``sys.modules`` (the repo's ``testpaths=['tests']``
would otherwise let both onto the path).

TP size comes from ``LOCKS_TP`` (set by ``run_tp.sh``): 2 on the 4-GPU node
(GPUs 2,3), 4 or 8 on h200x8-03. Each vLLM config runs as its OWN subprocess (a
fresh vLLM init per config), so the whole session is a set of isolated runs whose
token dumps + captured multi-worker logs the tests assert over.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def _load_kit():
    spec = importlib.util.spec_from_file_location(
        "locks_tp_kit", HERE / "_kit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_kit = _load_kit()


# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def kit():
    return _kit


@pytest.fixture(scope="session")
def tp():
    """Tensor-parallel degree under test (LOCKS_TP; default 2)."""
    n = int(os.environ.get("LOCKS_TP", "2"))
    assert _kit.GLOBAL_N_KV % n == 0, (
        f"TP={n} must divide n_kv={_kit.GLOBAL_N_KV} for Llama-3.1-8B")
    return n


@pytest.fixture(scope="session")
def results_dir(tp):
    """Node-local scratch for this TP's dumps + logs (fast, ephemeral)."""
    base = os.environ.get("LOCKS_TP_RESULTS", "/tmp/locks_tp_results")
    d = Path(base) / f"tp{tp}"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture(scope="session")
def prompt_file(results_dir):
    """Shared RULER prompts, built ONCE (CPU only). Identical inputs for every
    compared config -- a hard CLAUDE requirement."""
    if not os.environ.get("KVCOMP_INSIDE_CONTAINER"):
        pytest.skip("TP gates need the NGC container (run tests/distributed/run_tp.sh)")
    length = int(os.environ.get("LOCKS_TP_LENGTH", "8192"))
    gen = int(os.environ.get("LOCKS_TP_GEN", "24"))
    return _kit.build_prompts(results_dir / "prompts.json",
                              length=length, nreq=8, gen=gen)


@pytest.fixture(scope="session")
def runs(tp, prompt_file, results_dir):
    """Lazy, cached launcher for TP configs.

    ``runs.get(mode, mns, use_cuda, repeat)`` runs (or reuses) one isolated
    subprocess and returns an :class:`_kit.Artifact`. Session-scoped so each
    distinct config is launched at most once per pytest invocation."""
    gen = int(os.environ.get("LOCKS_TP_GEN", "24"))
    gpu_blocks = int(os.environ.get("LOCKS_TP_GPU_BLOCKS", "6000"))
    gpu_util = float(os.environ.get("LOCKS_TP_GPU_UTIL", "0.55"))
    cache: dict = {}

    class Runs:
        tp = None  # filled below

        def get(self, mode, mns, use_cuda=True, repeat=1):
            k = (mode, mns, bool(use_cuda), repeat)
            if k not in cache:
                cache[k] = _kit.run_config(
                    tp=self.tp, mode=mode, mns=mns, use_cuda=use_cuda,
                    repeat=repeat, prompt_file=prompt_file,
                    results_dir=results_dir, gen=gen, gpu_blocks=gpu_blocks,
                    gpu_util=gpu_util)
            return cache[k]

    r = Runs()
    r.tp = tp
    return r
