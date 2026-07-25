"""Shared fixtures + markers for the LOCKS-fast correctness suite.

Layers, cheapest-first:

  * ``require_gpu``    skip cleanly with no CUDA device.
  * ``cuda_kernels``   SESSION warmup: build the three hand-CUDA Hopper kernels
                       once (~2-3 min, disk-cached) and report which built, so a
                       build failure skips just that gate (never a hard error).
  * ``serving_ready``  skip the end-to-end engine gates unless the container
                       vLLM stack + Llama-3.1-8B + RULER-16K are all present.

The kernel/edge gates need only a GPU; the serving gates spin real vLLM engines
(see tests/_serving.py) and are marked ``serving`` (deselect with ``-m 'not
serving'``).
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# (test_matrix.py / test_registries.py, stale pre-refactor tests importing
# the deleted kvcomp.config/registries, were removed 2026-07-21 -- cleanup
# Wave 1; recover from tag pre-cleanup-2026-07-21.)


def pytest_configure(config):
    config.addinivalue_line("markers", "kernels: single-GPU kernel bitwise gates")
    config.addinivalue_line("markers", "edge: single-GPU edge-case gates")
    config.addinivalue_line(
        "markers", "serving: end-to-end vLLM engine gates (slow; real model)")


# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def require_gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device visible (set CUDA_VISIBLE_DEVICES)")
    return torch


@pytest.fixture(scope="session")
def locks_importable(require_gpu):
    try:
        import locks  # noqa: F401
        import locks.selection  # noqa: F401
        import locks.attention  # noqa: F401
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"locks package not importable ({type(e).__name__}: {e}); "
                    "run via tests/run.sh so $KVCOMP_ROOT/src is on PYTHONPATH")
    return True


@pytest.fixture(scope="session")
def cuda_kernels(require_gpu, locks_importable):
    """Build the hand-CUDA kernels once; return {score,topb,decode} -> bool.

    First call pays the cpp_extension build (~2-3 min/kernel, then disk-cached);
    a failure marks that kernel unavailable so its gates skip, not error."""
    import _kit
    built = _kit.warmup_cuda()
    print(f"\n[cuda_kernels] built: {built}", flush=True)
    return built


def _needs(kernel):
    """Fixture factory: skip if the named hand-CUDA kernel did not build."""
    @pytest.fixture(scope="session")
    def _f(cuda_kernels):
        if not cuda_kernels.get(kernel):
            pytest.skip(f"hand-CUDA {kernel} kernel unavailable (build failed)")
        return True
    return _f


cuda_score = _needs("score")
cuda_topb = _needs("topb")
cuda_decode = _needs("decode")
cuda_quad = _needs("quad")


# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def serving_ready(require_gpu):
    """Skip the engine gates unless the whole in-container vLLM stack is here."""
    if not os.environ.get("KVCOMP_INSIDE_CONTAINER"):
        pytest.skip("serving gates need the NGC container (run tests/run.sh)")
    site = Path(os.environ.get("KVCOMP_VLLM_SITE", "/tmp/kvcomp_vllm24"))
    if not site.exists():
        pytest.skip(f"vLLM stack missing at {site}")
    try:
        import vllm  # noqa: F401
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"vllm not importable ({type(e).__name__}: {e})")
    data = Path(os.environ.get("KVCOMP_DATA_DIR", str(REPO / "data")))
    if not (data / "ruler" / "llama3.1-8B" / "16384").exists():
        pytest.skip("RULER-16K llama3.1-8B dataset missing")
    return True
