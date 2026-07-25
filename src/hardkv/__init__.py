"""Faithful HARD-KV (Head-Adaptive Regularization for Decoding-time KV
Compression; Yang et al., arXiv:2606.28831, ICML 2026 poster) for vLLM.

Pure-torch reimplementation of the head-adaptive Top-p SELECTION in
baselines/HARDInfer/src/artifacts/nanovllm_HARD/cache_mngr/{vanilla_topp,
snapKV_topp}.py (commit a52026a), decoded through our vLLM per-q-head sparse
token attention. NO custom CUDA, NO flashinfer top_p, NO nano-vLLM engine -- only
HARD-KV's deterministic selection: per (layer, kv-head), per-TOKEN,
  keep = top-p(attn_cache, p)  U  top-k(attn_cache, layer_budget)  U  sink  U
         window,   capped at upper_budget.
Selection-parity-gated against the repo reference (src/hardkv/test_parity.py).
Mirrors src/quest / src/pariskv / src/snapkv backend contract.
"""
from __future__ import annotations

from .config import HardkvConfig  # noqa: F401

__all__ = ["HardkvConfig", "register"]

__version__ = "0.1.0"


def register() -> None:
    """vLLM general-plugin entry point (thin re-export)."""
    from .backend.register import register as _register
    _register()
