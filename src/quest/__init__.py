"""Quest -- a standalone, paper-faithful vLLM attention backend for decode-time
query-aware page selection (Tang et al. 2024, arXiv:2406.10774).

Quest keeps the FULL K+V cache resident (nothing is evicted) and, at each pure
decode step, selects the top-K pages per (layer, QUERY head) by a channel-wise
min/max KEY-envelope upper bound, then attends only those pages.  This package
is fully independent of src/locks; it shares only the public benchmark runners.

Public API:
  from quest import QuestConfig, register     # register() = vLLM plugin hook

Architecture:
  config.py     QuestConfig -- the four Quest knobs + dense_layers (from env)
  selection.py  the page-selection math core (bitwise oracle vs the paper)
  decode.py     genuinely-sparse batched decode + frozen-page envelope cache
  backend/      vLLM integration: attention impl + register()
"""
from __future__ import annotations

from .config import QuestConfig  # noqa: F401

__all__ = ["QuestConfig", "register"]

__version__ = "0.1.0"


def register() -> None:
    """vLLM general-plugin entry point. Thin re-export of
    :func:`quest.backend.register.register`."""
    from .backend.register import register as _register
    _register()
