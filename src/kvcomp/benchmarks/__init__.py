"""Vendored benchmark loaders + scorers.

Self-contained re-implementations of the kvpress benchmark loaders and scorers.
The scoring *logic* is copied verbatim from kvpress so numbers reproduce, but
nothing here imports kvpress / minference at runtime.

Each submodule exposes ``load(subset, fraction=1.0, seed=0, ...)`` and
``score(records)`` (see ``base`` for the contract and record schema).
"""
from __future__ import annotations

from kvcomp.benchmarks import (
    base,
    infinitebench,
    livecodebench,
    longbench,
    longbench_v2,
    quality,
    reasoning,
    ruler,
    scbench,
    swebench,
)

# Registry: benchmark id -> module (each satisfies the base.Benchmark protocol).
# Note: scbench is MULTI-TURN — it satisfies load()/score() but the runner
# dispatches it through a dedicated multi-turn path (see engine.runner).
# reasoning covers math500/aime24/aime25 (subset selects the dataset);
# swebench is generation-side only (resolution needs the docker harness).
BENCHMARKS = {
    "ruler": ruler,
    "longbench": longbench,
    "longbench-v2": longbench_v2,
    "infinitebench": infinitebench,
    "quality": quality,
    "scbench": scbench,
    "reasoning": reasoning,
    "swebench": swebench,
}


def get(name: str):
    """Return the benchmark module registered under ``name``."""
    try:
        return BENCHMARKS[name]
    except KeyError as e:
        raise KeyError(f"unknown benchmark {name!r}; known: {sorted(BENCHMARKS)}") from e


__all__ = ["base", "ruler", "longbench", "longbench_v2", "infinitebench",
           "quality", "reasoning", "scbench", "swebench", "BENCHMARKS", "get"]
