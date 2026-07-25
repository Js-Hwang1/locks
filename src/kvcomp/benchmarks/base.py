"""Common interface for vendored benchmark loaders + scorers.

Each benchmark module in this package exposes exactly two functions:

    load(subset, fraction=1.0, seed=0, **kwargs) -> list[dict]
        Returns a list of *records*. Every record is a plain dict carrying the
        canonical schema used by our inference driver:

            context        : str   — the long input to compress
            question       : str   — the query appended after the context
            answer_prefix  : str   — text emitted right before generation begins
            answer         : <varies by benchmark> — the gold reference(s)
            max_new_tokens : int   — generation budget for this record
            task           : str   — task identifier (used for per-task grouping)

        Benchmarks attach extra keys as needed (e.g. longbench adds
        ``all_classes`` and ``length``; longbench_v2 adds ``choices``,
        ``difficulty`` and ``length``). RULER additionally requires the model id
        to locate its per-model local dataset (see ``ruler.load``).

    score(records) -> dict
        ``records`` are the same dicts returned by ``load`` with an added
        ``predicted_answer`` (str) key. Returns a metrics dict (per-task where
        applicable). The exact formula mirrors the upstream kvpress scorer for
        the benchmark so numbers reproduce.

This module deliberately holds no kvpress / minference imports — the scoring
logic is copied (cleaned), never imported, at runtime.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Protocol, runtime_checkable

# A single evaluation record. Keys listed in the module docstring; values are
# heterogeneous (str / int / list / ...), so we keep it permissive.
Record = Dict[str, Any]

# Canonical schema keys every record must carry after ``load``.
SCHEMA_KEYS = ("context", "question", "answer_prefix", "answer", "max_new_tokens", "task")


@runtime_checkable
class Benchmark(Protocol):
    """Structural type a benchmark module satisfies."""

    def load(self, subset: str, fraction: float = 1.0, seed: int = 0, **kwargs: Any) -> List[Record]:
        ...

    def score(self, records: List[Record]) -> Dict[str, Any]:
        ...


def subsample(records: List[Record], fraction: float = 1.0, seed: int = 0) -> List[Record]:
    """Deterministically subsample ``records`` to ``fraction`` of its size.

    Mirrors evaluate.py's ``df.sample(frac=fraction, random_state=seed)`` so the
    selected subset matches the kvpress harness. We reproduce pandas' sampler
    (a numpy permutation seeded by ``random_state``) and then return rows in the
    sampled order, exactly as ``DataFrame.sample`` would.
    """
    if fraction >= 1.0:
        return records
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1]; got {fraction}")

    import numpy as np

    n = len(records)
    k = round(n * fraction)
    rng = np.random.RandomState(seed)
    # DataFrame.sample(frac=...) draws ``k`` distinct positions via permutation.
    idx = rng.permutation(n)[:k]
    return [records[i] for i in idx]


def sample_n(records: List[Record], n: int, seed: int = 0) -> List[Record]:
    """Deterministically select EXACTLY ``n`` records via a seeded permutation.

    Count-based analogue of ``subsample`` (which is fraction-based): draw a numpy
    ``RandomState(seed).permutation`` over the record positions and keep the first
    ``n`` (in permuted order). Reproducible BY CONSTRUCTION -- for a fixed
    (records order, n, seed) the selected subset and its order are identical, so
    ANY method (fullkv, LOCKS, every baseline) that loads the same canonical
    dataset and calls ``sample_n(records, n, seed)`` gets byte-identical records
    (project RULE #1). ``n<=0`` or ``n>=len`` returns all records unchanged.
    """
    if n is None or n <= 0 or n >= len(records):
        return records

    import numpy as np

    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(records))[:n]
    return [records[i] for i in idx]


def validate_records(records: List[Record], require_prediction: bool = False) -> None:
    """Cheap sanity check that records carry the canonical schema."""
    if not records:
        raise ValueError("empty record list")
    keys = set(records[0].keys())
    missing = [k for k in SCHEMA_KEYS if k not in keys]
    if missing:
        raise KeyError(f"records missing schema keys: {missing}")
    if require_prediction and "predicted_answer" not in keys:
        raise KeyError("records missing 'predicted_answer' (run inference before score)")


def records_to_dataframe(records: List[Record]):
    """Convenience: materialise records as a pandas DataFrame (used by scorers)."""
    import pandas as pd

    return pd.DataFrame(records)


__all__ = [
    "Record",
    "SCHEMA_KEYS",
    "Benchmark",
    "subsample",
    "sample_n",
    "validate_records",
    "records_to_dataframe",
]


# Optional convenience type alias for module-level functions.
LoadFn = Callable[..., List[Record]]
ScoreFn = Callable[[List[Record]], Dict[str, Any]]
