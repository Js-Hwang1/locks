"""RULER benchmark — local per-model loader + vendored scorer.

Loader
------
Unlike the kvpress harness (which pulls the shared Llama-tokenized
``simonjegou/ruler`` from the hub), we load a LOCAL per-model RULER dataset that
was generated with each model's own tokenizer. The path is::

    $KVCOMP_DATA_DIR/ruler/<model>/<subset>

where ``<subset>`` is the context length (e.g. ``4096``). The on-disk dataset
(saved via ``datasets.save_to_disk``) already has columns matching our schema:
``context, question, answer_prefix, answer, task, max_new_tokens``.

``load`` therefore needs the model id (the per-model path); it is passed via the
``model`` keyword.

Scorer
------
Copied (cleaned) from
``third_party/kvpress/evaluation/benchmarks/ruler/calculate_metrics.py``:
group by ``task``; the task *category* is ``task.split("_")[0]``; use
``string_match_part`` for the ``"qa"`` category and ``string_match_all``
otherwise. Predicted answers are stripped of ASCII control characters first.
Scores are percentages rounded to 2 decimals. We additionally report the
unweighted mean across tasks as ``"average"``.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List

from kvcomp.benchmarks.base import Record, subsample


# --------------------------------------------------------------------------- #
# Scoring primitives (verbatim formulas from kvpress ruler/calculate_metrics)  #
# --------------------------------------------------------------------------- #
def string_match_part(preds: List[str], refs: List[List[str]]) -> float:
    score = (
        sum([max([1.0 if r.lower() in pred.lower() else 0.0 for r in ref]) for pred, ref in zip(preds, refs)])
        / len(preds)
        * 100
    )
    return round(score, 2)


def string_match_all(preds: List[str], refs: List[List[str]]) -> float:
    score = (
        sum(
            [sum([1.0 if r.lower() in pred.lower() else 0.0 for r in ref]) / len(ref) for pred, ref in zip(preds, refs)]
        )
        / len(preds)
        * 100
    )
    return round(score, 2)


# --------------------------------------------------------------------------- #
# Loader                                                                       #
# --------------------------------------------------------------------------- #
def _data_root() -> Path:
    try:
        root = os.environ["KVCOMP_DATA_DIR"]
    except KeyError as e:
        raise KeyError(
            "KVCOMP_DATA_DIR is not set; RULER loads from "
            "$KVCOMP_DATA_DIR/ruler/<model>/<subset>"
        ) from e
    return Path(root)


def load(subset: str, model: str | None = None, fraction: float = 1.0, seed: int = 0, **kwargs: Any) -> List[Record]:
    """Load LOCAL per-model RULER for ``subset`` (a context length, e.g. ``4096``).

    Parameters
    ----------
    subset : str
        RULER context-length config (the on-disk subdirectory name).
    model : str
        Model id used to locate the per-model dataset. REQUIRED — the local path
        is ``$KVCOMP_DATA_DIR/ruler/<model>/<subset>``.
    fraction, seed :
        Deterministic subsampling (matches evaluate.py ``df.sample``).
    """
    if model is None:
        raise ValueError("ruler.load requires `model` to locate $KVCOMP_DATA_DIR/ruler/<model>/<subset>")

    from datasets import load_from_disk

    # subset is "<length>" OR "<length>:<task>" — the optional ":<task>" suffix loads a
    # SINGLE RULER task (a finer shard for parallelism across GPUs); the per-length average
    # over the 13 tasks is recomposed at aggregation/report time.
    length, _, task_filter = str(subset).partition(":")
    ds_path = _data_root() / "ruler" / str(model) / length
    if not ds_path.exists():
        raise FileNotFoundError(
            f"RULER dataset missing: {ds_path}\n"
            f"  build it first (e.g.):  python scripts/build_ruler.py --models {model}"
        )

    ds = load_from_disk(str(ds_path))
    records: List[Record] = [dict(row) for row in ds]
    if task_filter:
        records = [r for r in records if r.get("task") == task_filter]
        if not records:
            raise ValueError(f"ruler.load: no rows for task {task_filter!r} at length {length}")
    return subsample(records, fraction=fraction, seed=seed)


# --------------------------------------------------------------------------- #
# Scorer                                                                       #
# --------------------------------------------------------------------------- #
_CONTROL_CHARS = re.compile(r"[\x00-\x1f]")


def score(records: List[Record]) -> Dict[str, Any]:
    """Score RULER records grouped by task.

    Returns ``{<task>: <pct>, ..., "average": <mean pct>}``. The per-task value
    is the percentage string-match score (same formula as kvpress, which nests
    it under ``{"string_match": ...}``; we flatten to a scalar and add the mean).
    """
    if not records:
        raise ValueError("ruler.score: empty record list")

    # Strip ASCII control chars from predictions, then trim — matches upstream.
    by_task: Dict[str, List[Record]] = {}
    for rec in records:
        pred = rec.get("predicted_answer")
        if pred is None:
            raise KeyError("ruler.score: record missing 'predicted_answer'")
        cleaned = _CONTROL_CHARS.sub("", str(pred).strip()).strip()
        by_task.setdefault(rec["task"], []).append({**rec, "predicted_answer": cleaned})

    scores: Dict[str, Any] = {}
    for task in sorted(by_task):
        rows = by_task[task]
        task_category = task.split("_")[0]
        metric_fn = string_match_part if task_category == "qa" else string_match_all
        preds = [r["predicted_answer"] for r in rows]
        refs = [list(r["answer"]) for r in rows]
        scores[task] = metric_fn(preds, refs)

    scores["average"] = round(sum(scores.values()) / len(scores), 2) if scores else 0.0
    return scores


__all__ = ["load", "score", "string_match_part", "string_match_all"]
