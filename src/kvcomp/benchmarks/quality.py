"""QuALITY — long-context multiple-choice reading comprehension.

QuALITY (Pang et al., NAACL 2022) pairs a long article (avg. ~5k tokens) with a
multiple-choice question that has four answer options and a single gold answer.
It is the benchmark behind AM's Fig.1.

Loader
------
Loads the cleanly-templated ``emozilla/quality`` hub dataset (chosen over
``tau/scrolls``'s flattened-string ``quality`` config and the raw official
release because it exposes the fields we need directly):

    article  : str        — the long passage (our ``context``)
    question : str         — the question stem
    options  : list[str]   — exactly four answer options
    answer   : int         — gold option index, ZERO-based (0..3)
    hard     : bool        — membership in the QuALITY-HARD subset

Splits are ``train`` and ``validation``. The official QuALITY *test* labels are
hidden, so the held-out eval split is ``validation`` (the paper's "dev"); we map
``subset="dev"`` (the default) to it.

Each example is mapped to the canonical schema. The four options are rendered as
lettered choices ``(A)..(D)`` appended after the question, and the gold ``answer``
index is converted to its letter. We adopt the same MC response contract as
longbench_v2: the model is asked to finish ``answer_prefix`` with a single
letter, and ``max_new_tokens`` is small (8). Records also carry ``choices`` (the
4-tuple) and ``hard`` for per-subset analysis.

Scorer
------
Mirrors longbench_v2: extract the chosen letter from ``predicted_answer`` and a
record is correct iff it matches the gold letter. The model is prompted with
``answer_prefix="The correct answer is ("`` so its raw continuation is just the
letter (optionally wrapped); we match either ``The correct answer is (<letter>)``
/ ``The correct answer is <letter>`` (as longbench_v2 does) OR, for a bare
continuation, the first standalone A/B/C/D in the prediction. Returns overall
accuracy as ``"average"`` plus per-``hard`` (hard / easy) accuracies.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

from kvcomp.benchmarks.base import Record, subsample

# Map this benchmark's ``subset`` argument to a concrete hub split.
_SUBSET_TO_SPLIT = {
    "dev": "validation",
    "validation": "validation",
    "valid": "validation",
    "train": "train",
}

_LETTERS = ("A", "B", "C", "D")

# Same MC contract as longbench_v2: the model finishes this prefix with a letter.
_ANSWER_PREFIX = "The correct answer is ("


# --------------------------------------------------------------------------- #
# Scoring primitive                                                            #
# --------------------------------------------------------------------------- #
def _is_correct(predicted_answer: str, expected_answer: str) -> bool:
    """True iff ``predicted_answer`` selects ``expected_answer`` (a letter).

    Follows longbench_v2's ``extract_answer`` first: strip ``*`` then look for
    ``The correct answer is (<letter>)`` / ``The correct answer is <letter>``.
    Because our ``answer_prefix`` already opens that phrase (so the model's raw
    continuation is typically a bare letter), we additionally accept the first
    standalone A/B/C/D token in the prediction.
    """
    predicted_answer = predicted_answer.replace("*", "")
    if f"The correct answer is ({expected_answer})" in predicted_answer:
        return True
    if f"The correct answer is {expected_answer}" in predicted_answer:
        return True
    # Bare continuation (e.g. "B)" or "B." or "B"): take the first A-D token.
    m = re.search(r"\b([ABCD])\b", predicted_answer)
    return bool(m) and m.group(1) == expected_answer


# --------------------------------------------------------------------------- #
# Loader                                                                       #
# --------------------------------------------------------------------------- #
def load(subset: str = "dev", fraction: float = 1.0, seed: int = 0, **kwargs: Any) -> List[Record]:
    """Load QuALITY (``subset`` selects the hub split; default ``"dev"``)."""
    from datasets import load_dataset

    split = _SUBSET_TO_SPLIT.get(subset, subset)
    ds = load_dataset("emozilla/quality", split=split)

    records: List[Record] = []
    for row in ds:
        options = list(row["options"])
        if len(options) != 4:
            raise ValueError(f"quality.load: expected 4 options, got {len(options)}")
        gold_idx = int(row["answer"])  # zero-based gold option index
        if not 0 <= gold_idx < 4:
            raise ValueError(f"quality.load: answer index out of range: {gold_idx}")

        lettered = "\n".join(f"({_LETTERS[i]}) {opt}" for i, opt in enumerate(options))
        question = f"{row['question']}\n{lettered}"

        records.append(
            {
                "context": row["article"],
                "question": question,
                "answer_prefix": _ANSWER_PREFIX,
                "answer": _LETTERS[gold_idx],   # single letter A/B/C/D
                "max_new_tokens": 8,
                "task": "quality",
                # extra MC fields preserved for scoring / analysis:
                "choices": tuple(options),
                "hard": bool(row.get("hard", False)),
            }
        )
    return subsample(records, fraction=fraction, seed=seed)


# --------------------------------------------------------------------------- #
# Scorer                                                                       #
# --------------------------------------------------------------------------- #
def score(records: List[Record]) -> Dict[str, Any]:
    """Score QuALITY. Returns overall ``"average"`` plus hard/easy accuracies."""
    if not records:
        raise ValueError("quality.score: empty record list")

    scored: List[Record] = []
    for rec in records:
        if "predicted_answer" not in rec:
            raise KeyError("quality.score: record missing 'predicted_answer'")
        ok = bool(_is_correct(str(rec["predicted_answer"]), str(rec["answer"])))
        scored.append({**rec, "_score": ok})

    metrics: Dict[str, Any] = {"average": sum(r["_score"] for r in scored) / len(scored)}

    # Per-subset accuracy (QuALITY-HARD vs the rest).
    groups: Dict[str, List[bool]] = {}
    for r in scored:
        key = "hard" if r.get("hard") else "easy"
        groups.setdefault(key, []).append(r["_score"])
    metrics.update({k: sum(v) / len(v) for k, v in groups.items()})
    return metrics


__all__ = ["load", "score"]
