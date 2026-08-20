"""LongBench-v2 — multiple-choice loader + vendored scorer.

Loader
------
Loads the already-templated ``simonjegou/LongBench-v2`` dataset
(``data_dir="0shot"``, ``split="test"``). That hub dataset was produced by
kvpress's ``create_huggingface_dataset.py``: ``context`` is wrapped in the
0-shot text template, ``question`` embeds the four choices and the required
response format (``"The correct answer is (insert answer here)."``),
``answer_prefix=""`` and ``max_new_tokens=16``. The original multiple-choice
fields are preserved: ``answer`` (a single letter A/B/C/D), ``choice_A..D``,
``difficulty`` (easy/hard) and ``length`` (short/medium/long).

Each record carries the canonical schema plus ``choices`` (a 4-tuple),
``difficulty`` and ``length``.

Scorer
------
Copied (cleaned) from
``third_party/kvpress/evaluation/benchmarks/longbenchv2/calculate_metrics.py``
(itself from THUDM/LongBench pred.py ``extract_answer``): strip ``*`` from the
prediction, then a record is correct iff it contains ``"The correct answer is
(<letter>)"`` OR ``"The correct answer is <letter>"``. Returns the overall
accuracy as ``"average"`` plus per-``difficulty`` and per-``length`` means.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List

from kvcomp.benchmarks.base import Record, subsample


# --------------------------------------------------------------------------- #
# Scoring primitive (verbatim from kvpress longbenchv2/calculate_metrics)      #
# --------------------------------------------------------------------------- #
def _is_correct(predicted_answer: str, expected_answer: str) -> bool:
    # From https://github.com/THUDM/LongBench/blob/main/pred.py (extract_answer)
    predicted_answer = predicted_answer.replace("*", "")
    r1 = f"The correct answer is ({expected_answer})" in predicted_answer
    r2 = f"The correct answer is {expected_answer}" in predicted_answer
    return r1 or r2


# --------------------------------------------------------------------------- #
# CoT templates (verbatim from THUDM/LongBench prompts/, the OFFICIAL protocol) #
# --------------------------------------------------------------------------- #
# The 0shot `question` field ends with this instruction; the CoT stage-1 prompt
# (prompts/0shot_cot.txt) replaces it with "Let's think step by step:".
_FORMAT_INSTR = "Format your response as follows:"
_COT_STEP = "Let's think step by step:"
# Stage-2 answer extraction (prompts/0shot_cot_ans.txt): NO document — the doc is
# replaced by a fixed placeholder; $COT$ is the stage-1 reasoning. max_new_tokens=128.
_COT_ANS_HEADER = (
    "Please read the following text and answer the questions below.\n\n"
    "<text>\nThe text is too long and omitted here.\n</text>\n\n"
)
_COT_ANS_TAIL = (
    "\n\nBased on the above, what is the single, most likely answer choice? "
    'Format your response as follows: "The correct answer is (insert answer here)".'
)


def _strip_format_instr(question: str) -> str:
    """Drop the trailing 'Format your response as follows: ...' block, keeping the
    'What is the correct answer to this question: ... Choices: ...' body."""
    i = question.rfind(_FORMAT_INSTR)
    return question[:i].rstrip() if i >= 0 else question.rstrip()


def cot_extraction_prompt(record: Record, reasoning: str) -> str:
    """Build the OFFICIAL stage-2 extraction prompt (template_0shot_cot_ans) from a
    CoT record and the stage-1 reasoning. Short (no document) -> cheap forward."""
    return (
        _COT_ANS_HEADER
        + record["cot_q_block"]
        + f"\n\n{_COT_STEP} "
        + reasoning.strip()
        + _COT_ANS_TAIL
    )


# --------------------------------------------------------------------------- #
# Loader                                                                       #
# --------------------------------------------------------------------------- #
def load(subset: str = "0shot", fraction: float = 1.0, seed: int = 0, **kwargs: Any) -> List[Record]:
    """Load LongBench-v2. ``subset``:
      * ``"0shot"`` — the official non-CoT protocol (direct answer, 128 new tokens).
      * ``"cot"``   — the official CoT protocol, built from the cached 0shot config:
        stage 1 asks for step-by-step reasoning (1024 new tokens); the runner then
        performs the OFFICIAL stage-2 answer extraction (``cot_extraction_prompt``,
        128 new tokens, no document). Matches THUDM pred.py --cot two-call flow.
    """
    from datasets import load_dataset

    cot = subset == "cot"
    ds = load_dataset("simonjegou/LongBench-v2", data_dir="0shot" if cot else subset, split="test")

    records: List[Record] = []
    for row in ds:
        choices = (
            row.get("choice_A"),
            row.get("choice_B"),
            row.get("choice_C"),
            row.get("choice_D"),
        )
        rec: Record = {
            "context": row["context"],
            "question": row["question"],
            "answer_prefix": row.get("answer_prefix", ""),
            "answer": row["answer"],          # single letter A/B/C/D
            # OFFICIAL protocol (THUDM pred.py): max_new_tokens=128 for the 0shot
            # (non-CoT) answer. The hub dataset ships 16, which can clip a model
            # that prefixes anything before "The correct answer is (X)".
            "max_new_tokens": 128,
            "task": "longbench-v2",
            # extra MC fields preserved for scoring / analysis:
            "choices": choices,
            "difficulty": row.get("difficulty"),
            "length": row.get("length"),
        }
        if cot:
            q_block = _strip_format_instr(row["question"])
            rec["question"] = f"{q_block}\n\n{_COT_STEP}"   # prompts/0shot_cot.txt
            # official CoT budget is 1024, but a THINKING model (Qwen3, etc.)
            # emits a long reasoning trace and gets truncated before stating
            # the answer at 1024 -> score collapses to ~random. Allow an override.
            rec["max_new_tokens"] = int(os.environ.get("LBV2_COT_STAGE1_TOKENS", "1024"))
            rec["cot"] = True
            rec["cot_q_block"] = q_block                     # for stage-2 extraction
        records.append(rec)
    return subsample(records, fraction=fraction, seed=seed)


# --------------------------------------------------------------------------- #
# Scorer                                                                       #
# --------------------------------------------------------------------------- #
def score(records: List[Record]) -> Dict[str, Any]:
    """Score LongBench-v2. Returns overall ``"average"`` plus per
    difficulty / length accuracies."""
    if not records:
        raise ValueError("longbench_v2.score: empty record list")

    scored: List[Record] = []
    for rec in records:
        if "predicted_answer" not in rec:
            raise KeyError("longbench_v2.score: record missing 'predicted_answer'")
        ok = bool(_is_correct(str(rec["predicted_answer"]), str(rec["answer"])))
        scored.append({**rec, "_score": ok})

    metrics: Dict[str, Any] = {"average": sum(r["_score"] for r in scored) / len(scored)}

    def group_means(key: str) -> Dict[Any, float]:
        groups: Dict[Any, List[bool]] = {}
        for r in scored:
            groups.setdefault(r.get(key), []).append(r["_score"])
        # pandas groupby drops None keys; skip them to match that behaviour.
        return {k: sum(v) / len(v) for k, v in groups.items() if k is not None}

    metrics.update(group_means("difficulty"))
    metrics.update(group_means("length"))
    return metrics


__all__ = ["load", "score", "cot_extraction_prompt"]
