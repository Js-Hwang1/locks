"""Reasoning suite — MATH-500 + AIME 2024/2025 loaders + boxed-answer scorer.

Loader
------
``subset`` is one of ``"math500"``, ``"aime24"``, ``"aime25"``, ``"aime26"``. Datasets are
pulled from the HF hub at PINNED revisions (recorded in ``DATASETS`` and
surfaced via :func:`dataset_info` so runners can put them in the manifest):

    math500  HuggingFaceH4/MATH-500      split=test  (500 problems)
    aime24   math-ai/aime24              split=test  (30 problems; the gold
             answer is extracted from the ``solution`` column, which is
             literally ``"\\boxed{N}"`` for every row — verified 30/30)
    aime25   math-ai/aime25              split=test  (30 problems, ``answer``)

Records carry the canonical schema (context/question/answer_prefix/answer/
max_new_tokens/task). These are SHORT-form problems: ``context`` is empty and
the whole problem statement (plus the standard "put your final answer within
\\boxed{}" instruction) is the ``question`` so the prompt still flows through
``kvcomp.prompting.build_prompt_texts`` for parity.

Scorer
------
``score(records)`` expects ``predicted_answer`` on each record. The final
answer is extracted as the LAST ``\\boxed{...}`` (brace-matched; ``\\fbox``
and the brace-less ``\\boxed N`` form handled), searching the text AFTER the
last ``</think>`` first (Qwen3 thinking mode) and falling back to the full
text (truncated generations). Equivalence is the standard Hendrycks-MATH
string normalization (vendored below, sympy-free) OR a numeric comparison
(handles ``\\frac{a}{b}``, ``a/b``, ``%``, thousands commas; tol 1e-6).

KNOWN LIMITATION (sympy-free): algebraically-equal-but-differently-written
forms (e.g. ``\\frac{\\pi}{2}`` vs ``0.5\\pi``, unordered tuples, unsimplified
surds) score as wrong. AIME answers are integers 0-999, so AIME scoring is
exact; MATH-500 may under-count by a small margin vs a sympy checker.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from kvcomp.benchmarks.base import Record, subsample

# --------------------------------------------------------------------------- #
# Dataset pins (hub path, config, split, revision — from 2026-07 probe)        #
# --------------------------------------------------------------------------- #
DATASETS = {
    "math500": ("HuggingFaceH4/MATH-500", "test",
                "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"),
    "aime24": ("math-ai/aime24", "test",
               "83a7f387baaa524a8bda0022eac0541582297103"),
    "aime25": ("math-ai/aime25", "test",
               "563bb8404243c5f09de6ec262f2db674fe5bce9b"),
    # AIME 2026 (Feb 2026): 30 problems (15 I + 15 II), integer answers 0-999.
    # Schema byte-identical to aime25 (problem/answer/id, split=test). Post-dates
    # Qwen3's training window, so it is the contamination-clean reasoning cell.
    "aime26": ("math-ai/aime26", "test",
               "79037aebdb6580008fb960d17cb21fd3099083e3"),
}

# Standard Qwen math-eval instruction; appended to every problem statement.
INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."

# Per-subset default generation budgets (runner --max-new-tokens overrides).
DEFAULT_MAX_NEW_TOKENS = {"math500": 4096, "aime24": 38912, "aime25": 38912,
                          "aime26": 38912}


def dataset_info(subset: str) -> Dict[str, str]:
    """Pinned provenance for the manifest."""
    path, split, rev = DATASETS[subset]
    return {"dataset": path, "split": split, "revision": rev}


def load(subset: str, fraction: float = 1.0, seed: int = 0, **kwargs: Any) -> List[Record]:
    from datasets import load_dataset

    if subset not in DATASETS:
        raise KeyError(f"unknown reasoning subset {subset!r}; known: {sorted(DATASETS)}")
    path, split, rev = DATASETS[subset]
    ds = load_dataset(path, split=split, revision=rev)

    records: List[Record] = []
    for i, eg in enumerate(ds):
        if subset == "math500":
            rid, problem, answer = eg["unique_id"], eg["problem"], eg["answer"]
        elif subset == "aime24":
            # gold lives in the solution column as "\boxed{N}" (verified all 30)
            rid, problem = str(eg["id"]), eg["problem"]
            boxed = last_boxed_only_string(eg["solution"])
            answer = remove_boxed(boxed) if boxed else eg["solution"].strip()
        else:  # aime25 / aime26 (identical schema: id/problem/answer)
            rid, problem, answer = str(eg["id"]), eg["problem"], eg["answer"]
        records.append({
            "context": "",
            "question": problem.strip() + "\n" + INSTRUCTION,
            "answer_prefix": "",
            "answer": str(answer),
            "max_new_tokens": DEFAULT_MAX_NEW_TOKENS[subset],
            "task": subset,
            "id": rid,
        })
    return subsample(records, fraction=fraction, seed=seed)


# --------------------------------------------------------------------------- #
# Boxed-answer extraction (Hendrycks MATH conventions)                         #
# --------------------------------------------------------------------------- #
def last_boxed_only_string(string: str) -> Optional[str]:
    """The last ``\\boxed{...}`` / ``\\fbox{...}`` substring (brace-matched)."""
    idx = string.rfind("\\boxed")
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None
    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1
    if right_brace_idx is None:
        # brace-less "\boxed 204" form
        m = re.match(r"\\boxed\s+(\S+)", string[idx:])
        return "\\boxed " + m.group(1) if m else None
    return string[idx: right_brace_idx + 1]


def remove_boxed(s: str) -> str:
    if s.startswith("\\boxed "):
        return s[len("\\boxed "):]
    for left in ("\\boxed{", "\\fbox{"):
        if s.startswith(left) and s.endswith("}"):
            return s[len(left):-1]
    return s


def extract_answer(text: str) -> Optional[str]:
    """Model-output -> final-answer string (None if nothing extractable).

    Search order: (1) last boxed after the last ``</think>``, (2) last boxed
    anywhere (thinking truncated before the summary), (3) a trailing
    "answer is X" pattern after ``</think>``.
    """
    tail = text.rsplit("</think>", 1)[-1]
    for seg in (tail, text):
        boxed = last_boxed_only_string(seg)
        if boxed is not None:
            return remove_boxed(boxed)
    m = re.findall(
        r"(?:final answer|answer)\s*(?:is|:)?\s*\**\s*([^\n\.]+?)\s*[\.\n]?\s*$",
        tail.strip()[-400:], flags=re.IGNORECASE | re.MULTILINE)
    if m:
        return m[-1].strip().strip("$*").strip()
    return None


# --------------------------------------------------------------------------- #
# Equivalence — vendored Hendrycks MATH string normalization (sympy-free)      #
# --------------------------------------------------------------------------- #
def _fix_fracs(string: str) -> str:
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        for substr in substrs[1:]:
            new_str += "\\frac"
            if substr and substr[0] == "{":
                new_str += substr
            else:
                if len(substr) < 2:
                    return string
                a, b = substr[0], substr[1]
                if b != "{":
                    new_str += "{" + a + "}{" + b + "}" + substr[2:]
                else:
                    new_str += "{" + a + "}" + substr[1:]
    return new_str


def _fix_a_slash_b(string: str) -> str:
    if len(string.split("/")) != 2:
        return string
    a, b = string.split("/")
    try:
        ia, ib = int(a), int(b)
        if string == "{}/{}".format(ia, ib):
            return "\\frac{" + str(ia) + "}{" + str(ib) + "}"
    except ValueError:
        pass
    return string


def _remove_right_units(string: str) -> str:
    # "\\text{ " only ever appears right after the answer in MATH
    if "\\text{ " in string:
        return string.split("\\text{ ")[0].rstrip()
    return string


def _fix_sqrt(string: str) -> str:
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if split and split[0] != "{":
            new_string += "\\sqrt{" + split[0] + "}" + split[1:]
        else:
            new_string += "\\sqrt" + split
    return new_string


def _strip_string(string: str) -> str:
    string = string.replace("\n", "")
    string = string.replace("\\!", "")
    string = string.replace("\\\\", "\\")
    string = string.replace("tfrac", "frac").replace("dfrac", "frac")
    string = string.replace("\\left", "").replace("\\right", "")
    string = string.replace("^{\\circ}", "").replace("^\\circ", "")
    string = string.replace("\\$", "")
    string = _remove_right_units(string)
    string = string.replace("\\%", "").replace("%", "")
    string = string.replace(" .", " 0.").replace("{.", "{0.")
    if not string:
        return string
    if string[0] == ".":
        string = "0" + string
    if len(string.split("=")) == 2:  # X = Y -> Y
        string = string.split("=")[-1]
    string = _fix_sqrt(string)
    string = string.replace(" ", "")
    string = _fix_fracs(string)
    if string == "0.5":
        string = "\\frac{1}{2}"
    string = _fix_a_slash_b(string)
    return string


def is_equiv(str1: Optional[str], str2: Optional[str]) -> bool:
    if str1 is None and str2 is None:
        return True
    if str1 is None or str2 is None:
        return False
    try:
        return _strip_string(str1) == _strip_string(str2)
    except Exception:  # noqa: BLE001 — normalization must never crash scoring
        return str1 == str2


_FRAC_RE = re.compile(r"\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}")
_RATIO_RE = re.compile(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)")


def _to_number(s: Optional[str]) -> Optional[float]:
    if s is None:
        return None
    t = s.strip().strip("$").replace(",", "").replace("\\!", "").replace(" ", "")
    t = t.replace("\\%", "").replace("%", "")
    t = t.replace("dfrac", "frac").replace("tfrac", "frac")
    m = _FRAC_RE.fullmatch(t)
    if m and float(m.group(2)) != 0:
        return float(m.group(1)) / float(m.group(2))
    m = _RATIO_RE.fullmatch(t)
    if m and float(m.group(2)) != 0:
        return float(m.group(1)) / float(m.group(2))
    try:
        return float(t)
    except ValueError:
        return None


def answers_match(pred: Optional[str], gold: str) -> bool:
    if pred is None:
        return False
    if is_equiv(pred, gold):
        return True
    a, b = _to_number(pred), _to_number(gold)
    if a is not None and b is not None:
        return abs(a - b) <= 1e-6 * max(1.0, abs(b))
    return False


# --------------------------------------------------------------------------- #
# Scorer                                                                       #
# --------------------------------------------------------------------------- #
def score(records: List[Record]) -> Dict[str, Any]:
    """Accuracy over one subset's records (annotates each record in place with
    ``extracted_answer`` and ``correct`` so predictions.jsonl carries them)."""
    if not records:
        raise ValueError("reasoning.score: empty record list")
    n_correct = n_extracted = 0
    for r in records:
        pred = extract_answer(r.get("predicted_answer", "") or "")
        ok = answers_match(pred, str(r["answer"]))
        r["extracted_answer"] = pred
        r["correct"] = bool(ok)
        n_extracted += pred is not None
        n_correct += ok
    n = len(records)
    return {
        "accuracy": round(100.0 * n_correct / n, 2),
        "n": n,
        "extraction_rate": round(100.0 * n_extracted / n, 2),
    }


__all__ = [
    "load", "score", "dataset_info", "extract_answer", "answers_match",
    "is_equiv", "last_boxed_only_string", "remove_boxed",
    "DATASETS", "DEFAULT_MAX_NEW_TOKENS", "INSTRUCTION",
]
