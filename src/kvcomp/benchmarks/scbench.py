"""SCBench (Microsoft, MIT) — multi-turn shared-context eval, ported to the clean
stack.

SCBench prefills a long (~100-200k-token) context ONCE, then runs several
SEQUENTIAL turns that reuse the ACCUMULATED KV cache (the KV-cache-lifecycle
axis; differs from LongBench's independent per-question contexts). For the
compression runs a press is applied ONLY at the turn-0 context prefill, so the
compacted context cache is reused across all later turns — exactly the regime
KV-compression papers report for SCBench.

This module reuses MInference's AUTHORITATIVE prompt construction + scoring so
our full-KV numbers reproduce its published Llama-3.1-8B multi-turn AVG. That
logic is VENDORED (byte-faithful) into ``kvcomp.benchmarks._scbench_mineval``;
we never import anything from ``third_party/`` (reference-only) or the
``minference`` package (it is GPU/patch heavy) at runtime — exactly as we did
for the kvpress presses.

Loader / scorer split
---------------------
``load()`` has no tokenizer, but MInference's ``create_multiturn_prompt``
*requires* one (it chat-templates every turn). So ``load()`` returns RAW records
carrying the HF example + task + max_new_tokens + n_turns; the runner
(``kvcomp.engine.runner``) builds the per-turn prompts and ground-truth with the
model tokenizer at eval time via :func:`build_prompts` / :func:`ground_truth`
exposed here. After generation the runner attaches ``turns`` (a list of per-turn
``{turn_idx, prediction, ground_truth, task?}`` dicts) to each record and calls
:func:`score`.

Record schema (after ``load``)
------------------------------
    example        : dict  — the raw HF SCBench example {id?, context, multi_turns:[{input, answer, ...}]}
    task           : str   — the SCBench task config (e.g. "scbench_kv")
    max_new_tokens : int | dict — per-turn generation budget (dict for mixed-task configs)
    n_turns        : int   — number of turns (len(example["multi_turns"]))
    context        : str   — alias of example["context"] (kept for cross-benchmark tooling)
    question       : str   — alias of the first turn input (informational only)
    answer_prefix  : str   — "" (SCBench bakes any prefix into the templated prompt)
    answer         : list  — per-turn gold answers (informational; real GT via ground_truth())

After the runner runs inference it adds:
    turns          : list[dict] — [{turn_idx, prediction, ground_truth, task?, repo?, func_name?, lang?}]

Scoring is file-based and faithful to MInference: :func:`score` writes the turns
to a temp predictions.jsonl and calls the vendored ``compute_scores`` (which
groups by ``turn_idx`` and applies the per-task metric). It is LAZY + best-effort
— ``compute_scores`` lazily does ``evaluate.load("rouge")`` for the summary
tasks, so a missing scorer dep never loses the (already-saved) predictions.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from kvcomp.benchmarks.base import Record, subsample


# --------------------------------------------------------------------------- #
# Vendored MInference helpers (import-light, NO third_party / minference)      #
# --------------------------------------------------------------------------- #
def _prompt_fns():
    """Return (create_multiturn_prompt, get_ground_truth, DATA_NAME_TO_MAX_NEW_TOKENS)."""
    from kvcomp.benchmarks._scbench_mineval import (
        DATA_NAME_TO_MAX_NEW_TOKENS,
        create_multiturn_prompt,
        get_ground_truth,
    )

    return create_multiturn_prompt, get_ground_truth, DATA_NAME_TO_MAX_NEW_TOKENS


def max_new_tokens_for(task: str):
    """The MInference per-task generation budget (an int, or a dict for the
    mixed-task configs scbench_summary_with_needles / scbench_repoqa_and_kv)."""
    _, _, maxnew = _prompt_fns()
    return maxnew[task]


# --------------------------------------------------------------------------- #
# Loader                                                                       #
# --------------------------------------------------------------------------- #
def load(subset: str, fraction: float = 1.0, seed: int = 0, **kwargs: Any) -> List[Record]:
    """Load a single SCBench task. ``subset`` is a SCBench task config name
    (e.g. ``"scbench_kv"``, ``"scbench_summary"``).

    Returns RAW records — prompt construction happens at eval time in the runner
    because MInference's prompt builder needs the model tokenizer (chat template).
    """
    from datasets import load_dataset

    task = subset or "scbench_kv"
    max_new = max_new_tokens_for(task)

    ds = load_dataset("microsoft/SCBench", task, split="test")

    records: List[Record] = []
    for eg in ds:
        eg = dict(eg)  # detach from the HF row view
        turns = eg.get("multi_turns", []) or []
        first_input = turns[0].get("input", "") if turns else ""
        records.append(
            {
                # canonical schema keys (SCBench is multi-turn; these are aliases
                # so cross-benchmark tooling / validate_records keeps working):
                "context": eg.get("context", eg.get("input", "")),
                "question": first_input,
                "answer_prefix": "",
                "answer": [t.get("answer") for t in turns],
                "max_new_tokens": max_new,  # int OR dict (mixed-task configs)
                "task": task,
                # SCBench-specific payload the runner needs to build prompts:
                "example": eg,
                "n_turns": len(turns),
            }
        )
    return subsample(records, fraction=fraction, seed=seed)


# --------------------------------------------------------------------------- #
# Prompt + ground-truth construction (called by the runner, MInference-faithful)#
# --------------------------------------------------------------------------- #
import functools as _functools


def _disable_thinking_mode(tok) -> None:
    """Qwen3's chat template defaults enable_thinking=True, so the model emits a
    <think>...</think> block that consumes the whole generation budget in the
    multi-turn path -> empty/garbage answers (SCBench scbench_kv scored ~0). Wrap
    apply_chat_template to pass enable_thinking=False. No-op for tokenizers whose
    template doesn't reference enable_thinking (llama/gemma)."""
    if getattr(tok, "_kvcomp_no_think", False):
        return
    tmpl = getattr(tok, "chat_template", None)
    if tmpl and "enable_thinking" in tmpl:
        tok.apply_chat_template = _functools.partial(tok.apply_chat_template, enable_thinking=False)
    tok._kvcomp_no_think = True


def build_prompts(record: Record, tok) -> Dict[str, Any]:
    """Build the MInference multi-turn prompt bundle for one record.

    Faithful to MInference run_scbench.get_pred:
      * create_multiturn_prompt(eg, data_name=task, tok, use_chat_template=True,
        use_vllm=False)  -> {"prompts": [...], "ground_truth": [...], "task"?: [...]}
      * prompts[0] is the chat-templated context+turn-0 question (a STRING); the
        runner truncates it by tokens before prefilling.
      * prompts[1:] are chat-templated follow-up turns (prev assistant answer +
        next user input, with the empty-system prefix stripped) — STRINGS.

    Returns the raw dict from create_multiturn_prompt (keys: prompts,
    ground_truth, and optionally task for mixed-task configs).
    """
    create_multiturn_prompt, _, _ = _prompt_fns()
    task = record["task"]
    eg = record["example"]
    _disable_thinking_mode(tok)   # Qwen3: turn OFF thinking-mode (else emits <think> instead of the answer)
    enc = create_multiturn_prompt(
        eg,
        data_name=task,
        tok=tok,
        use_chat_template=True,
        use_vllm=False,
    )
    return enc


def ground_truth(record: Record) -> List[Any]:
    """Per-turn gold answers via MInference get_ground_truth (handles the
    choice_eng [answer, letter] / qa_eng [answer] wrapping)."""
    _, get_gt, _ = _prompt_fns()
    return get_gt(record["example"], record["task"])


def truncate_first_prompt_tokens(prompt, tok, max_tokens: int):
    """Middle-truncate the turn-0 prompt to ``max_tokens`` (head+tail), matching
    MInference run_scbench.truncate_by_tokens (manner="middle").

    ``prompt`` is the templated turn-0 string (or already a list of ids). Returns
    a list of token ids ready to prefill.
    """
    ids = prompt if isinstance(prompt, list) else tok.encode(prompt, add_special_tokens=False)
    if max_tokens is not None and max_tokens >= 0 and len(ids) > max_tokens:
        split = max_tokens // 2
        ids = ids[:split] + ids[-split:]
    return ids


def max_input_length(task: str, max_new, n_turns: int, max_seq_length: int) -> int:
    """Token budget left for the turn-0 context, mirroring run_scbench.py:

        mixed-task (dict max_new):  max_seq_length - sum(values) * n_turns // 2
        scalar:                     max_seq_length - max_new * n_turns
    """
    if isinstance(max_new, dict):
        return max_seq_length - (sum(max_new.values()) * n_turns // 2)
    return max_seq_length - int(max_new) * n_turns


def turn_max_new_tokens(max_new, turn_idx: int, enc: Dict[str, Any]) -> int:
    """Per-turn budget. For mixed-task configs the budget depends on this turn's
    sub-task (enc["task"][turn_idx]); otherwise it is the scalar budget."""
    if isinstance(max_new, dict):
        return int(max_new[enc["task"][turn_idx]])
    return int(max_new)


# --------------------------------------------------------------------------- #
# Scorer (file-based, faithful to MInference compute_scores; lazy/best-effort) #
# --------------------------------------------------------------------------- #
def _write_preds_jsonl(records: List[Record], path: Path) -> None:
    """Flatten records' per-turn ``turns`` into MInference's predictions.jsonl
    schema: one line per (example, turn) with id/turn_idx/prediction/ground_truth
    (+ task/repo/func_name/lang where the task needs them)."""
    import json

    carry = ("task", "repo", "func_name", "lang")
    with open(path, "w", encoding="utf-8") as f:
        for ex_id, rec in enumerate(records):
            for t in rec.get("turns", []):
                case = {
                    "id": t.get("id", ex_id),
                    "turn_idx": t["turn_idx"],
                    "prediction": t["prediction"],
                    "ground_truth": t["ground_truth"],
                }
                for k in carry:
                    if t.get(k) is not None:
                        case[k] = t[k]
                f.write(json.dumps(case, ensure_ascii=False) + "\n")


def score(records: List[Record]) -> Dict[str, Any]:
    """Score multi-turn SCBench predictions via the vendored compute_scores.

    ``records`` are the dicts from :func:`load` with a ``turns`` list attached by
    the runner. We write a temp predictions.jsonl and call the vendored
    compute_scores (which groups by turn_idx and applies the per-task metric),
    then also compute a python-side per-turn / average breakdown directly from
    get_score so we always return numeric metrics even if the file scorer's
    side-effects (summary.txt) are not wanted.

    Returns {"average": float, "per_turn": {turn_idx: acc}, "compute_scores": str,
    "task": task, "n_examples": int}. On any scoring-dep failure returns
    {"_scoring_error": ...} so the (already-saved) predictions are never lost.
    """
    import tempfile

    if not records:
        raise ValueError("scbench.score: empty record list")

    task = records[0]["task"]
    n_examples = len(records)

    # Reliable path first: per-turn accuracy + average via the vendored get_score
    # directly (no file/path side-effects), so we ALWAYS return numbers.
    try:
        per_turn, average = _per_turn_breakdown(records, task)
    except Exception as e:  # noqa: BLE001 — never lose saved predictions
        return {"_scoring_error": f"{type(e).__name__}: {e}", "task": task,
                "n_examples": n_examples}

    # Best-effort: the vendored compute_scores string. Its summary handling does
    # output_path.parent, so pass a Path (not str); never let it kill the average.
    acc_str = None
    try:
        from kvcomp.benchmarks._scbench_mineval import compute_scores  # lazy rouge/repoqa
        with tempfile.TemporaryDirectory() as td:
            preds_path = Path(td) / "predictions.jsonl"
            _write_preds_jsonl(records, preds_path)
            acc_str = compute_scores(preds_path, task, "kvcomp", -1, False)
    except Exception as e:  # noqa: BLE001
        acc_str = f"compute_scores_failed: {type(e).__name__}: {e}"

    return {"average": average, "per_turn": per_turn, "compute_scores": acc_str,
            "task": task, "n_examples": n_examples}


def _per_turn_breakdown(records: List[Record], task: str):
    """Per-turn accuracy + overall average using the vendored get_score directly.

    Mirrors compute_scores' generic (non-mixed, non-repoqa) path so the numbers
    match the ``compute_scores`` string for the common tasks; for mixed-task /
    repoqa configs we fall back to (None, None) and rely on ``compute_scores``.
    """
    from kvcomp.benchmarks._scbench_mineval import (
        Multiturnbench_to_Infinitebench,
        get_score,
    )

    # Mixed-task / repoqa configs need compute_scores' special handling.
    special = {"scbench_repoqa", "scbench_repoqa_and_kv",
               "scbench_summary_with_needles", "scbench_kv_compressible"}
    task_name = Multiturnbench_to_Infinitebench.get(task, task)
    if task in special or task_name in special:
        return None, None

    by_turn: Dict[int, List[float]] = {}
    for rec in records:
        for t in rec.get("turns", []):
            ti = t["turn_idx"]
            s = get_score([t["ground_truth"]], [t["prediction"]], task_name, "kvcomp")
            by_turn.setdefault(ti, []).append(s)

    per_turn = {ti: round(100 * sum(v) / len(v), 3) for ti, v in sorted(by_turn.items())}
    average = round(sum(per_turn.values()) / len(per_turn), 3) if per_turn else None
    return per_turn, average


__all__ = [
    "load",
    "score",
    "build_prompts",
    "ground_truth",
    "truncate_first_prompt_tokens",
    "max_input_length",
    "max_new_tokens_for",
    "turn_max_new_tokens",
]
