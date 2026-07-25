"""LongBench (v1) — single-task loader + vendored scorer.

Loader
------
``subset`` is a LongBench v1 task name (e.g. ``"narrativeqa"``, ``"trec"``,
``"lcc"``). We load the already-templated ``Xnhyacinth/LongBench`` dataset
(``subset`` as the Hugging Face config name, ``split="test"``). That hub dataset was produced by
kvpress's ``create_huggingface_dataset.py``: it applies the per-task context /
question prompt templates, sets ``answer_prefix`` and ``max_new_tokens``
(original budget + 20), and renames the question column. The original
``answers`` (a list), ``all_classes`` and ``length`` columns are preserved.

We map those columns to our canonical record schema while *also* keeping the
``answers``/``all_classes`` aliases so the upstream scorer formula is identical:
``context, question, answer_prefix, answer(list), max_new_tokens, task,
answers, all_classes, length``.

Scorer
------
Copied (cleaned) from
``third_party/kvpress/evaluation/benchmarks/longbench/calculate_metrics.py``.
All records passed to ``score`` belong to ONE task. Per-task metric is taken
from ``dataset2metric`` (qa_f1 / rouge / classification / retrieval / count /
code edit-sim, with zh variants). For ``trec/triviaqa/samsum/lsht`` the
prediction is first-line truncated. Score is ``100 * mean(max over gold)`` of
the per-example metric, rounded to 2 decimals, returned as ``{"score": value}``.
"""
from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any, Dict, List

from kvcomp.benchmarks.base import Record, subsample


# --------------------------------------------------------------------------- #
# Normalisation helpers (verbatim from kvpress longbench/calculate_metrics)    #
# --------------------------------------------------------------------------- #
def normalize_answer(s: str) -> str:
    """Lower text and remove punctuation, articles and extra whitespace."""

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def normalize_zh_answer(s: str) -> str:
    """Lower text and remove punctuation, extra whitespace."""

    def white_space_fix(text):
        return "".join(text.split())

    def remove_punc(text):
        cn_punctuation = "！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～｟｠｢｣､、〃》「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—‘’‛“”„‟…‧﹏."
        all_punctuation = set(string.punctuation + cn_punctuation)
        return "".join(ch for ch in text if ch not in all_punctuation)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_punc(lower(s)))


# --------------------------------------------------------------------------- #
# Per-task metric functions (verbatim formulas)                               #
# --------------------------------------------------------------------------- #
def count_score(prediction, ground_truth, **kwargs):
    numbers = re.findall(r"\d+", prediction)
    right_num = 0
    for number in numbers:
        if str(number) == str(ground_truth):
            right_num += 1
    final_score = 0.0 if len(numbers) == 0 else right_num / len(numbers)
    return float(final_score)


def retrieval_score(prediction, ground_truth, **kwargs):
    pattern = r"Paragraph (\d+)"
    matches = re.findall(pattern, ground_truth)
    ground_truth_id = matches[0]
    numbers = re.findall(r"\d+", prediction)
    right_num = 0
    for number in numbers:
        if str(number) == str(ground_truth_id):
            right_num += 1
    final_score = 0.0 if len(numbers) == 0 else right_num / len(numbers)
    return float(final_score)


def retrieval_zh_score(prediction, ground_truth, **kwargs):
    pattern = r"段落(\d+)"
    matches = re.findall(pattern, ground_truth)
    ground_truth_id = matches[0]
    numbers = re.findall(r"\d+", prediction)
    right_num = 0
    for number in numbers:
        if str(number) == str(ground_truth_id):
            right_num += 1
    final_score = 0.0 if len(numbers) == 0 else right_num / len(numbers)
    return float(final_score)


def code_sim_score(prediction, ground_truth, **kwargs):
    from fuzzywuzzy import fuzz

    all_lines = prediction.lstrip("\n").split("\n")
    prediction = ""
    for line in all_lines:
        if ("`" not in line) and ("#" not in line) and ("//" not in line):
            prediction = line
            break
    return fuzz.ratio(prediction, ground_truth) / 100


def classification_score(prediction, ground_truth, **kwargs):
    em_match_list = []
    all_classes = kwargs["all_classes"]
    for class_name in all_classes:
        if class_name in prediction:
            em_match_list.append(class_name)
    for match_term in em_match_list:
        if match_term in ground_truth and match_term != ground_truth:
            em_match_list.remove(match_term)
    if ground_truth in em_match_list:
        score = 1.0 / len(em_match_list)
    else:
        score = 0.0
    return score


def rouge_score(prediction, ground_truth, **kwargs):
    from rouge import Rouge

    rouge = Rouge()
    try:
        scores = rouge.get_scores([prediction], [ground_truth], avg=True)
    except Exception as e:  # noqa: BLE001 — match upstream behaviour
        print(f"An error occurred: {e}")
        return 0.0
    return scores["rouge-l"]["f"]


def rouge_zh_score(prediction, ground_truth, **kwargs):
    import jieba

    prediction = " ".join(list(jieba.cut(prediction, cut_all=False)))
    ground_truth = " ".join(list(jieba.cut(ground_truth, cut_all=False)))
    score = rouge_score(prediction, ground_truth)
    return score


def f1_score(prediction, ground_truth, **kwargs):
    common = Counter(prediction) & Counter(ground_truth)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction)
    recall = 1.0 * num_same / len(ground_truth)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1


def qa_f1_score(prediction, ground_truth, **kwargs):
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    return f1_score(prediction_tokens, ground_truth_tokens)


def qa_f1_zh_score(prediction, ground_truth, **kwargs):
    import jieba

    prediction_tokens = list(jieba.cut(prediction, cut_all=False))
    ground_truth_tokens = list(jieba.cut(ground_truth, cut_all=False))
    prediction_tokens = [normalize_zh_answer(token) for token in prediction_tokens]
    ground_truth_tokens = [normalize_zh_answer(token) for token in ground_truth_tokens]
    prediction_tokens = [token for token in prediction_tokens if len(token) > 0]
    ground_truth_tokens = [token for token in ground_truth_tokens if len(token) > 0]
    return f1_score(prediction_tokens, ground_truth_tokens)


dataset2metric = {
    "narrativeqa": qa_f1_score,
    "qasper": qa_f1_score,
    "multifieldqa_en": qa_f1_score,
    "multifieldqa_zh": qa_f1_zh_score,
    "hotpotqa": qa_f1_score,
    "2wikimqa": qa_f1_score,
    "musique": qa_f1_score,
    "dureader": rouge_zh_score,
    "gov_report": rouge_score,
    "qmsum": rouge_score,
    "multi_news": rouge_score,
    "vcsum": rouge_zh_score,
    "trec": classification_score,
    "triviaqa": qa_f1_score,
    "samsum": rouge_score,
    "lsht": classification_score,
    "passage_retrieval_en": retrieval_score,
    "passage_count": count_score,
    "passage_retrieval_zh": retrieval_zh_score,
    "lcc": code_sim_score,
    "repobench-p": code_sim_score,
}


# --------------------------------------------------------------------------- #
# Loader                                                                       #
# --------------------------------------------------------------------------- #
def load(subset: str, fraction: float = 1.0, seed: int = 0, **kwargs: Any) -> List[Record]:
    """Load a single LongBench v1 task (``subset`` = task name)."""
    from datasets import load_dataset

    ds = load_dataset("Xnhyacinth/LongBench", subset, split="test")

    records: List[Record] = []
    for row in ds:
        answers = list(row.get("answers", []) or [])
        all_classes = row.get("all_classes")
        all_classes = list(all_classes) if all_classes is not None else None
        records.append(
            {
                "context": row["context"],
                "question": row["question"],
                "answer_prefix": row.get("answer_prefix", ""),
                "answer": answers,            # canonical schema: gold as a list
                "max_new_tokens": int(row["max_new_tokens"]),
                "task": row["task"],
                # aliases kept so the upstream scorer formula is identical:
                "answers": answers,
                "all_classes": all_classes,
                "length": row.get("length"),
            }
        )
    return subsample(records, fraction=fraction, seed=seed)


# --------------------------------------------------------------------------- #
# Scorer                                                                       #
# --------------------------------------------------------------------------- #
def _scorer(dataset, predictions, answers, all_classes):
    """Verbatim ``scorer`` from kvpress longbench/calculate_metrics."""
    total_score = 0.0
    for prediction, ground_truths in zip(predictions, answers):
        score = 0.0
        if dataset in ["trec", "triviaqa", "samsum", "lsht"]:
            prediction = prediction.lstrip().split("\n")[0]
        for ground_truth in ground_truths:
            score = max(score, dataset2metric[dataset](prediction.lstrip(), ground_truth, all_classes=all_classes))
        total_score += score
    return round(100 * total_score / len(predictions), 2)


def score(records: List[Record]) -> Dict[str, Any]:
    """Score a single-task LongBench batch. Returns ``{"score": value}``."""
    if not records:
        raise ValueError("longbench.score: empty record list")

    predictions = []
    answers = []
    for rec in records:
        if "predicted_answer" not in rec:
            raise KeyError("longbench.score: record missing 'predicted_answer'")
        predictions.append(rec["predicted_answer"])
        # prefer the alias ``answers`` (matches upstream); fall back to ``answer``.
        answers.append(rec.get("answers", rec.get("answer")))

    dataset = records[0]["task"]
    all_classes = records[0].get("all_classes")
    return {"score": _scorer(dataset, predictions, answers, all_classes)}


__all__ = ["load", "score", "dataset2metric"]
