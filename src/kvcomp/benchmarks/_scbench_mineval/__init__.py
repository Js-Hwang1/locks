"""Vendored MInference SCBench eval helpers (prompt builder + scorer).

Self-contained, byte-faithful copy of the MINIMAL subset of
``third_party/MInference/scbench`` that ``kvcomp.benchmarks.scbench`` needs:
prompt construction (``create_multiturn_prompt`` / ``get_ground_truth`` /
``DATA_NAME_TO_MAX_NEW_TOKENS``) and scoring (``compute_scores`` / ``get_score``
/ ``Multiturnbench_to_Infinitebench``). Nothing here imports the ``minference``
package or anything from ``third_party/`` at runtime — this is the SCBench
analogue of the kvpress presses we vendored.

The scoring/prompt logic is copied unchanged so SCBench numbers reproduce; the
only edits are import hygiene (no ``minference`` dependency; heavy deps such as
rouge/jieba/tree_sitter/nltk/numpy stay lazy inside the functions that use them)
and fixing the benign ``re.split("\\s+")`` SyntaxWarnings with raw strings.

Re-exports the public names so callers can do
``from kvcomp.benchmarks._scbench_mineval import create_multiturn_prompt`` etc.
These re-exports are import-light (eval_utils/compute_scores only pull stdlib at
module import time).
"""
from __future__ import annotations

from .compute_scores import (
    Multiturnbench_to_Infinitebench,
    compute_scores,
    get_score,
)
from .eval_utils import (
    DATA_NAME_TO_MAX_NEW_TOKENS,
    create_multiturn_prompt,
    get_ground_truth,
)

__all__ = [
    "create_multiturn_prompt",
    "get_ground_truth",
    "DATA_NAME_TO_MAX_NEW_TOKENS",
    "compute_scores",
    "get_score",
    "Multiturnbench_to_Infinitebench",
]
