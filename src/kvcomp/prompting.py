"""Engine-agnostic prompt construction (token-parity with all collected runs).

Extracted verbatim from the retired HF harness (engine/generate.py) so vLLM
runners build byte-identical prompts to every number in results/. Pure
tokenizer/text logic — no torch, no engine imports.
"""
from __future__ import annotations

import os
from typing import Any, List, Tuple


def build_prompt_texts(
    tok: Any,
    context: str,
    question: str,
    answer_prefix: str,
    enable_thinking: bool,
) -> Tuple[str, str]:
    """Replicate the kvpress pipeline preprocess: (context_text, question_text).

    ``context_text`` is the chat-templated context (user turn);
    ``question_text`` is ``question + question_suffix + answer_prefix`` where
    ``question_suffix`` is whatever the template appends after the user content.
    """
    answer_prefix = answer_prefix or ""
    if tok.chat_template is None:
        bos_token = getattr(tok, "bos_token", "") or ""
        context_text = bos_token + context
        question_suffix = "\n"  # separates the question from the answer
    else:
        separator = "#" * (len(context) + 10)
        templated = tok.apply_chat_template(
            [{"role": "user", "content": context + separator}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=enable_thinking,
        )
        context_text, question_suffix = templated.split(separator)

    question_text = question + question_suffix + answer_prefix
    return context_text, question_text


def truncate_ctx_ids(context_ids: List[int], max_context_length: int | None) -> List[int]:
    """Truncate templated-context token ids to ``max_context_length``.

    Default (KVCOMP_TRUNC_MODE unset / "head"): keep the FIRST N tokens — the
    kvpress pipeline behavior, byte-identical to all previously collected runs.

    KVCOMP_TRUNC_MODE=middle: the official LongBench-v2 protocol (THUDM
    pred.py): keep the first and last halves, drop the middle. Required to
    reproduce published LBv2 numbers (long items reference BOTH ends).
    """
    if max_context_length is None or len(context_ids) <= max_context_length:
        return context_ids
    if os.environ.get("KVCOMP_TRUNC_MODE", "head") == "middle":
        half = max_context_length // 2
        return context_ids[:half] + context_ids[-half:]
    return context_ids[:max_context_length]


def encode_prompt_ids(
    tok: Any,
    context: str,
    question: str,
    answer_prefix: str,
    enable_thinking: bool,
    max_context_length: int | None,
) -> List[int]:
    """Full prompt ids: truncated templated context + question suffix."""
    ctx_text, q_text = build_prompt_texts(
        tok, context, question, answer_prefix, enable_thinking)
    ctx_ids = tok.encode(ctx_text, add_special_tokens=False)
    ctx_ids = truncate_ctx_ids(ctx_ids, max_context_length)
    return ctx_ids + tok.encode(q_text, add_special_tokens=False)
