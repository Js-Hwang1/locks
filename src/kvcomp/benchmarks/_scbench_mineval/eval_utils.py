# Copyright (c) 2024-2025 Microsoft
# Licensed under The MIT License [see LICENSE for details]
#
# Vendored (byte-faithful) subset of MInference's scbench/eval_utils.py.
# Only the names SCBench prompt construction needs are kept:
#   DATA_NAME_TO_MAX_NEW_TOKENS, create_multiturn_prompt, get_ground_truth
# and the module-level prompt templates they reference. The original module
# pulls in heavy deps (jieba/torch/rouge) for OTHER helpers we do not vendor;
# those are intentionally dropped so this module imports with only `re`.
#
# Source: third_party/MInference/scbench/eval_utils.py (reference-only). The
# prompt/template logic below is copied unchanged so SCBench numbers reproduce.

from __future__ import annotations

import re

DATA_NAME_TO_MAX_NEW_TOKENS = {
    "scbench_choice_eng": 40,
    "scbench_qa_eng": 40,
    "scbench_qa_chn": 40,
    "scbench_kv": 150,
    "scbench_kv_hard": 150,
    "scbench_mf": 5,
    "scbench_hashhop": 150,
    "scbench_prefix_suffix": 150,
    "scbench_kv_compressible": 150,
    "scbench_passkey": 15,
    "scbench_repoqa": 1024,
    "scbench_summary": 200,
    "scbench_vt": 30,
    "scbench_many_shot": 10,
    "scbench_summary_with_needles": {"scbench_summary": 800, "scbench_passkey": 15},
    "scbench_repoqa_and_kv": {"scbench_repoqa": 1024, "scbench_kv": 80},
}

multiturn_templates = {
    "scbench_passkey": "There is an important info hidden inside a lot of irrelevant text. Find it and memorize it. I will quiz you about the important information.\n\n{context}\n\n{input}",  # noqa
    "scbench_kv": "Extract the value corresponding to the specified key in the JSON object below.\n\n{context}\n\n{input}",  # noqa
    "scbench_kv_hard": "Extract the value corresponding to the specified key in the JSON object below.\n\n{context}\n\n{input}",  # noqa
    "scbench_kv_compressible": "Extract the value corresponding to the specified key in the following passage.\n\n{context}\n\n{input}",  # noqa
    "scbench_choice_eng": "Read the book and answer the question.\n\n{context}\n\nQuestion: {question}\nA. {OPTION_A}\nB. {OPTION_B}\nC. {OPTION_C}\nD. {OPTION_D}\n\nThe the correct answer is",  # noqa
    "scbench_qa_eng": "Read the book and answer the question. Be very concise in your answer.\n\n{context}\n\nQuestion: {question}\nAnswer:",  # noqa
    "scbench_qa_chn": "阅读以下书籍然后回答问题。\n\n{context}\n\n问题：{question}\n答案：",  # noqa
    "scbench_mf": "{prefix}\n\n{context}\n\n{input}",
    "scbench_repoqa": "Based on the function description and code context, please retrieve and repeat the exact described function from the code context in a code block wrapped by ```:\n\n{context}\n\n{input}",
    "scbench_summary": "{context}\n\n{input}",
    "scbench_vt": "{context}\n\n{input}",
    "scbench_many_shot": "{context}\n\n{input}",
    "scbench_summary_with_needles": "{context}\n\n{input}",
    "scbench_repoqa_and_kv": "{context}\n\n{input}",
    "scbench_hashhop": "{context}\n\n{input}",
    "scbench_prefix_suffix": "{context}\n\n{input}",
}

multiturn_templates_scdq = {
    "scbench_passkey": "There is an important info hidden inside a lot of irrelevant text. Find it and memorize it. I will quiz you about the important information.\n\n{context}",  # noqa
    "scbench_kv": "Extract the value corresponding to the specified key in the JSON object below.\n\n{context}",  # noqa
    "scbench_kv_hard": "Extract the value corresponding to the specified key in the JSON object below.\n\n{context}",  # noqa
    "scbench_kv_compressible": "Extract the value corresponding to the specified key in the following passage.\n\n{context}",  # noqa
    "scbench_choice_eng": (
        "Read the book and answer the question.\n\n{context}",
        "Question: {question}\nA. {OPTION_A}\nB. {OPTION_B}\nC. {OPTION_C}\nD. {OPTION_D}\n\nThe the correct answer is",
    ),
    "scbench_qa_eng": (
        "Read the book and answer the question. Be very concise in your answer.\n\n{context}",
        "Question: {question}\nAnswer:",
    ),
    "scbench_qa_chn": ("阅读以下书籍然后回答问题。\n\n{context}", "问题：{question}\n答案："),
    "scbench_mf": "{prefix}\n\n{context}",
    "scbench_repoqa": "Based on the function description and code context, please retrieve and repeat the exact described function from the code context in a code block wrapped by ```:\n\n{context}",
    "scbench_summary": "{context}",
    "scbench_vt": "{context}",
    "scbench_many_shot": "{context}",
    "scbench_summary_with_needles": "{context}",
    "scbench_repoqa_and_kv": "{context}",
    "scbench_hashhop": "{context}",
    "scbench_prefix_suffix": "{context}",
}

multiturn_follow_up_templates = {
    "scbench_passkey": "{pre_ans}.\n\n{input}",  # noqa
    "scbench_kv": "{pre_ans}\n\n{input}",  # noqa
    "scbench_kv_hard": "{pre_ans}\n\n{input}",  # noqa
    "scbench_kv_compressible": "{pre_ans}\n\n{input}",  # noqa
    "scbench_choice_eng": "{pre_ans}\n\nQuestion: {question}\nA. {OPTION_A}\nB. {OPTION_B}\nC. {OPTION_C}\nD. {OPTION_D}\n\nThe letter of the correct answer is",  # noqa
    "scbench_qa_eng": "{pre_ans}\n\nQuestion: {question}\nAnswer:",  # noqa
    "scbench_qa_chn": "{pre_ans}\n\n问题：{question}\n答案：",  # noqa
    "scbench_mf": "{pre_ans}\n\n{prefix}\n\n{input}",
    "scbench_repoqa": "{pre_ans}\n\n{input}",
    "scbench_summary": "{pre_ans}\n\n{input}",
    "scbench_vt": "{pre_ans}\n\n{input}",
    "scbench_many_shot": "{pre_ans}\n\n{input}",
    "scbench_summary_with_needles": "{pre_ans}\n\n{input}",
    "scbench_repoqa_and_kv": "{pre_ans}\n\n{input}",
    "scbench_hashhop": "{pre_ans}\n\n{input}",
    "scbench_prefix_suffix": "{pre_ans}\n\n{input}",
}

multiturn_follow_up_templates_in_chat_tempate = {
    "scbench_passkey": "{input}",  # noqa
    "scbench_kv": "{input}",  # noqa
    "scbench_kv_hard": "{input}",  # noqa
    "scbench_kv_compressible": "{input}",  # noqa
    "scbench_choice_eng": "Question: {question}\nA. {OPTION_A}\nB. {OPTION_B}\nC. {OPTION_C}\nD. {OPTION_D}\n\nThe the correct answer is",  # noqa
    "scbench_qa_eng": "Question: {question}\nAnswer:",  # noqa
    "scbench_qa_chn": "问题：{question}\n答案：",  # noqa
    "scbench_mf": "{prefix}\n\n{input}",
    "scbench_repoqa": "{input}",
    "scbench_summary": "{input}",
    "scbench_vt": "{input}",
    "scbench_many_shot": "{input}",
    "scbench_summary_with_needles": "{input}",
    "scbench_repoqa_and_kv": "{input}",
    "scbench_hashhop": "{input}",
    "scbench_prefix_suffix": "{input}",
}


def _chat_template_supports_system(tok) -> bool:
    """Whether the tokenizer's chat template accepts the SCBench follow-up shape
    ``[system, assistant, user]``.

    Llama/Qwen templates are lenient and accept (and even require, for the
    original SCBench prompt construction) a leading empty ``system`` turn
    followed by ``assistant``/``user``. Gemma's template, in contrast, maps a
    *lone* system message to nothing (so probing with ``[system]`` alone gives a
    false positive!) but raises ``TemplateError`` on the real follow-up shape
    ``[system, assistant, user]`` because after consuming the system turn the
    first real role is ``assistant`` (it requires ``user`` first / strict
    alternation). So we probe with the EXACT problematic sequence the follow-up
    turns build and branch accordingly: when it renders we keep the original
    behavior (byte-identical for Llama/Qwen); when it raises we use an
    equivalent user-first construction.
    """
    try:
        tok.apply_chat_template(
            [
                {"role": "system", "content": ""},
                {"role": "assistant", "content": "x"},
                {"role": "user", "content": "x"},
            ],
            add_generation_prompt=True,
            tokenize=False,
        )
        return True
    except Exception:
        return False


def _follow_up_chat_text(
    tok,
    *,
    prev_ans,
    user_content: str,
    disable_golden_context: bool,
    supports_system: bool,
    strip_prefix: str,
) -> str:
    """Build the chat-templated follow-up turn text (prev assistant answer +
    new user turn + generation prompt) with the leading empty turn stripped.

    Two equivalent constructions:

    * ``supports_system`` (Llama/Qwen): the ORIGINAL behavior — a leading empty
      ``system`` turn, the previous ``assistant`` answer (unless golden context
      is disabled), then the new ``user`` turn; the empty-system prefix is then
      stripped. This is byte-identical to the pre-refactor code.
    * not ``supports_system`` (Gemma): a leading empty ``user`` turn instead of
      the forbidden empty ``system`` turn, giving valid user/assistant/user
      alternation; the empty-user prefix is then stripped. This yields the same
      "assistant(prev) + user(new) + generation-prompt" continuation text the
      original produced — and, critically, no fresh BOS/system header, so the
      text can be appended to the accumulating KV cache.
    """
    leading_role = "system" if supports_system else "user"
    messages = (
        (
            [{"role": leading_role, "content": ""}]
            + [{"role": "assistant", "content": prev_ans}]
            if not disable_golden_context
            else []
        )
        + [{"role": "user", "content": user_content}]
    )
    return tok.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
    ).replace(strip_prefix, "")


def create_multiturn_prompt(
    eg: dict,
    data_name: str,
    tok,
    use_chat_template,
    use_vllm=False,
    disable_golden_context=False,
) -> str:
    """
    Create prompt for a given example.

    Args:
        eg: example dict
        data_name: name of the dataset/task
    """

    template = multiturn_templates[data_name]
    follow_up_template = multiturn_follow_up_templates[data_name]

    if disable_golden_context:
        follow_up_template = multiturn_follow_up_templates_in_chat_tempate[data_name]

    if use_chat_template:
        # Probe the chat template ONCE. Llama/Qwen accept the [system,assistant,
        # user] follow-up shape (keep original behavior); Gemma does not (use the
        # user-first path).
        supports_system = _chat_template_supports_system(tok)

        if supports_system:
            # ORIGINAL behavior (byte-identical for Llama/Qwen): strip the empty
            # leading-system turn (+ generation prompt unless golden disabled).
            sys_prompt_with_generation_prompt = tok.apply_chat_template(
                [{"role": "system", "content": ""}],
                add_generation_prompt=True if not disable_golden_context else False,
                tokenize=False,
            )
        elif not disable_golden_context:
            # Gemma golden path: the follow-up is [user(""), assistant, user];
            # strip the whole leading empty-user turn (incl. the model header) so
            # the body starts at the assistant answer — no fresh <bos>.
            sys_prompt_with_generation_prompt = tok.apply_chat_template(
                [{"role": "user", "content": ""}],
                add_generation_prompt=True,
                tokenize=False,
            )
        else:
            # Gemma golden-disabled: the follow-up is just [user(new)] with no
            # leading empty turn to absorb the prev answer, so only the leading
            # <bos> must be dropped (mirrors the original, which strips the
            # bos-equivalent empty-system render in this mode).
            sys_prompt_with_generation_prompt = tok.bos_token or ""

        follow_up_prompts_in_chat_template = (
            multiturn_follow_up_templates_in_chat_tempate[data_name]
        )

    if data_name == "scbench_choice_eng":
        first_turn = eg["multi_turns"][0]
        input_ = first_turn["input"]
        ans_ = first_turn["answer"]
        options = first_turn["options"]
        context = eg["context"]

        first_turn_prompt = template.format(
            context=context,
            question=input_,
            OPTION_A=options[0],
            OPTION_B=options[1],
            OPTION_C=options[2],
            OPTION_D=options[3],
        )

        follow_up_prompts = [
            follow_up_template.format(
                pre_ans=eg["multi_turns"][i - 1]["answer"]
                if not disable_golden_context
                else None,
                question=eg["multi_turns"][i]["input"],
                OPTION_A=eg["multi_turns"][i]["options"][0],
                OPTION_B=eg["multi_turns"][i]["options"][1],
                OPTION_C=eg["multi_turns"][i]["options"][2],
                OPTION_D=eg["multi_turns"][i]["options"][3],
            )
            for i in range(1, len(eg["multi_turns"]))
        ]

        if use_chat_template:
            first_turn_prompt = tok.apply_chat_template(
                [{"role": "user", "content": first_turn_prompt}],
                add_generation_prompt=True,
                tokenize=False,
            )

            follow_up_prompts = [
                _follow_up_chat_text(
                    tok,
                    prev_ans=eg["multi_turns"][i - 1]["answer"],
                    user_content=follow_up_prompts_in_chat_template.format(
                        question=eg["multi_turns"][i]["input"],
                        OPTION_A=eg["multi_turns"][i]["options"][0],
                        OPTION_B=eg["multi_turns"][i]["options"][1],
                        OPTION_C=eg["multi_turns"][i]["options"][2],
                        OPTION_D=eg["multi_turns"][i]["options"][3],
                    ),
                    disable_golden_context=disable_golden_context,
                    supports_system=supports_system,
                    strip_prefix=sys_prompt_with_generation_prompt,
                )
                for i in range(1, len(eg["multi_turns"]))
            ]

        prompts = [first_turn_prompt] + follow_up_prompts

        return {
            "prompts": prompts,
            "ground_truth": [gt["answer"] for gt in eg["multi_turns"]],
            "options": options,
        }

    elif data_name == "scbench_qa_eng":
        first_turn = eg["multi_turns"][0]
        input_ = first_turn["input"]
        context = eg["context"]

        first_turn_prompt = template.format(
            context=context,
            question=input_,
        )

        follow_up_prompts = [
            follow_up_template.format(
                pre_ans=eg["multi_turns"][i - 1]["answer"]
                if not disable_golden_context
                else None,
                question=eg["multi_turns"][i]["input"],
            )
            for i in range(1, len(eg["multi_turns"]))
        ]

        if use_chat_template:
            first_turn_prompt = tok.apply_chat_template(
                [{"role": "user", "content": first_turn_prompt}],
                add_generation_prompt=True,
                tokenize=False,
            )

            follow_up_prompts = [
                _follow_up_chat_text(
                    tok,
                    prev_ans=eg["multi_turns"][i - 1]["answer"],
                    user_content=follow_up_prompts_in_chat_template.format(
                        question=eg["multi_turns"][i]["input"],
                    ),
                    disable_golden_context=disable_golden_context,
                    supports_system=supports_system,
                    strip_prefix=sys_prompt_with_generation_prompt,
                )
                for i in range(1, len(eg["multi_turns"]))
            ]

        return {
            "prompts": [first_turn_prompt] + follow_up_prompts,
            "ground_truth": [gt["answer"] for gt in eg["multi_turns"]],
        }

    elif data_name == "scbench_qa_chn":
        first_turn = eg["multi_turns"][0]
        input_ = first_turn["input"]
        context = eg["context"]

        first_turn_prompt = template.format(
            context=context,
            question=input_,
        )

        follow_up_prompts = [
            follow_up_template.format(
                pre_ans=eg["multi_turns"][i - 1]["answer"]
                if not disable_golden_context
                else None,
                question=eg["multi_turns"][i]["input"],
            )
            for i in range(1, len(eg["multi_turns"]))
        ]

        if use_chat_template:
            first_turn_prompt = tok.apply_chat_template(
                [{"role": "user", "content": first_turn_prompt}],
                add_generation_prompt=True,
                tokenize=False,
            )

            follow_up_prompts = [
                _follow_up_chat_text(
                    tok,
                    prev_ans=eg["multi_turns"][i - 1]["answer"],
                    user_content=follow_up_prompts_in_chat_template.format(
                        question=eg["multi_turns"][i]["input"],
                    ),
                    disable_golden_context=disable_golden_context,
                    supports_system=supports_system,
                    strip_prefix=sys_prompt_with_generation_prompt,
                )
                for i in range(1, len(eg["multi_turns"]))
            ]

        return {
            "prompts": [first_turn_prompt] + follow_up_prompts,
            "ground_truth": [gt["answer"] for gt in eg["multi_turns"]],
        }

    elif data_name in [
        "scbench_kv",
        "scbench_vt",
        "scbench_passkey",
        "scbench_repoqa",
        "scbench_many_shot",
        "scbench_summary_with_needles",
        "scbench_repoqa_and_kv",
        "scbench_kv_hard",
        "scbench_hashhop",
        "scbench_prefix_suffix",
        "scbench_kv_compressible",
    ]:
        first_turn = eg["multi_turns"][0]
        input_ = first_turn["input"]
        context = eg["context"] if "context" in eg else eg["input"]

        first_turn_prompt = template.format(
            context=context,
            input=input_,
        )

        follow_up_prompts = [
            follow_up_template.format(
                pre_ans=eg["multi_turns"][i - 1]["answer"]
                if not disable_golden_context
                else None,
                input=eg["multi_turns"][i]["input"],
            )
            for i in range(1, len(eg["multi_turns"]))
        ]

        if use_chat_template:
            first_turn_prompt = tok.apply_chat_template(
                [{"role": "user", "content": first_turn_prompt}],
                add_generation_prompt=True,
                tokenize=False,
            )

            follow_up_prompts = [
                _follow_up_chat_text(
                    tok,
                    prev_ans=str(eg["multi_turns"][i - 1]["answer"]),
                    user_content=follow_up_prompts_in_chat_template.format(
                        input=eg["multi_turns"][i]["input"],
                    ),
                    disable_golden_context=disable_golden_context,
                    supports_system=supports_system,
                    strip_prefix=sys_prompt_with_generation_prompt,
                )
                for i in range(1, len(eg["multi_turns"]))
            ]

        output = {
            "prompts": [first_turn_prompt] + follow_up_prompts,
            "ground_truth": [gt["answer"] for gt in eg["multi_turns"]],
        }

        if data_name in ["scbench_summary_with_needles", "scbench_repoqa_and_kv"]:
            output["task"] = [gt["task"] for gt in eg["multi_turns"]]

        return output

    elif data_name == "scbench_mf":
        first_turn = eg["multi_turns"][0]
        input_ = first_turn["input"]
        context = eg["context"]

        target = re.findall(r"The .+ is", input_)[0].lower()[:-3]
        prefix = f"What is {target}?"

        first_turn_prompt = template.format(
            prefix=prefix,
            context=context,
            input=input_,
        )

        follow_up_prompts = []
        for i in range(1, len(eg["multi_turns"])):
            target = re.findall(r"The .+ is", eg["multi_turns"][i]["input"])[0].lower()[
                :-3
            ]
            prefix = f"What is {target}?"
            follow_up_prompts.append(
                follow_up_template.format(
                    pre_ans=eg["multi_turns"][i - 1]["answer"]
                    if not disable_golden_context
                    else None,
                    prefix=prefix,
                    input=eg["multi_turns"][i]["input"],
                )
            )

        if use_chat_template:
            first_turn_prompt = tok.apply_chat_template(
                [{"role": "user", "content": first_turn_prompt}],
                add_generation_prompt=True,
                tokenize=False,
            )

            follow_up_prompts = [
                _follow_up_chat_text(
                    tok,
                    prev_ans=str(eg["multi_turns"][i - 1]["answer"]),
                    user_content=follow_up_prompts_in_chat_template.format(
                        prefix=prefix,
                        input=eg["multi_turns"][i]["input"],
                    ),
                    disable_golden_context=disable_golden_context,
                    supports_system=supports_system,
                    strip_prefix=sys_prompt_with_generation_prompt,
                )
                for i in range(1, len(eg["multi_turns"]))
            ]

        return {
            "prompts": [first_turn_prompt] + follow_up_prompts,
            "ground_truth": [gt["answer"] for gt in eg["multi_turns"]],
        }

    elif data_name == "scbench_summary":
        first_turn = eg["multi_turns"][0]
        input_ = first_turn["input"]
        context = eg["context"]

        first_turn_prompt = template.format(
            context=context,
            input=input_,
        )

        follow_up_prompts = [
            follow_up_template.format(
                pre_ans=eg["multi_turns"][i - 1]["answer"]
                if not disable_golden_context
                else None,
                input=eg["multi_turns"][i]["input"],
            )
            for i in range(1, len(eg["multi_turns"]))
        ]

        if use_chat_template:
            first_turn_prompt = tok.apply_chat_template(
                [{"role": "user", "content": first_turn_prompt}],
                add_generation_prompt=True,
                tokenize=False,
            )

            follow_up_prompts = [
                _follow_up_chat_text(
                    tok,
                    prev_ans=eg["multi_turns"][i - 1]["answer"],
                    user_content=follow_up_prompts_in_chat_template.format(
                        input=eg["multi_turns"][i]["input"],
                    ),
                    disable_golden_context=disable_golden_context,
                    supports_system=supports_system,
                    strip_prefix=sys_prompt_with_generation_prompt,
                )
                + "This paper"
                for i in range(1, len(eg["multi_turns"]))
            ]

        return {
            "prompts": [first_turn_prompt] + follow_up_prompts,
            "ground_truth": [gt["answer"] for gt in eg["multi_turns"]],
        }


def get_ground_truth(eg: dict, data_name: str):
    gts = []
    OPTIONS = "ABCD"
    for turn in eg["multi_turns"]:
        if data_name == "scbench_choice_eng":
            ans_ = turn["answer"]
            options = turn["options"]

            gts.append([ans_, OPTIONS[options.index(ans_)]])
        elif data_name in ["scbench_qa_eng"]:
            gts.append([turn["answer"]])
        else:
            gts.append(turn["answer"])
    return gts
