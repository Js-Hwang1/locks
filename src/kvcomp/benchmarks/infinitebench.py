"""InfiniteBench (∞Bench) -- single-task loader + vendored scorer.

Loader
------
``subset`` is an InfiniteBench task name (one of the 12 tasks in ``ALL_TASKS``,
e.g. ``"passkey"``, ``"kv_retrieval"``, ``"longbook_qa_eng"``). Records come
from the per-task JSON-lines files published at ``xinrongzhang2022/InfiniteBench``
(one ``<task>.jsonl`` per task; fields ``id / context / input / answer /
options``). We read the LOCAL copy at::

    $KVCOMP_DATA_DIR/infinitebench/<task>.jsonl

first (the RULER-style local-data convention, see ruler.py), and fall back to a
one-file ``huggingface_hub.hf_hub_download`` of that task's jsonl when the local
file is absent. Reading is line-by-line ``json.loads`` (the official
``iter_jsonl``), NOT ``datasets.load_dataset`` -- ∞Bench's per-task ``answer`` /
``options`` types are heterogeneous (str / int / float / list) and Arrow schema
inference mangles them; line-wise json is byte-faithful to the upstream harness.

Each record is mapped to our canonical schema (base.py). The prompt is produced
by the VERBATIM official ``create_prompt`` (below) using the ∞Bench template set
the official ``MODEL_TO_PROMPT_TEMPLATE`` assigns to the ChatGLM family
(``chatglm3 -> yarn_mistral_templates``); GLM-4-9B-chat-1M is that family's
successor. We then split the single official prompt string at the (unique, long)
``eg["context"]`` occurrence into our ``context`` (compressible: instruction
preamble + book/text) and ``question`` (the trailing query + generation cue),
with ``answer_prefix=""``. Because ``build_prompt_texts`` re-concatenates
``context`` then ``question`` inside one user turn, the assembled user message is
byte-identical to the official ``create_prompt`` output -- the split is only
about WHICH span the compressor sees, and does not change FullKV tokens.
``max_new_tokens`` is the official ``DATA_NAME_TO_MAX_NEW_TOKENS`` value; ∞Bench
contexts are 100-200K tokens and are NEVER truncated in the loader (truncation
is the engine's job, see the runner).

Scorer
------
Copied (cleaned) VERBATIM from the official
``OpenBMB/InfiniteBench/src/compute_scores.py`` (the ``get_score_one_*`` family:
passkey / number_string / kv_retrieval EM-style; longbook_qa_eng[/chn] token-F1;
longbook_sum_eng rougeLsum via HF ``evaluate``; longbook_choice_eng /
code_debug letter-EM; longdialogue_qa_eng name-in-pred; math_find / math_calc
numeric) plus the exact aggregation ``sum(scores)/len(scores)``. All records in
one ``score`` call belong to ONE task. We report both the upstream fraction
(``accuracy``) and, for consistency with longbench.py / ruler.py, that fraction
times 100 as ``score``.
"""
from __future__ import annotations

import json
import os
import re
import string
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from kvcomp.benchmarks.base import Record, sample_n, subsample


# The 12 ∞Bench tasks (order == official compute_scores.ALL_TASKS).
ALL_TASKS = [
    "passkey",
    "number_string",
    "kv_retrieval",
    "longdialogue_qa_eng",
    "longbook_sum_eng",
    "longbook_choice_eng",
    "longbook_qa_eng",
    "longbook_qa_chn",
    "math_find",
    "math_calc",
    "code_run",
    "code_debug",
]

# GLM-4-9B-chat-1M uses the ChatGLM family; the official mapping routes chatglm3
# to yarn_mistral_templates. Override via KVCOMP_INFINITEBENCH_TEMPLATE.
DEFAULT_TEMPLATE_MODEL = "chatglm3"


# --------------------------------------------------------------------------- #
# Prompt templates (VERBATIM from OpenBMB/InfiniteBench src/prompt.py)         #
# --------------------------------------------------------------------------- #
gpt4_templates = {
    "passkey": "There is an important info hidden inside a lot of irrelevant text. Find it and memorize them. I will quiz you about the important information there.\n\n{context}\n\n{input}",  # noqa
    "number_string": "There is an important info hidden inside a lot of irrelevant text. Find it. I will quiz you about the important information there.\n\n{context}\n\n{input}",  # noqa
    "kv_retrieval": "Extract the value corresponding to the specified key in the JSON object below.\n\n{context}\n\n{input}",  # noqa
    "longbook_qa_eng": "Read the book below and answer a question.\n\n{context}\n\nQuestion: {question}\n\nBe very concise.",  # noqa
    "longbook_choice_eng": "Read the book and answer the question.\n\n{context}\n\nQuestion: {question}\n\nOnly one of the following options is correct, tell me the answer using one single letter (A, B, C, or D). Don't say anything else.\nA. {OPTION_A}\nB. {OPTION_B}\nC. {OPTION_C}\nD. {OPTION_D}",  # noqa
    "longbook_sum_eng": "Summarize the following book.\n\n{context}",  # noqa
    "longbook_qa_chn": "请根据以下书籍回答我的问题。\n\n{context}\n\n问题：{question}\n请尽量简短地回答。",  # noqa
    "math_find": "{prefix}\n\n{context}\n\n{input}",
    "math_calc": "Compute the intermediate values in the following long expression.\n\n{context}",  # noqa
    "code_run": "Following is a set of Python functions. There is a function called named {func}.\n\n{context}\n\nPlease give me the exact number of the return value of {func_call}. Be concise. Your response must end with the final returned value.",  # noqa
    "code_debug": "There is ONLY ONE function in the large project that is deliberately made to include an obvious error. Please find the function that contains the most obvious errors. I will give you four options to narrow your scope. You can inspect the options and think. Eventually, tell me the answer using one single letter (A, B, C, or D).\n\n{context}\n\nWhich funtion has deliberate error?\nA. {OPTION_A}\nB. {OPTION_B}\nC. {OPTION_C}\nD. {OPTION_D}\n\nYou should first find the functions in the options. Repeat their content, inspect through code, and at last give me your answer for the function that has the deliberate and obvious error in A, B, C, or D.",  # noqa
    "longdialogue_qa_eng": "Below is a dialogue script where one random occurrence of a character name is replaced with \"$$MASK$$\", and you should try to guess who that character is.\n\nThe dialogue:\n\n---\n\n{context}\n\n---\n\nEnd of dialogue.\n\nWhich character is most likely \"$$MASK$$\"? Just say the name used by the scriptwriter (before the colon marks) of one single character and nothing else.",  # noqa
}

yarn_mistral_templates = {
    "passkey": "There is an important info hidden inside a lot of irrelevant text. Find it and memorize it. I will quiz you about the important information.\n\n{context}\n\n{input}\n\nThe pass key is",  # noqa
    "number_string": "There is an important info hidden inside a lot of irrelevant text. Find it. I will quiz you about the important information there.\n\n{context}\n\n{input}\n\nThe sequence of digits is",  # noqa
    "kv_retrieval": "Extract the value corresponding to the specified key in the JSON object below.\n\n{context}\n\n{input}",  # noqa
    "longbook_sum_eng": "Summarize the book below.\n\n{context}\n\nSummary:",  # noqa
    "longbook_choice_eng": "Read the book and answer the question.\n\n{context}\n\nQuestion: {question}\nA. {OPTION_A}\nB. {OPTION_B}\nC. {OPTION_C}\nD. {OPTION_D}\n\nThe letter of the correct answer is",  # noqa
    "longbook_qa_eng": "Read the book and answer the question. Be very concise in your answer.\n\n{context}\n\nQuestion: {question}\nAnswer:",  # noqa
    "longbook_qa_chn": "阅读以下书籍然后回答问题。\n\n{context}\n\n问题：{question}\n答案：",  # noqa
    "math_find": "{prefix}\n\n{context}\n\n{input}",
    "math_calc": "Let us calculate the intermediate values of an expression.\n\nExpression: 1 + 3 + 4\nValues: [1, 4, 8]\n\nExpression: 8 - 3 + 2 - 4\nValues: [8, 5, 7, 3]\n\nExpression: {context}\nValues:",  # noqa
    "code_run": "There is a function called {func} in the following Python code.\n\n{context}\n\nPlease compute the exact value of {func_call}. The value of {func_call} is",  # noqa
    "code_debug": "Following is a Python code where exactly one of the functions/methods has a deliberate error that makes it crash.\n\n{context}\n\nOptions:\nA. {OPTION_A}\nB. {OPTION_B}\nC. {OPTION_C}\nD. {OPTION_D}\n\nThe correct option is:",  # noqa
    "longdialogue_qa_eng": "Below is a dialogue script where one random occurrence of a character name is replaced with \"$$MASK$$\", and you should try to guess who that character is.\n\n{context}\n\nThe name that has been replaced with $$MASK$$ is likely",  # noqa
}

claude2_templates = {
    "passkey": "There is an important info hidden inside a lot of irrelevant text. Find it and memorize them. I will quiz you about the important information there.\n\n{context}\n{input}\nThe pass key is",
    "number_string": "There is an important info hidden inside a lot of irrelevant text. Find it. I will quiz you about the important information there.\n\n{context}\n{input}\nThe sequence of digits is",  # noqa
    "kv_retrieval": "There is an important info hidden inside a lot of irrelevant text. Find it. I will quiz you about the important information there.\n\n{context}\n{input}",
    "longbook_sum_eng": "Summarize the following book.\n\n{context}",  # noqa
    "longbook_choice_eng": "Read the book and answer the question.\n\n{context}\n\nQuestion: {question}\n\nOnly one of the following options is correct, tell me the answer using one single letter (A, B, C, or D). Don't say anything else.\nA. {OPTION_A}\nB. {OPTION_B}\nC. {OPTION_C}\nD. {OPTION_D}",  # noqa
    "longbook_qa_eng": "Read the novel below and answer a question:\n\n{context}\n\n{input}\nPlease answer as short as possible. The answer is: ",  # noqa
    "longbook_qa_chn": "请根据以下书籍回答我的问题。\n\n{context}\n\n问题：{question}\n请尽量简短地回答。",  # noqa
    "math_find": "{prefix}\n\n{context}\n\n{input}",
    "math_calc": "Let us calculate the intermediate values of an expression.\nExpression: 1 + 3 + 4\nValues: [1, 4, 8]\n\nExpression: 8 - 3 + 2 - 4\nValues: [8, 5, 7, 3]\n\nExpression: {context}\nValues:",  # noqa
    "code_run": "In the file functions_module.py, there is a function called ${func}.\n\n\nHere is the content of functions_module.py:\n{context}\n\nPlease give me the exact number of the return value of {func_call}. Your response should end with the sentence \'The return value is:\'.",  # noqa
    "code_debug": "There is ONLY ONE function in the large project that is deliberately made to include an obvious error. Please find the function that contains the most obvious errors. I will give you four options to narrow your scope. You can inspect through the options and think. Eventually, tell me the answer using one single letter (A, B, C, or D).\n\n{context}\n\nWhich funtion has deliberate error?\nA. {OPTION_A}\nB. {OPTION_B}\nC. {OPTION_C}\nD. {OPTION_D}\n\nYou should first find the functions in the options. Repeat their content, inspect through code, and at last give me your answer for the function that has the deliberate and obvious error in A, B, C, or D.",  # noqa
    "longdialogue_qa_eng": "Below is a dialogue script where one random occurrence of a character name is replaced with \"$$MASK$$\", and you should try to guess who that character is.\n\nThe dialogue:\n\n---\n\n{context}\n\n---\n\nEnd of dialogue.\n\nWhich character is most likely \"$$MASK$$\"? Just say the name used by the scriptwriter (before the colon marks) of one single character and nothing else.",  # noqa
}

kimi_templates = {
    "passkey": "There is an important info hidden inside a lot of irrelevant text. Find it and memorize them. I will quiz you about the important information there.\n\n{context}\n{input}\nThe pass key is",  # noqa
    "number_string": "There is an important info hidden inside a lot of irrelevant text. Find it. I will quiz you about the important information there.\n\n{context}\n{input}\nThe sequence of digits is",  # noqa
    "kv_retrieval": "Extract the value corresponding to the specified key in the JSON object below.\n\n{context}\n{input}",  # noqa
    "longbook_sum_eng": "Summarize the book below:\n\n{file:{context}}",  # noqa
    "longbook_choice_eng": "Read the book and answer the question.\n\nQuestion: {question}\n\nOnly one of the following options is correct, tell me the answer using one single letter (A, B, C, or D). Don't say anything else.\nA. {OPTION_A}\nB. {OPTION_B}\nC. {OPTION_C}\nD. {OPTION_D}" + "{file:{document}}",  # noqa
    "longbook_qa_eng": "Read the book below and answer a question.\n\nQuestion: {question}\n\nBe very concise." + "{file:{context}}",  # noqa
    "longbook_qa_chn": "阅读以下书籍然后回答问题。\n\n问题：{question}\n答案：" + "{file:{context}}",  # noqa
    "math_find": "{prefix}\n\n{context}\n\n{input}",
    "math_calc": "Let us calculate the intermediate values of an expression.\nExpression: 1 + 3 + 4\nValues: [1, 4, 8]\n\nExpression: 8 - 3 + 2 - 4\nValues: [8, 5, 7, 3]\n\nExpression: {context}\nValues:",  # noqa
    "code_run": "In the file functions_module.py, there is a function called ${func}.\n\n\nHere is the content of functions_module.py:\n\nPlease give me the exact number of the return value of ${func_call}. Your response should end with the sentence 'The return value is:'." + "{context}",  # noqa
    "code_debug": "Below is a code repository where there is one single function with bugs that causes an error. Please tell me the name of that function.\nWhich function has bugs? Give me the final answer in this format: \"[FINAL ANSWER: XXX]\". Don't say anything else." + "{fcontext}",  # noqa
    "longdialogue_qa_eng": "Below is a dialogue script where one random occurrence of a character name is replaced with \"$$MASK$$\", and you should try to guess who that character is. Give me the answer using the name before the colons, don't say anything else.\n\n{context}",  # noqa
}

MODEL_TO_PROMPT_TEMPLATE = {
    "gpt4": gpt4_templates,
    "claude2": claude2_templates,
    "kimi": kimi_templates,
    "yarn-mistral": yarn_mistral_templates,
    "yi-6b-200k": yarn_mistral_templates,
    "yi-34b-200k": yarn_mistral_templates,
    "chatglm3": yarn_mistral_templates,
}

# Official per-task generation budgets (VERBATIM from eval_utils.py).
DATA_NAME_TO_MAX_NEW_TOKENS = {
    "passkey": 6,
    "number_string": 12,
    "kv_retrieval": 50,
    "longbook_sum_eng": 1200,
    "longbook_choice_eng": 40,
    "longbook_qa_eng": 40,
    "longbook_qa_chn": 40,
    "longdialogue_qa_eng": 40,
    "math_find": 3,
    "math_calc": 30000,
    "code_run": 5,
    "code_debug": 5,
}

# GLM-verbosity generation-budget override (DISCLOSED, does not touch the upstream
# table above). GLM-4-9B-Chat echoes the query key before the answer ("the value
# for <36-char key> is <36-char UUID>"), so the upstream kv_retrieval budget (50)
# and number_string budget (12) truncate the answer mid-string -> FullKV AND every
# compressed config score ~0, making the metric unusable. Measured: kv_retrieval
# 0.0@50 -> 86.67@80; number_string 93.3@12 (1 clipped 10-digit value) -> ~100@80.
# max_new_tokens is a GENERATION budget (independent of KV compression), so this
# is applied equally to FullKV and every method -> fair for the comparison.
# Opt out with KVCOMP_INFINITEBENCH_NO_MAXNEW_OVERRIDE=1 (pure upstream budgets).
MAXNEW_GLM_OVERRIDE = {
    "kv_retrieval": 80,    # 36-char UUID value + GLM key-echo (upstream 50 clips it: 0->86.7@n15/32@n50)
    "number_string": 80,   # 10-12 digit value + GLM echo (upstream 12 clips: 93.3->100)
    # GLM prefixes a verbose CoT/preamble before the answer on the short-output tasks,
    # so the tiny upstream budgets truncate the answer -> zero FullKV AND every method.
    # Measured true ceilings at these budgets: code_debug 8->34, code_run 0->4, math_find 28->30.
    "code_debug": 40,      # "Based on the provided..." preamble before the letter (upstream 5)
    "code_run": 512,       # GLM reasons through the code before the return value (upstream 5)
    "math_find": 20,       # "To find..." reasoning before the number (upstream 3)
    # passkey escaped this list until 2026-07-22 because FullKV scored 100.00 and
    # looked healthy: FullKV answers tersely ("\n23679", ~4 tok) and fits upstream's
    # 6-token cap, but a sparse method shifts GLM to a preamble ("\nThe pass key is ")
    # that the cap clips BEFORE the digits. Measured at cap 6: FullKV clipped 0/50 vs
    # LOCKS 11/50, worth -22 points and FLAT across an 8x budget range (the tell -- a
    # real retrieval failure scales with budget). max_new is a GENERATION budget,
    # independent of KV compression and applied equally to every method, so raising it
    # is fair; it is disclosed as the GLM-verbosity adjustment with the others.
    # Ceiling at cap 6 preserved under tag fullkv-mnt6.
    "passkey": 32,         # "The pass key is <5 digits>" + preamble (upstream 6)
}


# --------------------------------------------------------------------------- #
# Prompt / answer construction (VERBATIM from eval_utils.py; create_prompt's   #
# unused ``data_dir`` is made optional -- yarn_mistral has no file: templates) #
# --------------------------------------------------------------------------- #
def create_prompt(eg: dict, data_name: str, model_name: Optional[str], data_dir=None) -> str:
    """Create prompt for a given example (official create_prompt)."""
    if data_dir is not None:
        data_dir = Path(data_dir)

    # Directly use the appropriate template if the model_name is provided.
    if model_name and model_name in MODEL_TO_PROMPT_TEMPLATE:
        templates = MODEL_TO_PROMPT_TEMPLATE[model_name]
        template = templates[data_name]
    else:
        # If no model-specific template, return a basic prompt or handle differently.
        return eg["context"]

    # Now create the prompt based on the template and task data
    if data_name == "code_run":
        find_result = re.findall(r"func_[0-9]+\(\-?[0-9]+\)", eg['input'])
        func_call = find_result[0]
        func = func_call.split("(")[0]
        return template.format(
            func=func,
            func_call=func_call,
            context=eg["context"],
        )
    elif data_name in ["code_debug", "code_debug_qa"]:
        code = eg["context"]
        if data_name == "code_debug":
            return template.format(
                context=code,
                OPTION_A=eg["options"][0],
                OPTION_B=eg["options"][1],
                OPTION_C=eg["options"][2],
                OPTION_D=eg["options"][3],
            )
        return template.format(context=code)
    elif data_name == "longdialogue_qa_eng":
        script = eg["context"]
        prompt = template.format(context=script)
        return prompt
    elif data_name in [
        "longbook_choice_eng",
        "longbook_qa_eng",
        "longbook_sum_eng",
        "longbook_qa_chn",
    ]:
        book = eg["context"]
        if data_name == "longbook_choice_eng":
            return template.format(
                question=eg["input"],
                context=book,
                OPTION_A=eg["options"][0],
                OPTION_B=eg["options"][1],
                OPTION_C=eg["options"][2],
                OPTION_D=eg["options"][3],
            )
        elif data_name == "longbook_qa_eng":
            return template.format(
                question=eg["input"],
                context=book,
            )
        elif data_name == "longbook_sum_eng":
            return template.format(context=book)
        elif data_name == "longbook_qa_chn":
            return template.format(
                question=eg["input"],
                context=book,
            )
        else:
            raise ValueError
    elif data_name == "math_calc":
        return template.format(context=eg["context"])
    elif data_name == "math_find":
        prompt = eg['input']
        context = eg['context']
        find_result = re.findall(r"The .+ of", prompt)
        assert find_result, f"Cannot find the target number in {prompt}"
        target_number = find_result[0].lower()[:-3]
        prefix = f"What is {target_number} in the following list?"
        return template.format(
            prefix=prefix,
            context=context,
            input=prompt,
        )

    # Default behavior if content key exists
    if "content" in eg:
        content = eg["content"]
        del eg["content"]
        eg["context"] = content

    format_dict = {
        "context": eg["context"],
        "input": eg["input"],
    }
    prompt = template.format(**format_dict)
    return prompt


def get_answer(eg: dict, data_name: str):
    """Official get_answer: choice / code_debug return [text, letter]."""
    if data_name in ["code_debug", "longbook_choice_eng"]:
        OPTIONS = "ABCD"
        if isinstance(eg["answer"], str):
            ret = [eg["answer"], OPTIONS[eg['options'].index(eg["answer"])]]
        elif isinstance(eg["answer"], list):
            if len(eg["answer"]) == 1:
                ret = [eg["answer"][0], OPTIONS[eg['options'].index(eg["answer"][0])]]
            elif len(eg["answer"]) == 2 and eg["answer"][1] in ['A', 'B', 'C', 'D']:
                ret = eg['answer']
            else:
                raise ValueError
        else:
            raise ValueError
        return ret

    return eg["answer"]


# --------------------------------------------------------------------------- #
# Per-task scorers (VERBATIM from compute_scores.py)                           #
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
    """Chinese version. Lower text and remove punctuation, extra whitespace."""

    def white_space_fix(text):
        return "".join(text.split())

    def remove_punc(text):
        cn_punctuation = "！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～｟｠｢｣､、〃》「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—‘’‛“”„‟…‧﹏."  # noqa
        all_punctuation = set(string.punctuation + cn_punctuation)
        return "".join(ch for ch in text if ch not in all_punctuation)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_punc(lower(s)))


def f1_score(prediction, ground_truth):
    common = Counter(prediction) & Counter(ground_truth)
    num_same = sum(common.values())
    if num_same == 0:
        return 0, 0, 0
    precision = 1.0 * num_same / len(prediction)
    recall = 1.0 * num_same / len(ground_truth)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1, precision, recall


def qa_f1_score(pred: str, ground_truths) -> float:
    """Computes the F1, recall, and precision."""
    f1 = 0
    prec = 0
    recall = 0
    for ground_truth in ground_truths:
        normalized_prediction = normalize_answer(pred)
        normalized_ground_truth = normalize_answer(ground_truth)

        prediction_tokens = normalized_prediction.split()
        ground_truth_tokens = normalized_ground_truth.split()
        scores = f1_score(prediction_tokens, ground_truth_tokens)
        this_f1, this_prec, this_recall = scores
        f1 = max(f1, this_f1)
        prec = max(prec, this_prec)
        recall = max(recall, this_recall)
    return f1


def qa_f1_score_zh(pred: str, ground_truths: List[str]) -> float:
    """QA F1 score for chinese."""
    f1 = 0
    prec = 0
    recall = 0
    for ground_truth in ground_truths:
        norm_pred = normalize_zh_answer(pred)
        norm_label = normalize_zh_answer(ground_truth)

        # One character one token.
        pred_tokens = list(norm_pred)
        label_tokens = list(norm_label)
        scores = f1_score(pred_tokens, label_tokens)
        this_f1, this_prec, this_recall = scores
        f1 = max(f1, this_f1)
        prec = max(prec, this_prec)
        recall = max(recall, this_recall)
    return f1


def first_int_match(prediction):
    pred_list = re.split("[^0-9]", prediction)
    pred_value = ""
    for item in pred_list:
        if item != "":
            pred_value = item
            break
    return pred_value


def split_retrieval_answer(pred: str):
    for c in ["\n", ":", '"', "'", ".", ",", "?", "!", "{", "}"]:
        pred = pred.replace(c, " ")
    words = pred.split()
    return words


def get_score_one_kv_retrieval(pred, label, model_name: str) -> bool:
    if isinstance(label, list):
        label = label[0]
    for c in ['\n', ':', '\"', '\'', '.', ',', '?', '!', '{', '}']:
        pred = pred.replace(c, ' ')
    words = pred.split()
    return label in words


def get_score_one_passkey(pred, label, model_name: str) -> bool:
    if isinstance(label, list):
        label = label[0]
    return label == first_int_match(pred)


def get_score_one_number_string(pred, label, model_name: str) -> bool:
    if isinstance(label, list):
        label = label[0]
    return label == first_int_match(pred)


def get_score_one_code_run(pred, label, model_name: str) -> bool:
    """Returns the score of one example in Code.Run."""
    if isinstance(label, list):
        label = label[0]
    pred = pred.strip()
    for c in ["\n", ".", "`", "'", '"', ":"]:
        pred = pred.replace(c, " ")
    words = pred.split()
    if len(words) == 0:
        return False
    try:
        pred = int(words[-1])
        return label == pred
    except Exception:
        return False


def get_score_one_code_debug(pred, label, model_name: str) -> bool:
    """Returns the score of one example in Code.Debug."""
    pred = pred.strip()
    label_c = label[1]
    fn_name = label[0]
    pattern = r"\b[A-J]\b(?!.*\b[A-J]\b)"
    match = re.search(pattern, pred)
    if match:
        extracted_pred = match.group(0)
        if extracted_pred == label_c:
            return True
    ans_prefixes = [
        "answer is:",
        "is:",
        "answer:",
        "correct option is:"
    ]
    pred = pred.strip()
    for c in ["\n", "`", "'", '"', "-", "*", "Option", "option"]:
        pred = pred.replace(c, " ")
    while "  " in pred:
        pred = pred.replace("  ", " ")
    if pred.startswith(label_c) or pred.startswith(fn_name):
        return True
    for prefix in ans_prefixes:
        idx = pred.find(prefix)
        if idx == -1:
            continue
        # The prediction ends with this prefix
        if len(pred) < idx + len(prefix) + 1:
            return False
        pred = pred[idx + len(prefix) + 1:]
        for s in [label_c, fn_name]:
            if pred.startswith(s):
                return True
        return False
    return False


def get_score_one_math_find(pred, label, model_name: str) -> bool:
    if isinstance(label, list):
        # In math_find, there is always only one label.
        label = label[0]
    if isinstance(label, int):
        # Find first int or float
        first_num = re.search(r"\d+\.\d+|\d+", pred)
        if first_num is None:
            return False
        first_num = first_num.group(0).strip()
        try:
            return int(first_num) == label
        except ValueError:
            # DISCLOSED DEVIATION (2026-07-22 audit): the upstream line is a bare
            # ``int(first_num) == label``. The regex alternation ``\d+\.\d+|\d+``
            # can match a DECIMAL numeral ("3.5") while the gold label is an int,
            # and ``int("3.5")`` then raises ValueError -- upstream aborts the
            # whole task, which for us would destroy an already-generated 50-record
            # run at scoring time. There is no upstream SCORE to deviate from in
            # that state (it produces an exception, not a number), so we score the
            # record wrong, which is the only sensible reading. Every case that
            # upstream actually scores is bit-identical.
            return False
    elif isinstance(label, float):
        # Find first float or int
        first_float = re.search(r"\d+\.\d+|\d+", pred)
        if first_float is None:
            return False
        first_float = first_float.group(0).strip()
        return float(first_float) == label
    else:
        raise TypeError(f"Expected int or float, got {type(label)}")


def get_score_one_longdialogue_qa_eng(pred, label, model_name: str) -> bool:
    pred = pred.strip()
    pred = pred.upper()
    for item in label:
        if item.upper() in pred:
            return 1
    return 0


def get_score_one_longbook_choice_eng(pred, label, model_name: str) -> bool:
    # Just use the first letter as the prediction
    pred = pred.strip()
    pattern = r"\b[A-D]\b(?!.*\b[A-D]\b)"

    match = re.search(pattern, pred)
    if match:
        extracted_pred = match.group(0)
        if extracted_pred in label:
            return True
    if pred == "":
        return False
    if pred[0] in "ABCD":
        return pred[0] in label
    if pred in label:
        return True
    # Find a answer prefix
    for c in ["\n", '"', "'", ".", ",", "?", "!", "{", "}"]:
        pred = pred.replace(c, " ")
    while "  " in pred:
        pred = pred.replace("  ", " ")
    ans_prefixes = [
        "answer is:",
        "answer:",
        "answer is",
        "option is",
    ]
    for prefix in ans_prefixes:
        idx = pred.find(prefix)
        if idx == -1:
            continue
        # The prediction ends with this prefix
        if len(pred) < idx + len(prefix) + 1:
            return False
        after_prefix = pred[idx + len(prefix) + 1:]
        for s in label:
            if after_prefix.startswith(s):
                return True
        return False

    # Finally, just find the first occurrence of A, B, C, or D.
    words = pred.split()
    for word in words:
        if word in "ABCD":
            return word in label
    return False


def get_score_one_longbook_qa_eng(pred, label, model_name: str) -> float:
    return qa_f1_score(pred, label)


_ROUGE_SCORER = None


def rouge_scorer():
    """Upstream's module-level ``ROUGE_SCORER = evaluate.load("rouge")``, made
    lazy so importing this module needs no HF ``evaluate`` / ``rouge_score``.

    Loaded ONCE per process (as upstream does). Before 2026-07-22 this was
    ``evaluate.load("rouge")`` inside the per-record scorer, i.e. one load per
    record: identical numbers, but 50 hub round-trips at scoring time, any one
    of which could abort an already-generated run. Call it before generation to
    fail fast (see run_infinitebench_vllm.py)."""
    global _ROUGE_SCORER
    if _ROUGE_SCORER is None:
        import evaluate  # noqa: PLC0415

        _ROUGE_SCORER = evaluate.load("rouge")
    return _ROUGE_SCORER


def get_score_one_longbook_sum_eng(pred: str, label: str, model_name: str) -> float:
    score = rouge_scorer().compute(
        predictions=[pred], references=[label], use_aggregator=False
    )
    return score["rougeLsum"][0]  # type: ignore


def get_score_one_longbook_qa_chn(pred, label, model_name: str) -> float:
    return qa_f1_score_zh(pred, label)


def get_score_one_math_calc(pred, label, model_name: str) -> float:
    assert isinstance(label, list), f"Expected list, got {type(label)}"
    if isinstance(label[0], list):
        label = label[0]
    pred_nums = []
    pred_list = re.split("[^0-9]", pred)
    for item in pred_list:
        if item != "":
            pred_nums.append(int(item))

    # Our prompts makes GPT4 always output the first number as the first value
    # in the predicted answer.
    if model_name == "gpt4":
        pred_nums = pred_nums[1:]

    cnt = 0
    for i in range(len(label)):
        if i >= len(pred_nums):
            break
        if label[i] == pred_nums[i]:
            cnt += 1
        else:
            break
    return cnt / len(label)


def get_score_one(pred: str, label: str, task_name: str, model_name: str) -> float:
    """Computes the score for one prediction (0.0/1.0 for boolean tasks)."""
    NAME_TO_SCORE_GETTER = {
        # Retrieve
        "kv_retrieval": get_score_one_kv_retrieval,
        "kv_retrieval_prefix": get_score_one_kv_retrieval,
        "kv_retrieval_both": get_score_one_kv_retrieval,

        "passkey": get_score_one_passkey,
        "number_string": get_score_one_number_string,
        # Code
        "code_run": get_score_one_code_run,
        "code_debug": get_score_one_code_debug,
        # Longbook
        "longdialogue_qa_eng": get_score_one_longdialogue_qa_eng,
        "longbook_qa_eng": get_score_one_longbook_qa_eng,
        "longbook_sum_eng": get_score_one_longbook_sum_eng,
        "longbook_choice_eng": get_score_one_longbook_choice_eng,
        "longbook_qa_chn": get_score_one_longbook_qa_chn,
        # Math
        "math_find": get_score_one_math_find,
        "math_calc": get_score_one_math_calc,
    }
    assert task_name in NAME_TO_SCORE_GETTER, f"Invalid task name: {task_name}"
    score = NAME_TO_SCORE_GETTER[task_name](pred, label, model_name)
    return float(score)


# --------------------------------------------------------------------------- #
# Loader                                                                        #
# --------------------------------------------------------------------------- #
def _iter_jsonl(fname):
    """Official iter_jsonl (line-wise json; robust to heterogeneous types)."""
    with open(fname, "r", encoding="utf8") as fin:
        for line in fin:
            if line.strip() == "":
                continue
            yield json.loads(line)


def _task_jsonl_path(subset: str) -> Optional[Path]:
    """Local jsonl at $KVCOMP_DATA_DIR/infinitebench/<task>.jsonl, if present."""
    root = os.environ.get("KVCOMP_DATA_DIR")
    if not root:
        return None
    p = Path(root) / "infinitebench" / f"{subset}.jsonl"
    return p if p.exists() else None


def _download_task_jsonl(subset: str) -> str:
    """Fall back to a single-file hub download of the task's jsonl."""
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id="xinrongzhang2022/InfiniteBench",
        filename=f"{subset}.jsonl",
        repo_type="dataset",
    )


def load(subset: str, fraction: float = 1.0, seed: int = 0,
         sample_n_count: int = 0, **kwargs: Any) -> List[Record]:
    """Load a single InfiniteBench task (``subset`` = task name).

    ``template_model`` (kwarg or KVCOMP_INFINITEBENCH_TEMPLATE) picks the ∞Bench
    template set (default ``chatglm3`` -> yarn_mistral_templates, the GLM family).

    Subset selection over the canonical task jsonl (in file order):
      * ``sample_n_count>0`` -> deterministic seeded ``base.sample_n`` of EXACTLY
        that many records (the trackable, method-independent 50-sample subset);
      * else ``fraction<1`` -> ``base.subsample`` (RULER/LongBench convention).
    Both are pure functions of (canonical dataset, count/fraction, seed), so any
    method reproduces the identical subset (RULE #1).
    """
    if subset not in ALL_TASKS:
        raise ValueError(
            f"infinitebench.load: unknown task {subset!r}; known: {ALL_TASKS}")

    template_model = kwargs.get("template_model") or os.environ.get(
        "KVCOMP_INFINITEBENCH_TEMPLATE", DEFAULT_TEMPLATE_MODEL)

    local = _task_jsonl_path(subset)
    fname = str(local) if local is not None else _download_task_jsonl(subset)

    records: List[Record] = []
    for i, eg in enumerate(_iter_jsonl(fname)):
        # Full official prompt, then split at the (unique, long) context span so
        # the compressor sees the preamble+book as ``context`` and the trailing
        # query+cue as ``question``; FullKV tokens are unchanged by the split.
        full = create_prompt(eg, subset, template_model)
        ctx_body = eg["context"]
        pre, _, post = full.partition(ctx_body)
        if _ == "":
            # Defensive: {context} not literally present (never for our tasks).
            context_text, question_text = full, ""
        else:
            context_text, question_text = pre + ctx_body, post

        records.append(
            {
                "context": context_text,
                "question": question_text,
                "answer_prefix": "",
                "answer": get_answer(eg, subset),
                "max_new_tokens": int(
                    DATA_NAME_TO_MAX_NEW_TOKENS[subset]
                    if os.environ.get("KVCOMP_INFINITEBENCH_NO_MAXNEW_OVERRIDE")
                    else MAXNEW_GLM_OVERRIDE.get(subset, DATA_NAME_TO_MAX_NEW_TOKENS[subset])
                ),
                "task": subset,
                # aliases kept for auditing / manifest:
                "id": eg.get("id", i),
                "options": eg.get("options"),
            }
        )
    if sample_n_count and sample_n_count > 0:
        return sample_n(records, sample_n_count, seed=seed)
    return subsample(records, fraction=fraction, seed=seed)


# --------------------------------------------------------------------------- #
# Scorer                                                                        #
# --------------------------------------------------------------------------- #
def score(records: List[Record], model_name: str = "") -> Dict[str, Any]:
    """Score a single-task InfiniteBench batch.

    Per-record judgment is the VERBATIM ``get_score_one``; the task accuracy is
    the official ``sum(scores)/len(scores)`` fraction (``accuracy``). We also
    report ``100 * accuracy`` as ``score`` for parity with longbench/ruler.
    ``model_name`` only affects math_calc (a gpt4-specific slice); pass "" for
    non-gpt4 models (GLM).
    """
    if not records:
        raise ValueError("infinitebench.score: empty record list")

    task = records[0]["task"]
    scores: List[float] = []
    for rec in records:
        if "predicted_answer" not in rec:
            raise KeyError("infinitebench.score: record missing 'predicted_answer'")
        scores.append(get_score_one(rec["predicted_answer"], rec["answer"], task, model_name))

    accuracy = sum(scores) / len(scores)
    return {
        "score": round(100 * accuracy, 2),
        "accuracy": accuracy,
        "n": len(scores),
        "task": task,
    }


__all__ = [
    "load", "score", "create_prompt", "get_answer", "get_score_one",
    "rouge_scorer", "ALL_TASKS", "DATA_NAME_TO_MAX_NEW_TOKENS",
    "MAXNEW_GLM_OVERRIDE", "MODEL_TO_PROMPT_TEMPLATE",
]
