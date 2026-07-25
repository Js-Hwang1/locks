"""CPU-only parity test: our vendored InfiniteBench vs OpenBMB/InfiniteBench.

Locks down the behaviour verified in the 2026-07-22 audit
(``ours_doc/INFINITEBENCH_VALIDITY_2026-07-22.md``) so it cannot silently
regress. NO GPU, NO network, NO model weights, NO ``datasets`` import.

The upstream reference values embedded below were transcribed from
``OpenBMB/InfiniteBench@main`` on 2026-07-22:
  * ``src/prompt.py``        -> ``yarn_mistral_templates`` (the set
    ``MODEL_TO_PROMPT_TEMPLATE["chatglm3"]`` selects, i.e. the one we use)
  * ``src/eval_utils.py``    -> ``DATA_NAME_TO_MAX_NEW_TOKENS``,
    ``MODEL_TO_PROMPT_TEMPLATE``, ``get_answer``, ``truncate_input``
  * ``src/compute_scores.py``-> the ``get_score_one_*`` family + aggregation

Run:  python src/kvcomp/benchmarks/test_infinitebench_parity.py
(also collects under pytest if it happens to be installed)
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from kvcomp.benchmarks import infinitebench as ib  # noqa: E402
from kvcomp.benchmarks.base import sample_n  # noqa: E402


# --------------------------------------------------------------------------- #
# Upstream reference constants (verbatim transcription -- see module docstring) #
# --------------------------------------------------------------------------- #
UPSTREAM_YARN_MISTRAL = {
    "passkey": "There is an important info hidden inside a lot of irrelevant text. Find it and memorize it. I will quiz you about the important information.\n\n{context}\n\n{input}\n\nThe pass key is",  # noqa: E501
    "number_string": "There is an important info hidden inside a lot of irrelevant text. Find it. I will quiz you about the important information there.\n\n{context}\n\n{input}\n\nThe sequence of digits is",  # noqa: E501
    "kv_retrieval": "Extract the value corresponding to the specified key in the JSON object below.\n\n{context}\n\n{input}",  # noqa: E501
    "longbook_sum_eng": "Summarize the book below.\n\n{context}\n\nSummary:",
    "longbook_choice_eng": "Read the book and answer the question.\n\n{context}\n\nQuestion: {question}\nA. {OPTION_A}\nB. {OPTION_B}\nC. {OPTION_C}\nD. {OPTION_D}\n\nThe letter of the correct answer is",  # noqa: E501
    "longbook_qa_eng": "Read the book and answer the question. Be very concise in your answer.\n\n{context}\n\nQuestion: {question}\nAnswer:",  # noqa: E501
    "longbook_qa_chn": "阅读以下书籍然后回答问题。\n\n{context}\n\n问题：{question}\n答案：",
    "math_find": "{prefix}\n\n{context}\n\n{input}",
    "math_calc": "Let us calculate the intermediate values of an expression.\n\nExpression: 1 + 3 + 4\nValues: [1, 4, 8]\n\nExpression: 8 - 3 + 2 - 4\nValues: [8, 5, 7, 3]\n\nExpression: {context}\nValues:",  # noqa: E501
    "code_run": "There is a function called {func} in the following Python code.\n\n{context}\n\nPlease compute the exact value of {func_call}. The value of {func_call} is",  # noqa: E501
    "code_debug": "Following is a Python code where exactly one of the functions/methods has a deliberate error that makes it crash.\n\n{context}\n\nOptions:\nA. {OPTION_A}\nB. {OPTION_B}\nC. {OPTION_C}\nD. {OPTION_D}\n\nThe correct option is:",  # noqa: E501
    "longdialogue_qa_eng": "Below is a dialogue script where one random occurrence of a character name is replaced with \"$$MASK$$\", and you should try to guess who that character is.\n\n{context}\n\nThe name that has been replaced with $$MASK$$ is likely",  # noqa: E501
}

UPSTREAM_MAX_NEW_TOKENS = {
    "passkey": 6, "number_string": 12, "kv_retrieval": 50,
    "longbook_sum_eng": 1200, "longbook_choice_eng": 40, "longbook_qa_eng": 40,
    "longbook_qa_chn": 40, "longdialogue_qa_eng": 40, "math_find": 3,
    "math_calc": 30000, "code_run": 5, "code_debug": 5,
}

UPSTREAM_TEMPLATE_MODELS = {
    "gpt4", "claude2", "kimi", "yarn-mistral", "yi-6b-200k", "yi-34b-200k",
    "chatglm3",
}

# The GLM-verbosity generation-budget override. DISCLOSED, applied inside
# infinitebench.load() so it is identical for FullKV and every method.
EXPECTED_MAXNEW_OVERRIDE = {
    "kv_retrieval": 80, "number_string": 80, "code_debug": 40,
    "code_run": 512, "math_find": 20, "passkey": 32,
}

# Recomputed 2026-07-22 with the CURRENT code over the CURRENT local jsonl.
# sample_n is a pure function of (n_records, n, seed), so these pin the subset.
EXPECTED_SAMPLE_SHA = {
    "passkey": "d1ce8912f726dd85",
    "number_string": "d1ce8912f726dd85",
    "kv_retrieval": "0643b0ffa55c6b5d",
    "longdialogue_qa_eng": "85e64d193dff7a0f",
    "longbook_sum_eng": "3af5f1c3168707ab",
    "longbook_choice_eng": "98def44f22e211c5",
    "longbook_qa_eng": "ce064f8a6d34d7d6",
    "longbook_qa_chn": "391fca9226f89a06",
    "math_find": "023669e5538b7644",
    "math_calc": "d97b3c7daac644a1",
    "code_run": "a2a6446a1f1492b2",
    "code_debug": "13a5602f7a04ff65",
}
EXPECTED_N_RECORDS = {
    "passkey": 590, "number_string": 590, "kv_retrieval": 500,
    "longdialogue_qa_eng": 200, "longbook_sum_eng": 103,
    "longbook_choice_eng": 229, "longbook_qa_eng": 351,
    "longbook_qa_chn": 189, "math_find": 350, "math_calc": 50,
    "code_run": 400, "code_debug": 394,
}


# --------------------------------------------------------------------------- #
# 1-2. Templates / task set / model mapping                                     #
# --------------------------------------------------------------------------- #
def test_task_list_matches_upstream():
    assert ib.ALL_TASKS == [
        "passkey", "number_string", "kv_retrieval", "longdialogue_qa_eng",
        "longbook_sum_eng", "longbook_choice_eng", "longbook_qa_eng",
        "longbook_qa_chn", "math_find", "math_calc", "code_run", "code_debug",
    ]


def test_template_model_mapping():
    assert set(ib.MODEL_TO_PROMPT_TEMPLATE) == UPSTREAM_TEMPLATE_MODELS
    # chatglm3 -> yarn_mistral_templates (the mapping our default relies on)
    assert ib.DEFAULT_TEMPLATE_MODEL == "chatglm3"
    assert (ib.MODEL_TO_PROMPT_TEMPLATE["chatglm3"]
            is ib.MODEL_TO_PROMPT_TEMPLATE["yarn-mistral"])


def test_yarn_mistral_templates_byte_identical():
    ours = ib.MODEL_TO_PROMPT_TEMPLATE["chatglm3"]
    assert set(ours) == set(UPSTREAM_YARN_MISTRAL) == set(ib.ALL_TASKS)
    for task in ib.ALL_TASKS:
        assert ours[task] == UPSTREAM_YARN_MISTRAL[task], f"template drift: {task}"


def test_max_new_tokens_table_is_upstream():
    assert ib.DATA_NAME_TO_MAX_NEW_TOKENS == UPSTREAM_MAX_NEW_TOKENS


def test_maxnew_override_is_the_disclosed_table():
    """The override must stay a DISCLOSED, task-keyed constant applied in load()
    -- i.e. identical for FullKV and every compressed method."""
    assert ib.MAXNEW_GLM_OVERRIDE == EXPECTED_MAXNEW_OVERRIDE
    for task in ib.ALL_TASKS:
        if task not in EXPECTED_MAXNEW_OVERRIDE:
            assert ib.DATA_NAME_TO_MAX_NEW_TOKENS[task] == UPSTREAM_MAX_NEW_TOKENS[task]


# --------------------------------------------------------------------------- #
# 2b. create_prompt + the context/question split invariant                      #
# --------------------------------------------------------------------------- #
_SYNTH = {
    "passkey": {"context": "CTXPASS", "input": "What is the pass key?", "answer": ["12345"]},
    "number_string": {"context": "CTXNUM", "input": "What is the sequence of digits?", "answer": ["3000077442"]},
    "kv_retrieval": {"context": "CTXKV", "input": 'Key: "abc"\nThe value associated with the specified key is: ', "answer": ["5e6b7b90-710d-4953-9b18-3e96b2cadbf2"]},
    "longdialogue_qa_eng": {"context": "CTXDIAL", "input": "", "answer": ["ACE", "ACE ROTHSTEIN"]},
    "longbook_sum_eng": {"context": "CTXSUM", "input": "", "answer": ["a summary"]},
    "longbook_choice_eng": {"context": "CTXCHOICE", "input": "Which?", "answer": ["Walking Georgie"], "options": ["Walking Georgie", "B opt", "C opt", "D opt"]},
    "longbook_qa_eng": {"context": "CTXQA", "input": "Who?", "answer": ["Peyton"]},
    "longbook_qa_chn": {"context": "CTXCHN", "input": "谁？", "answer": ["田立帆"]},
    "math_find": {"context": "[1, 2, 3]", "input": "The largest number of the list is: ", "answer": [3]},
    # NOTE: the math_calc template embeds two few-shot expressions ("1 + 3 + 4",
    # "8 - 3 + 2 - 4"). A context equal to one of them would make the
    # context marker non-unique and split the prompt at the WRONG place, so the
    # synthetic context deliberately differs from both. Real math_calc contexts
    # are ~69K chars, so the collision cannot occur on the shipped data.
    "math_calc": {"context": "9 + 9 + 9", "input": "", "answer": [[9, 18, 27]]},
    "code_run": {"context": "CTXRUN", "input": "compute func_6351(2)", "answer": [4]},
    "code_debug": {"context": "CTXDEBUG", "input": "", "answer": ["repack_carchive"], "options": ["Resource.pkgname", "repack_carchive", "cmd_gen", "_init"]},
}


def test_create_prompt_and_split_invariant():
    """The record's context+question must re-concatenate to the OFFICIAL prompt
    byte-for-byte, and the context marker must occur exactly once (so the split
    point is unambiguous)."""
    for task in ib.ALL_TASKS:
        eg = dict(_SYNTH[task])
        full = ib.create_prompt(eg, task, "chatglm3")
        ctx = _SYNTH[task]["context"]
        assert full.count(ctx) == 1, f"{task}: context marker not unique"
        pre, sep, post = full.partition(ctx)
        assert sep == ctx
        assert (pre + ctx) + post == full, f"{task}: split is not lossless"
        # Everything that identifies the QUERY must land after the split, so
        # context truncation can never eat it.
        assert post, f"{task}: empty question span"
    # options are in the question span for both option tasks
    for task in ("longbook_choice_eng", "code_debug"):
        full = ib.create_prompt(dict(_SYNTH[task]), task, "chatglm3")
        post = full.partition(_SYNTH[task]["context"])[2]
        for opt in _SYNTH[task]["options"]:
            assert opt in post, f"{task}: option {opt!r} not in the question span"


def test_create_prompt_without_model_returns_context():
    assert ib.create_prompt({"context": "X", "input": "Y"}, "passkey", None) == "X"


# --------------------------------------------------------------------------- #
# 3. get_answer                                                                 #
# --------------------------------------------------------------------------- #
def test_get_answer_option_tasks():
    for task in ("code_debug", "longbook_choice_eng"):
        eg = dict(_SYNTH[task])
        assert ib.get_answer(eg, task) == [eg["answer"][0], "B" if task == "code_debug" else "A"]
    # str answer form
    assert ib.get_answer(
        {"answer": "cmd_gen", "options": ["a", "b", "cmd_gen", "d"]},
        "code_debug") == ["cmd_gen", "C"]
    # already-[text, letter] form is passed through
    assert ib.get_answer(
        {"answer": ["cmd_gen", "C"], "options": ["a", "b", "cmd_gen", "d"]},
        "code_debug") == ["cmd_gen", "C"]


def test_get_answer_passthrough():
    for task in ib.ALL_TASKS:
        if task in ("code_debug", "longbook_choice_eng"):
            continue
        eg = dict(_SYNTH[task])
        assert ib.get_answer(eg, task) is eg["answer"]


# --------------------------------------------------------------------------- #
# 5. Scorers -- the highest-value check                                         #
# --------------------------------------------------------------------------- #
def _s(pred, label, task, model=""):
    return ib.get_score_one(pred, label, task, model)


def test_passkey_and_number_string():
    # first_int_match: the FIRST maximal digit run, compared as a STRING
    assert _s("\n12345", ["12345"], "passkey") == 1.0
    assert _s("The pass key is 12345.", ["12345"], "passkey") == 1.0
    assert _s("", ["12345"], "passkey") == 0.0
    assert _s("no digits here", ["12345"], "passkey") == 0.0
    # leading zeros are a STRING mismatch (upstream behaviour, not numeric)
    assert _s("012345", ["12345"], "passkey") == 0.0
    # a CoT preamble containing an earlier number defeats it (upstream quirk)
    assert _s("Step 1: search. The pass key is 12345", ["12345"], "passkey") == 0.0
    assert _s("The sequence of digits is 3000077442", ["3000077442"], "number_string") == 1.0
    assert _s("", ["3000077442"], "number_string") == 0.0


def test_kv_retrieval():
    uuid = "5e6b7b90-710d-4953-9b18-3e96b2cadbf2"
    assert _s(f'the value is "{uuid}"', [uuid], "kv_retrieval") == 1.0
    # hyphen is NOT a split char, so the UUID survives as one word
    assert _s(uuid, [uuid], "kv_retrieval") == 1.0
    assert _s("", [uuid], "kv_retrieval") == 0.0
    assert _s(uuid[:-1], [uuid], "kv_retrieval") == 0.0     # clipped -> wrong
    # substring is not enough: it must be a whole whitespace token
    assert _s(f"x{uuid}", [uuid], "kv_retrieval") == 0.0


def test_code_run():
    assert _s("The value of func_6351(2) is 4.", [4], "code_run") == 1.0
    assert _s("4", [4], "code_run") == 1.0
    assert _s("", [4], "code_run") == 0.0
    # LAST word must parse as an int -> a trailing sentence kills it
    assert _s("4 is the answer", [4], "code_run") == 0.0
    assert _s("The value is 5", [4], "code_run") == 0.0


def test_code_debug():
    label = ["repack_carchive", "B"]
    assert _s("B", label, "code_debug") == 1.0
    assert _s("repack_carchive", label, "code_debug") == 1.0
    assert _s("Based on the provided code, the answer is: B", label, "code_debug") == 1.0
    assert _s("The correct option is B.", label, "code_debug") == 1.0
    assert _s("", label, "code_debug") == 0.0
    assert _s("A", label, "code_debug") == 0.0
    # \b[A-J]\b with a negative lookahead -> the LAST standalone letter wins
    assert _s("Not A, not C, but B", label, "code_debug") == 1.0


def test_longbook_choice_eng():
    label = ["Walking Georgie", "A"]
    assert _s("A", label, "longbook_choice_eng") == 1.0
    assert _s("Walking Georgie", label, "longbook_choice_eng") == 1.0
    assert _s("The answer is: A", label, "longbook_choice_eng") == 1.0
    assert _s("", label, "longbook_choice_eng") == 0.0
    assert _s("D", label, "longbook_choice_eng") == 0.0
    assert _s("The letter of the correct answer is A.", label, "longbook_choice_eng") == 1.0


def test_math_find_int_and_float():
    assert _s("The largest number is 88", [88], "math_find") == 1.0
    assert _s("88", [88], "math_find") == 1.0
    assert _s("", [88], "math_find") == 0.0
    # only the FIRST numeral is read, so a CoT preamble containing a number wins
    assert _s("Step 1: scan the list. 88", [88], "math_find") == 0.0
    assert _s("To find it, scan the list. 88", [88], "math_find") == 1.0
    assert _s("3.5", [3.5], "math_find") == 1.0
    assert _s("the value 3.50 is it", [3.5], "math_find") == 1.0
    # DISCLOSED deviation: upstream raises ValueError here (int("3.5")); we score
    # it wrong so one bad generation cannot destroy an entire generated task.
    assert _s("3.5", [88], "math_find") == 0.0


def test_longdialogue_qa_eng():
    label = ["ACE", "ACE ROTHSTEIN"]
    assert _s("Ace Rothstein", label, "longdialogue_qa_eng") == 1.0
    assert _s("ace", label, "longdialogue_qa_eng") == 1.0
    assert _s("", label, "longdialogue_qa_eng") == 0.0
    assert _s("Nicky", label, "longdialogue_qa_eng") == 0.0


def test_longbook_qa_eng_f1():
    assert _s("Peyton", ["Peyton"], "longbook_qa_eng") == 1.0
    assert _s("", ["Peyton"], "longbook_qa_eng") == 0.0
    # articles / punctuation / case are normalised away
    assert _s("the Peyton.", ["Peyton"], "longbook_qa_eng") == 1.0
    # token F1 (prec 1/3, recall 1 -> 0.5), best over multiple references
    assert abs(_s("Peyton and Seb", ["Peyton"], "longbook_qa_eng") - 0.5) < 1e-9
    assert _s("Seb", ["Peyton", "Seb"], "longbook_qa_eng") == 1.0


def test_longbook_qa_chn_char_f1():
    assert _s("田立帆", ["田立帆"], "longbook_qa_chn") == 1.0
    assert _s("", ["田立帆"], "longbook_qa_chn") == 0.0
    # CHARACTER-level tokens (not word-level), punctuation stripped
    assert _s("答案是：田立帆。", ["田立帆"], "longbook_qa_chn") > 0.0
    assert abs(_s("田立帆商老太", ["田立帆"], "longbook_qa_chn") - 2 / 3) < 1e-9


def test_math_calc_prefix_match():
    label = [1, 4, 8]
    assert _s("[1, 4, 8]", label, "math_calc") == 1.0
    assert abs(_s("[1, 4, 9]", label, "math_calc") - 2 / 3) < 1e-9
    assert _s("", label, "math_calc") == 0.0
    # nested-list label form is unwrapped exactly as upstream
    assert _s("[1, 4, 8]", [[1, 4, 8]], "math_calc") == 1.0
    # the gpt4-only slice must NOT fire for our model_name
    assert _s("[1, 4, 8]", label, "math_calc", model="") == 1.0
    assert abs(_s("[1, 4, 8]", label, "math_calc", model="gpt4") - 0.0) < 1e-9


def test_normalizers():
    assert ib.normalize_answer("The Quick, Brown Fox!") == "quick brown fox"
    assert ib.normalize_zh_answer("答案是：田立帆。") == "答案是田立帆"
    assert ib.first_int_match("abc 042 xyz 7") == "042"
    assert ib.first_int_match("no digits") == ""


def test_unknown_task_rejected():
    try:
        ib.get_score_one("x", "y", "not_a_task", "")
    except AssertionError:
        return
    raise AssertionError("get_score_one accepted an unknown task")


def test_score_aggregation_is_upstream_mean():
    recs = [
        {"task": "passkey", "answer": ["1"], "predicted_answer": "1"},
        {"task": "passkey", "answer": ["2"], "predicted_answer": "9"},
        {"task": "passkey", "answer": ["3"], "predicted_answer": "3"},
    ]
    m = ib.score(recs)
    assert m["n"] == 3 and m["task"] == "passkey"
    assert abs(m["accuracy"] - 2 / 3) < 1e-12
    assert m["score"] == round(100 * 2 / 3, 2)


def test_score_requires_predictions():
    try:
        ib.score([{"task": "passkey", "answer": ["1"]}])
    except KeyError:
        return
    raise AssertionError("score() accepted a record with no predicted_answer")


# --------------------------------------------------------------------------- #
# 8. Determinism of the 50-record subset                                        #
# --------------------------------------------------------------------------- #
def test_sample_n_is_a_pure_permutation():
    recs = [{"id": i} for i in range(100)]
    a = [r["id"] for r in sample_n(recs, 7, seed=0)]
    b = [r["id"] for r in sample_n(list(recs), 7, seed=0)]
    assert a == b
    assert a != [r["id"] for r in sample_n(recs, 7, seed=1)]
    # n >= len returns everything, in FILE order (math_calc has exactly 50)
    assert [r["id"] for r in sample_n(recs, 100, seed=0)] == list(range(100))
    assert [r["id"] for r in sample_n(recs, 500, seed=0)] == list(range(100))


def _local_jsonl(task):
    root = os.environ.get("KVCOMP_DATA_DIR") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))), "data")
    p = os.path.join(root, "infinitebench", f"{task}.jsonl")
    return p if os.path.exists(p) else None


def test_sample_ids_pinned_against_local_data():
    """The n=50 seed=0 subset of every task must stay byte-identical. Skipped
    (loudly) when the local jsonl files are absent."""
    import hashlib

    missing = [t for t in ib.ALL_TASKS if _local_jsonl(t) is None]
    if missing:
        print(f"  SKIP sample-id pin: local jsonl absent for {missing[:3]}...")
        return
    for task in ib.ALL_TASKS:
        ids = []
        with open(_local_jsonl(task), "r", encoding="utf8") as f:
            for i, line in enumerate(f):
                if line.strip():
                    ids.append(json.loads(line).get("id", i))
        assert len(ids) == EXPECTED_N_RECORDS[task], (
            f"{task}: {len(ids)} records, expected {EXPECTED_N_RECORDS[task]} "
            f"-- the DATASET changed, every collected number is stale")
        assert len(set(map(str, ids))) == len(ids), f"{task}: duplicate ids"
        sel = [r["id"] for r in sample_n([{"id": i} for i in ids], 50, seed=0)]
        sha = hashlib.sha256(
            json.dumps(sel, default=str).encode("utf-8")).hexdigest()
        assert sha[:16] == EXPECTED_SAMPLE_SHA[task], (
            f"{task}: sample drift {sha[:16]} != {EXPECTED_SAMPLE_SHA[task]}")


# --------------------------------------------------------------------------- #
# rougeLsum (longbook_sum_eng) -- optional, needs HF evaluate + rouge_score     #
# --------------------------------------------------------------------------- #
def test_longbook_sum_eng_rouge_if_available():
    try:
        ib.rouge_scorer()
    except Exception as e:  # noqa: BLE001
        print(f"  SKIP rougeLsum: {type(e).__name__} ({e})")
        return
    label = ["the cat sat on the mat"]
    assert ib.get_score_one("the cat sat on the mat", label, "longbook_sum_eng", "") == 1.0
    assert ib.get_score_one("", label, "longbook_sum_eng", "") == 0.0
    # the scorer instance is loaded ONCE (upstream ROUGE_SCORER semantics)
    assert ib.rouge_scorer() is ib.rouge_scorer()


def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:  # noqa: BLE001
            failed.append(name)
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed")
    if failed:
        print("FAILED: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
