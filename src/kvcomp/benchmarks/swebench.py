"""SWE-bench (oracle-retrieval setting) — generation-side loader + patch checks.

Loader
------
``subset`` selects the dataset variant (PINNED revisions in ``DATASETS``):

    lite-oracle   princeton-nlp/SWE-bench_Lite_oracle  split=test (300)
    full-oracle   princeton-nlp/SWE-bench_oracle       split=test (~2294)

The ``*_oracle`` variants carry a prebuilt ``text`` column — the OFFICIAL
"oracle" retrieval prompt (issue statement + gold-patch files + patch-format
demonstration ending in ``<patch>...</patch>``), so no repo snapshots are
needed at generation time. ``context`` = the full oracle prompt text;
``question``/``answer_prefix`` are empty (the instruction is baked into the
text); truncation for prompts over the model context MUST be middle-mode
(the format demonstration sits at the END of the text — runners set
KVCOMP_TRUNC_MODE=middle).

NOTE: SWE-bench_Verified has NO official *_oracle prompt variant on the hub;
use lite-oracle (documented in ours_doc/BENCH_MATRIX.md).

Scorer (generation-quality gate ONLY — not resolution)
------------------------------------------------------
Actually RESOLVING instances requires the docker-based official harness (see
scripts/swebench_eval_README.md). At generation time we extract the model
patch and report cheap validity stats:

    non_empty_pct     extracted patch is non-empty
    well_formed_pct   has ---/+++ headers AND at least one @@ hunk
    gold_file_hit_pct extracted patch touches >=1 file the gold patch touches
    mean_patch_lines  average extracted-patch length

``score`` annotates each record with ``model_patch`` in place; the runner
dumps the official ``{instance_id, model_name_or_path, model_patch}``
preds.jsonl for offline evaluation.

Patch extraction order (matches the oracle prompt's requested format):
``<patch>...</patch>`` block > fenced ```diff/``` block containing diff
markers > raw text from the first ``diff --git``/``--- `` line. The text after
the last ``</think>`` is preferred (thinking-mode outputs).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

from kvcomp.benchmarks.base import Record, subsample

# --------------------------------------------------------------------------- #
# Dataset pins (hub path, split, revision — from 2026-07 probe)                #
# --------------------------------------------------------------------------- #
DATASETS = {
    "lite-oracle": ("princeton-nlp/SWE-bench_Lite_oracle", "test",
                    "6fc5a85316392edbd1c2779120eeea362c535c82"),
    # full oracle variant (large; revision resolved at load time)
    "full-oracle": ("princeton-nlp/SWE-bench_oracle", "test", None),
    # ---- SCAFFOLD (2026-07-24, ours_doc/SWEBENCH_DESIGN.md; awaiting user go) --
    # SWE-bench VERIFIED (500) has NO native oracle `text` column, so it is built
    # at load time from the full oracle set (Path A) -- see build_verified_oracle.
    # The tuple is (verified_dataset, split, revision-or-None); the oracle text is
    # sourced separately from ORACLE_SOURCE below. load() special-cases this key.
    "verified-oracle": ("princeton-nlp/SWE-bench_Verified", "test", None),
}
# Full-test oracle set whose `text` column we FILTER down to the 500 Verified
# instance_ids (Path A in the design doc: no repo cloning, no Docker).
ORACLE_SOURCE = ("princeton-nlp/SWE-bench_oracle", "test", None)
VERIFIED_N = 500

DEFAULT_MAX_NEW_TOKENS = 1600


def dataset_info(subset: str) -> Dict[str, Any]:
    path, split, rev = DATASETS[subset]
    return {"dataset": path, "split": split, "revision": rev}


def load(subset: str = "lite-oracle", fraction: float = 1.0, seed: int = 0,
         **kwargs: Any) -> List[Record]:
    from datasets import load_dataset

    if subset not in DATASETS:
        raise KeyError(f"unknown swebench subset {subset!r}; known: {sorted(DATASETS)}"
                       " (SWE-bench_Verified has no official oracle variant)")
    if subset == "verified-oracle":
        # SCAFFOLD: Verified (500) oracle prompts are BUILT, not downloaded.
        ds = build_verified_oracle()
    else:
        path, split, rev = DATASETS[subset]
        ds = load_dataset(path, split=split, revision=rev) if rev else \
            load_dataset(path, split=split)

    records: List[Record] = []
    for eg in ds:
        records.append({
            "context": eg["text"],          # full official oracle prompt
            "question": "",
            "answer_prefix": "",
            "answer": eg["patch"],          # gold patch (reference only)
            "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
            "task": f"swebench-{subset}",
            "id": eg["instance_id"],
            "instance_id": eg["instance_id"],
            "repo": eg["repo"],
            "base_commit": eg["base_commit"],
        })
    return subsample(records, fraction=fraction, seed=seed)


# --------------------------------------------------------------------------- #
# SCAFFOLD: Verified oracle-prompt builder (2026-07-24; ours_doc/SWEBENCH_DESIGN.md)
# --------------------------------------------------------------------------- #
def build_verified_oracle():
    """Return an iterable of dicts with the SAME columns the *_oracle sets have
    (``instance_id``, ``repo``, ``base_commit``, ``patch``, ``text``, ...) for
    the 500 SWE-bench_Verified instances.

    Path A (ours_doc/SWEBENCH_DESIGN.md §5; no Docker, no repo cloning).
    SWE-bench_Verified has NO official oracle ``text`` column on the hub, but
    Verified is a strict ``instance_id`` subset of full SWE-bench test, and
    ``princeton-nlp/SWE-bench_oracle`` (full test, ~2294 rows) already carries
    the official prebuilt oracle prompt in its ``text`` column. So the Verified
    oracle set is exactly the full oracle set filtered to the 500 Verified ids:

      * load ``princeton-nlp/SWE-bench_Verified`` split ``test`` -> the 500 ids,
      * load ``ORACLE_SOURCE`` (the full oracle set with ``text``),
      * keep the full-oracle rows whose ``instance_id`` is a Verified id,
      * assert the count == ``VERIFIED_N`` (500).

    The returned rows are full-oracle rows verbatim, so ``load()`` consumes them
    through the SAME code path as ``lite-oracle``/``full-oracle`` (it reads
    ``text``/``patch``/``instance_id``/``repo``/``base_commit``).

    Path B (fallback; clones repos at base_commit) -- the canonical builder::

        python -m swebench.inference.make_datasets.create_text_dataset \\
            --dataset_name_or_path princeton-nlp/SWE-bench_Verified \\
            --output_dir ./swebench_verified_oracle \\
            --prompt_style style-3 --file_source oracle
        # then: load_dataset("json"/"parquet", data_dir=...) and return its rows

    Use Path B only if Path A's id-intersection is ever incomplete.
    """
    from datasets import load_dataset

    def _load(spec):
        path, split, rev = spec
        return load_dataset(path, split=split, revision=rev) if rev else \
            load_dataset(path, split=split)

    verified_ids = set(_load(DATASETS["verified-oracle"])["instance_id"])
    oracle_full = _load(ORACLE_SOURCE)          # carries the `text` column
    rows = [eg for eg in oracle_full if eg["instance_id"] in verified_ids]
    assert len(rows) == VERIFIED_N, (
        f"expected {VERIFIED_N} Verified ids in the oracle set, got {len(rows)} "
        f"(design doc §5: explain any short-fall before use)")
    return rows


# --------------------------------------------------------------------------- #
# Patch extraction                                                             #
# --------------------------------------------------------------------------- #
_DIFF_MARKERS = ("diff --git", "--- ")


def _has_diff_markers(t: str) -> bool:
    return any(m in t for m in _DIFF_MARKERS)


def extract_patch(text: str) -> str:
    """Model output -> unified-diff string ('' if nothing patch-like)."""
    t = text.rsplit("</think>", 1)[-1] if "</think>" in text else text
    # 1. <patch>...</patch> (the format the oracle prompt demonstrates)
    m = re.search(r"<patch>\n?(.*?)\n?</patch>", t, re.S)
    if m and _has_diff_markers(m.group(1)):
        return m.group(1).strip("\n") + "\n"
    # 1b. unclosed <patch> (generation truncated before </patch>)
    m = re.search(r"<patch>\n?(.*)\Z", t, re.S)
    if m and _has_diff_markers(m.group(1)):
        return m.group(1).strip("\n") + "\n"
    # 2. fenced code block containing diff markers
    for m in re.finditer(r"```(?:diff|patch)?\n(.*?)```", t, re.S):
        if _has_diff_markers(m.group(1)):
            return m.group(1).strip("\n") + "\n"
    # 3. raw diff from the first marker line to the end
    m = re.search(r"^(?:diff --git .*|--- \S.*)$", t, re.M)
    if m:
        return t[m.start():].strip("\n") + "\n"
    return ""


def _patched_files(patch: str) -> set:
    """Paths touched by a unified diff (normalized, a/ b/ prefixes stripped)."""
    files = set()
    for m in re.finditer(r"^(?:---|\+\+\+) (?:[ab]/)?(\S+)", patch, re.M):
        p = m.group(1)
        if p not in ("/dev/null",):
            files.add(p)
    for m in re.finditer(r"^diff --git a/(\S+) b/(\S+)", patch, re.M):
        files.update(m.groups())
    return files


def _well_formed(patch: str) -> bool:
    return bool(re.search(r"^--- ", patch, re.M)
                and re.search(r"^\+\+\+ ", patch, re.M)
                and re.search(r"^@@ ", patch, re.M))


# --------------------------------------------------------------------------- #
# Scorer (generation-quality gate; real resolution needs the docker harness)   #
# --------------------------------------------------------------------------- #
def score(records: List[Record]) -> Dict[str, Any]:
    if not records:
        raise ValueError("swebench.score: empty record list")
    n = len(records)
    n_nonempty = n_wf = n_goldhit = 0
    total_lines = 0
    for r in records:
        patch = r.get("model_patch")
        if patch is None:  # not yet extracted (fresh predictions)
            patch = extract_patch(r.get("predicted_answer", "") or "")
            r["model_patch"] = patch
        if patch.strip():
            n_nonempty += 1
            total_lines += patch.count("\n")
            if _well_formed(patch):
                n_wf += 1
            gold_files = _patched_files(r.get("answer", "") or "")
            if gold_files and (_patched_files(patch) & gold_files):
                n_goldhit += 1
    return {
        "n": n,
        "non_empty_pct": round(100.0 * n_nonempty / n, 2),
        "well_formed_pct": round(100.0 * n_wf / n, 2),
        "gold_file_hit_pct": round(100.0 * n_goldhit / n, 2),
        "mean_patch_lines": round(total_lines / max(n_nonempty, 1), 1),
        "_note": "generation-quality gate only; resolution needs the official "
                 "docker harness (scripts/swebench_eval_README.md)",
    }


# --------------------------------------------------------------------------- #
# SCAFFOLD: real RESOLUTION scorer (wraps the official docker harness / sb-cli). #
# Runs OFF-CLUSTER only -- GPU nodes have no docker/podman (design doc §2).      #
# --------------------------------------------------------------------------- #
def score_resolution(preds_path: str, run_id: str,
                     dataset_name: str = "princeton-nlp/SWE-bench_Verified",
                     backend: str = "sbcli", max_workers: int = 8):
    """Turn a preds.jsonl into the official resolved-rate metric.

    NOT YET IMPLEMENTED -- pending the user's resolution-host ruling (design doc
    §2, §10). This is the REAL SWE-bench metric (score() above is only the
    generation-quality gate). It shells out to one of:

      backend="sbcli"  : `sb-cli submit swe-bench_verified test \\
                            --predictions_path <preds_path> --run_id <run_id>`
                          (official cloud eval; needs SWEBENCH_API_KEY).
      backend="docker" : `python -m swebench.harness.run_evaluation \\
                            --dataset_name <dataset_name> \\
                            --predictions_path <preds_path> \\
                            --max_workers <n> --run_id <run_id> --cache_level env`
                          (needs a docker x86_64 host, ~100-120 GB disk).
      backend="modal"  : the above with `--modal true` (needs a Modal account).

    Expected return (write it back into the results leaf as resolution.json)::

        {"n": 500, "resolved": <int>, "resolved_pct": <float>,
         "harness": "<backend>", "run_id": run_id, "report_path": "..."}

    TODO(user-go): pick the backend, confirm the report JSON schema, parse
    resolved / total out of it, and return the dict above.
    """
    raise NotImplementedError(
        "swebench.score_resolution is SCAFFOLD only. Resolution must run "
        "OFF-CLUSTER (no docker/podman on the GPU nodes). See "
        "scripts/swebench_eval_README.md and ours_doc/SWEBENCH_DESIGN.md §2.")


__all__ = ["load", "score", "score_resolution", "build_verified_oracle",
           "extract_patch", "dataset_info", "DATASETS", "ORACLE_SOURCE",
           "VERIFIED_N", "DEFAULT_MAX_NEW_TOKENS"]
