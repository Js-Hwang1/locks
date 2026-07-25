"""Run LongBench-v1 through vLLM with the dynkv plugin (or as FullKV reference).

Prompt construction is token-parity with the research harness
(kvcomp.engine.generate._build_prompt_ids + head truncation), greedy decoding,
per-record max_new_tokens; scoring via kvcomp.benchmarks.longbench.score.
Results land under results/<model>-vllm/<tag>/longbench/<subset>/... mirroring
the harness layout.

Requires the self-contained vLLM stack on node-local /tmp (see
reference-cluster-fs-watchdog) and env:
  PYTHONPATH=/tmp/kvcomp_vllm:$KVCOMP_ROOT/src
  LD_LIBRARY_PATH=<...>/nvidia/*/lib   XDG_CACHE_HOME=/tmp/kvcomp_cache

Usage:
  python vllm/integration/run_longbench_vllm.py --subset samsum --cr 0.95 \
      --tag dyn [--limit 8]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# The active vLLM stack prefix (must match the PYTHONPATH the run uses).
SITE = Path(os.environ.get("KVCOMP_VLLM_SITE", "/tmp/kvcomp_vllm"))


def ensure_plugin(backend: str = "v0") -> None:
    """Materialize the plugin module + entry-point dist-info into the vLLM
    site dir (node-local, volatile) so load_general_plugins() finds it in
    every process, including the spawned EngineCore.

    backend="v0": the dense-then-overwrite FlashAttentionImpl.forward
    monkeypatch (dynkv_plugin.py; requires enforce_eager + max_num_seqs=1).
    backend="v1": the real DynKVAttentionBackend (dynkv_backend_v1.py;
    batch>1 + piecewise cudagraphs, real kernels with eager fallback).
    backend="quest": the standalone, genuinely-sparse Quest backend in
    src/quest (QuestAttentionBackend; a FlashAttentionBackend subclass -- NO
    redundant dense pass, per-query-head page selection, enforce_eager). It is
    importable via PYTHONPATH=$KVCOMP_ROOT/src, so nothing is copied; only the
    entry point (name "quest") is materialized. VLLM_PLUGINS="quest" then loads
    exactly this backend (excluding the auto-loading locks plugin, name "locks").
    The single dynkv dist-info is rewritten each call for v0/v1, so exactly ONE
    dynkv entry point exists no matter what ran before; the quest dist-info is
    separate (filtered by name), so quest and locks/dynkv can coexist in SITE.
    """
    assert backend in ("v0", "v1", "quest", "magicpig", "rkv", "snapkv", "lse", "shadowkv",
                       "locks", "kvzip", "pariskv", "rocketkv", "triattention", "tova",
                       "lazyeviction"), backend
    shutil.copy(REPO / "vllm" / "integration" / "dynkv_plugin.py",
                SITE / "dynkv_plugin.py")
    shutil.copy(REPO / "vllm" / "integration" / "dynkv_backend_v1.py",
                SITE / "dynkv_backend_v1.py")
    # The v1 backend's Triton kernels import as vllm.kernels.select_pages /
    # vllm.kernels.sparse_decode: copy the repo kernel modules into the
    # installed vllm's kernels/ package (never its __init__.py). Missing
    # files are fine — the backend falls back to the eager path.
    kdst = SITE / "vllm" / "kernels"
    if kdst.is_dir():
        for src in sorted((REPO / "vllm" / "kernels").glob("*.py")):
            if src.name != "__init__.py":
                shutil.copy(src, kdst / src.name)
    if backend == "quest":
        # Standalone src/quest backend: entry point only (module on PYTHONPATH).
        di = SITE / "quest_backend-0.1.dist-info"
        di.mkdir(exist_ok=True)
        (di / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: quest-backend\nVersion: 0.1\n")
        (di / "entry_points.txt").write_text(
            "[vllm.general_plugins]\nquest = quest.backend.register:register\n")
        (di / "RECORD").write_text("")
    elif backend == "magicpig":
        # Standalone src/magicpig backend: entry point only (module on PYTHONPATH).
        di = SITE / "magicpig_backend-0.1.dist-info"
        di.mkdir(exist_ok=True)
        (di / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: magicpig-backend\nVersion: 0.1\n")
        (di / "entry_points.txt").write_text(
            "[vllm.general_plugins]\nmagicpig = magicpig.backend.register:register\n")
        (di / "RECORD").write_text("")
    elif backend in ("rkv", "snapkv", "lse", "locks", "shadowkv", "kvzip",
                     "pariskv", "rocketkv", "triattention", "tova", "lazyeviction"):
        # Standalone src/rkv, src/snapkv, src/lse, src/locks, src/kvzip,
        # src/pariskv: entry point only (module already on PYTHONPATH).
        di = SITE / f"{backend}_backend-0.1.dist-info"
        di.mkdir(exist_ok=True)
        (di / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {backend}-backend\nVersion: 0.1\n")
        (di / "entry_points.txt").write_text(
            f"[vllm.general_plugins]\n{backend} = {backend}.backend.register:register\n")
        (di / "RECORD").write_text("")
    else:
        module = {"v0": "dynkv_plugin", "v1": "dynkv_backend_v1"}[backend]
        di = SITE / "dynkv_plugin-0.1.dist-info"
        di.mkdir(exist_ok=True)
        (di / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: dynkv-plugin\nVersion: 0.1\n")
        (di / "entry_points.txt").write_text(
            f"[vllm.general_plugins]\ndynkv = {module}:register\n")
        (di / "RECORD").write_text("")
    # Shadow the NGC container's ambient flash-attn: it is ABI-incompatible
    # with this stack's torch and dies with a bare ImportError (undefined
    # symbol), which escapes vLLM's suppress(ModuleNotFoundError) guards.
    # vLLM uses its vendored vllm_flash_attn; nothing here needs the real one.
    stub = SITE / "flash_attn"
    stub.mkdir(exist_ok=True)
    (stub / "__init__.py").write_text(
        'raise ModuleNotFoundError(\n'
        '    "flash_attn stubbed out (kvcomp): ambient NGC build is '
        'ABI-incompatible")\n')


def main() -> None:
    import runner_common as rc  # function-level: avoids the circular import
    #                             (runner_common imports ensure_plugin from here)
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", required=True)
    ap.add_argument("--seed", type=int, default=0)
    rc.add_common_args(ap, default_max_num_seqs=4)
    args = ap.parse_args()

    cr_dir, enforce_eager, max_num_seqs = rc.configure_env(args)

    import yaml
    from transformers import AutoTokenizer

    from kvcomp.benchmarks import longbench
    from kvcomp.prompting import build_prompt_texts

    cfg = yaml.safe_load((REPO / "configs" / "models" / f"{args.model}.yaml").read_text())
    thinking = bool(cfg.get("enable_thinking", False))
    max_ctx = int(cfg["max_context_length"]) if cfg.get("max_context_length") else 31000
    tok = AutoTokenizer.from_pretrained(args.hf_id)

    records = longbench.load(args.subset, fraction=args.fraction, seed=0)
    if args.limit:
        records = records[: args.limit]
    records = rc.slice_records(records, args.record_slice)
    print(f"[runner] longbench/{args.subset}: {len(records)} records tag={args.tag} "
          f"method={rc.resolve_method(args)} "
          f"budget={args.budget or 'cr' + str(args.cr)}", flush=True)

    prompts, params, max_len = [], [], 0
    from vllm.inputs import TokensPrompt
    for r in records:
        ctx_text, q_text = build_prompt_texts(
            tok, r["context"], r["question"], r.get("answer_prefix", ""), thinking)
        q_ids = tok.encode(q_text, add_special_tokens=False)
        fit = min(max_ctx, 32768 - len(q_ids) - int(r["max_new_tokens"]) - 8)
        ctx_ids = tok.encode(ctx_text, add_special_tokens=False)[:fit]
        ids = ctx_ids + q_ids
        prompts.append(TokensPrompt(prompt_token_ids=ids))
        params.append(rc.greedy_params(int(r["max_new_tokens"])))
        max_len = max(max_len, len(ids) + int(r["max_new_tokens"]) + 8)

    # rocketkv ONLY: its stage-1 prompt budget is a function of the record's
    # generation allowance (official infllm_utils.py:208 passes prompt_len +
    # max_new_tokens). No-op for every other method.
    rc.stamp_record_env(args, records)
    llm, engine_kwargs = rc.make_llm(args, max_model_len=min(max_len, 32768),
                                     enforce_eager=enforce_eager,
                                     max_num_seqs=max_num_seqs)
    t0 = time.time()
    outs = llm.generate(prompts, params)
    wall = time.time() - t0
    for r, o in zip(records, outs):
        r["predicted_answer"] = o.outputs[0].text

    metrics = longbench.score(records)
    leaf = rc.leaf_dir(args, "longbench", args.subset, cr_dir)
    manifest = rc.base_manifest(
        args, benchmark="longbench", subset=args.subset,
        enforce_eager=enforce_eager, max_num_seqs=max_num_seqs,
        n_records=len(records), record_ids=[r.get("id", i) for i, r in enumerate(records)],
        wall_s=wall, budget=args.budget,
        engine_kwargs={k: str(v) for k, v in engine_kwargs.items()})
    preds = [{"id": r.get("id", i), "answer": r.get("answer"),
              "predicted_answer": r["predicted_answer"]}
             for i, r in enumerate(records)]
    rc.write_leaf(leaf, metrics, manifest, predictions=preds)
    print(f"DONE vllm/{args.tag}/longbench/{args.subset} {cr_dir} -> {metrics} | "
          f"{round(wall, 1)}s", flush=True)


if __name__ == "__main__":
    main()
