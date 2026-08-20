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
    ap.add_argument("--dataset", choices=("v1", "v2"), default="v1",
                    help="v1 = LongBench-v1 (head truncation, per-task metric; "
                         "the collected-results protocol, byte-unchanged). "
                         "v2 = LongBench-v2 MCQ (OFFICIAL THUDM protocol: "
                         "MIDDLE truncation to the model window, 128-token "
                         "direct answer via --subset 0shot, or the two-stage "
                         "CoT flow via --subset cot).")
    rc.add_common_args(ap, default_max_num_seqs=4)
    args = ap.parse_args()

    if args.dataset == "v2":
        # OFFICIAL LongBench-v2 truncation (THUDM pred.py): keep first+last
        # halves, drop the middle. Explicit env still wins (A/B probes).
        os.environ.setdefault("KVCOMP_TRUNC_MODE", "middle")

    cr_dir, enforce_eager, max_num_seqs = rc.configure_env(args)

    import yaml
    from transformers import AutoTokenizer

    from kvcomp.benchmarks import longbench, longbench_v2
    from kvcomp.prompting import build_prompt_texts, truncate_ctx_ids

    bench_mod = longbench_v2 if args.dataset == "v2" else longbench
    bench_leaf = "longbench_v2" if args.dataset == "v2" else "longbench"

    cfg = yaml.safe_load((REPO / "configs" / "models" / f"{args.model}.yaml").read_text())
    thinking = bool(cfg.get("enable_thinking", False))
    think_budget = int(os.environ.get("KVCOMP_THINK_BUDGET", "4096"))
    max_ctx = int(cfg["max_context_length"]) if cfg.get("max_context_length") else 31000
    tok = AutoTokenizer.from_pretrained(args.hf_id)

    records = bench_mod.load(args.subset, fraction=args.fraction, seed=0)
    if args.limit:
        records = records[: args.limit]
    records = rc.slice_records(records, args.record_slice)
    print(f"[runner] longbench/{args.subset}: {len(records)} records tag={args.tag} "
          f"method={rc.resolve_method(args)} "
          f"budget={args.budget or 'cr' + str(args.cr)}", flush=True)

    prompts, params, max_len, n_trunc = [], [], 0, 0
    from vllm.inputs import TokensPrompt
    for r in records:
        ctx_text, q_text = build_prompt_texts(
            tok, r["context"], r["question"], r.get("answer_prefix", ""), thinking)
        q_ids = tok.encode(q_text, add_special_tokens=False)
        if args.dataset == "v2":
            # OFFICIAL LongBench-v2 fit: the model's own window bounds the
            # prompt (contexts run to 2M words); question/choices are never
            # truncated -- the CONTEXT is, MIDDLE-mode (env set above), exactly
            # THUDM pred.py. v1 keeps its byte-unchanged head-slice protocol.
            fit = max_ctx - len(q_ids) - int(r["max_new_tokens"]) - 8
            raw = tok.encode(ctx_text, add_special_tokens=False)
            ctx_ids = truncate_ctx_ids(raw, fit)
            n_trunc += len(raw) > fit
        else:
            fit = min(max_ctx, 32768 - len(q_ids) - int(r["max_new_tokens"]) - 8)
            ctx_ids = tok.encode(ctx_text, add_special_tokens=False)[:fit]
        # thinking-only models (enable_thinking: true) get a generation
        # allowance for the <think> block ON TOP of the subset budget; the
        # context fit above is UNCHANGED (context parity with prior models),
        # the engine window grows instead. The byte-frozen scorer sees only
        # the post-</think> tail (stripped after generate). All prior models
        # have thinking=False -> gen_len == max_new_tokens, byte-identical.
        gen_len = int(r["max_new_tokens"])
        if thinking and args.dataset != "v2":
            gen_len += think_budget
        ids = ctx_ids + q_ids
        prompts.append(TokensPrompt(prompt_token_ids=ids))
        params.append(rc.greedy_params(gen_len))
        max_len = max(max_len, len(ids) + gen_len + 8)

    # rocketkv ONLY: its stage-1 prompt budget is a function of the record's
    # generation allowance (official infllm_utils.py:208 passes prompt_len +
    # max_new_tokens). No-op for every other method.
    rc.stamp_record_env(args, records)
    # v2: the engine window is the model's own context (contexts are huge and
    # middle-truncated to fit it); v1 keeps the collected-results 32768 cap.
    engine_len = max_len if args.dataset == "v2" else min(
        max_len, 32768 + (think_budget if thinking else 0))
    llm, engine_kwargs = rc.make_llm(args, max_model_len=engine_len,
                                     enforce_eager=enforce_eager,
                                     max_num_seqs=max_num_seqs,
                                     cap=max_ctx + 64 if args.dataset == "v2" else 40960)
    t0 = time.time()
    outs = llm.generate(prompts, params)
    wall = time.time() - t0
    n_think_unclosed = 0
    for r, o in zip(records, outs):
        text = o.outputs[0].text
        if thinking and args.dataset != "v2":
            # score only the post-think tail; an unclosed <think> stays as-is
            # (the scorer punishes it honestly) and is counted for the manifest.
            if "</think>" in text:
                text = text.split("</think>")[-1].lstrip("\n")
            else:
                n_think_unclosed += 1
        r["predicted_answer"] = text
    if thinking and args.dataset != "v2":
        print(f"[runner] think-strip: {n_think_unclosed}/{len(records)} unclosed "
              f"(budget +{think_budget})", flush=True)

    if args.dataset == "v2" and args.subset == "cot":
        # OFFICIAL CoT stage 2 (THUDM pred.py --cot): a SECOND, document-free
        # prompt extracts the letter from the stage-1 reasoning (128 tokens).
        from kvcomp.benchmarks.longbench_v2 import cot_extraction_prompt
        p2 = []
        for r in records:
            q2 = cot_extraction_prompt(r, r["predicted_answer"])
            p2.append(TokensPrompt(prompt_token_ids=tok.encode(
                q2, add_special_tokens=False)))
        _s2 = int(os.environ.get("LBV2_COT_STAGE2_TOKENS", "128"))
        outs2 = llm.generate(p2, [rc.greedy_params(_s2)] * len(p2))
        for r, o in zip(records, outs2):
            r["cot_reasoning"] = r["predicted_answer"]
            r["predicted_answer"] = o.outputs[0].text

    metrics = bench_mod.score(records)
    leaf = rc.leaf_dir(args, bench_leaf, args.subset, cr_dir)
    manifest = rc.base_manifest(
        args, benchmark=bench_leaf, subset=args.subset,
        enforce_eager=enforce_eager, max_num_seqs=max_num_seqs,
        n_records=len(records), n_prompts_truncated=n_trunc,
        trunc_mode=os.environ.get("KVCOMP_TRUNC_MODE", "head"), record_ids=[r.get("id", i) for i, r in enumerate(records)],
        wall_s=wall, budget=args.budget,
        engine_kwargs={k: str(v) for k, v in engine_kwargs.items()})
    preds = [{"id": r.get("id", i), "answer": r.get("answer"),
              "predicted_answer": r["predicted_answer"]}
             for i, r in enumerate(records)]
    rc.write_leaf(leaf, metrics, manifest, predictions=preds)
    print(f"DONE vllm/{args.tag}/{bench_leaf}/{args.subset} {cr_dir} -> {metrics} | "
          f"{round(wall, 1)}s", flush=True)


if __name__ == "__main__":
    main()
