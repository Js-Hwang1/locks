"""Run RULER through vLLM for any method (fullkv / locks / quest).

RULER analogue of run_longbench_vllm.py. Loads the LOCAL per-model RULER
dataset ($KVCOMP_DATA_DIR/ruler/<model>/<length>, built by scripts/
build_ruler.py with the model's own tokenizer). Prompt construction is
token-parity with the research harness (kvcomp.prompting.build_prompt_texts +
head truncation), greedy decoding, per-record max_new_tokens; scoring via
kvcomp.benchmarks.ruler.score. Results land under
results/<model>-vllm/<tag>/ruler/<length>/<task>/<cr|B>/seed0/<part> mirroring
the harness layout (one leaf per task, so --subset all composes with single-task
runs).

Method / budget come from runner_common.configure_env (shared with every other
runner): --method fullkv|locks|quest, --budget B (matched-B token axis) or --cr.

Requires the self-contained vLLM stack on node-local /tmp (see
reference-cluster-fs-watchdog) and env:
  PYTHONPATH=/tmp/kvcomp_vllm24:$KVCOMP_ROOT/src
  LD_LIBRARY_PATH=<...>/nvidia/*/lib   XDG_CACHE_HOME=/tmp/kvcomp_cache24
  KVCOMP_DATA_DIR=$KVCOMP_ROOT/data   (container_exec.sh sets this)

Usage:
  python vllm/integration/run_ruler_vllm.py --length 16384 --subset niah_single_1 \
      --model llama3.1-8B --hf-id meta-llama/Llama-3.1-8B-Instruct \
      --method quest --budget 256 --block-size 16 [--limit 4]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import runner_common as rc

REPO = Path(__file__).resolve().parents[2]
CAP = 40960  # model-native context cap; prompts capped below this

# RULER's 13 synthetic tasks (== scripts/build_ruler.py TASKS == simonjegou/ruler).
TASKS = ["niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1",
         "niah_multikey_2", "niah_multikey_3", "niah_multivalue", "niah_multiquery",
         "vt", "cwe", "fwe", "qa_1", "qa_2"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--length", type=int, required=True,
                    choices=[4096, 8192, 16384, 32768],
                    help="RULER context-length config (on-disk subdir)")
    ap.add_argument("--subset", default="all",
                    help="RULER task name, or 'all' to run the 13 tasks")
    ap.add_argument("--seed", type=int, default=0)
    rc.add_common_args(ap, default_max_num_seqs=4)
    args = ap.parse_args()

    cr_dir, enforce_eager, max_num_seqs = rc.configure_env(args)

    import yaml
    from transformers import AutoTokenizer

    from kvcomp.benchmarks import ruler
    from kvcomp.prompting import build_prompt_texts

    cfg = yaml.safe_load((REPO / "configs" / "models" / f"{args.model}.yaml").read_text())
    thinking = bool(cfg.get("enable_thinking", False))
    max_ctx = int(cfg["max_context_length"]) if cfg.get("max_context_length") else 31000
    tok = AutoTokenizer.from_pretrained(args.hf_id)

    tasks = TASKS if args.subset == "all" else [args.subset]
    by_task: list[tuple[str, list]] = []
    for t in tasks:
        recs = ruler.load(f"{args.length}:{t}", model=args.model,
                          fraction=args.fraction, seed=0)
        if args.limit:
            recs = recs[: args.limit]
        recs = rc.slice_records(recs, args.record_slice)
        by_task.append((t, recs))
    records = [r for _, recs in by_task for r in recs]
    print(f"[runner] ruler/{args.length}/{args.subset}: {len(records)} records "
          f"({len(tasks)} tasks) tag={args.tag} method={rc.resolve_method(args)} "
          f"budget={args.budget or 'cr' + str(args.cr)}", flush=True)

    prompts, params, max_len = [], [], 0
    from vllm.inputs import TokensPrompt
    for r in records:
        ctx_text, q_text = build_prompt_texts(
            tok, r["context"], r["question"], r.get("answer_prefix", ""), thinking)
        q_ids = tok.encode(q_text, add_special_tokens=False)
        fit = min(max_ctx, CAP - len(q_ids) - int(r["max_new_tokens"]) - 8)
        ctx_ids = tok.encode(ctx_text, add_special_tokens=False)[:fit]
        ids = ctx_ids + q_ids
        prompts.append(TokensPrompt(prompt_token_ids=ids))
        params.append(rc.greedy_params(int(r["max_new_tokens"])))
        max_len = max(max_len, len(ids) + int(r["max_new_tokens"]) + 8)

    rc.stamp_record_env(args, records)
    llm, engine_kwargs = rc.make_llm(args, max_model_len=max_len,
                                     enforce_eager=enforce_eager,
                                     max_num_seqs=max_num_seqs)
    t0 = time.time()
    outs = llm.generate(prompts, params)
    wall = time.time() - t0
    for r, o in zip(records, outs):
        r["predicted_answer"] = o.outputs[0].text

    for t, recs in by_task:
        if not recs:
            continue
        metrics = ruler.score(recs)
        leaf = rc.leaf_dir(args, f"ruler/{args.length}", t, cr_dir)
        manifest = rc.base_manifest(
            args, benchmark="ruler", subset=f"{args.length}/{t}",
            enforce_eager=enforce_eager, max_num_seqs=max_num_seqs,
            n_records=len(recs), record_ids=[r.get("id", i) for i, r in enumerate(recs)],
            wall_s=wall, wall_time_shared_across_subsets=len(by_task) > 1,
            length=args.length, budget=args.budget,
            engine_kwargs={k: str(v) for k, v in engine_kwargs.items()})
        preds = [{"id": r.get("id", i), "answer": r.get("answer"),
                  "predicted_answer": r["predicted_answer"]}
                 for i, r in enumerate(recs)]
        rc.write_leaf(leaf, metrics, manifest, predictions=preds)
        print(f"DONE vllm/{args.tag}/ruler/{args.length}/{t} {cr_dir} "
              f"-> {metrics} | {round(wall, 1)}s", flush=True)


if __name__ == "__main__":
    main()
