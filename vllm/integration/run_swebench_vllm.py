"""Run SWE-bench (oracle retrieval setting) PATCH GENERATION through vLLM with
the dynkv plugin (or as FullKV reference).

Prompts are the OFFICIAL prebuilt oracle prompts (issue + gold-patch files +
<patch> format demo) from princeton-nlp/SWE-bench_Lite_oracle's ``text``
column — no repo snapshots needed. The instruction/demo sits at the END of the
text, so truncation is MIDDLE-mode (KVCOMP_TRUNC_MODE=middle set here,
env-respected), through kvcomp.prompting for parity.

Outputs:
  preds.jsonl        official {instance_id, model_name_or_path, model_patch}
                     — feed this to the docker-based official harness
                     elsewhere (scripts/swebench_eval_README.md; GPU nodes
                     here have no docker/podman).
  predictions.jsonl  raw generations + extracted patches (debugging).
  metrics.json       generation-quality gate (non-empty / well-formed /
                     gold-file-hit rates) via kvcomp.benchmarks.swebench.

Usage:
  python vllm/integration/run_swebench_vllm.py --tag fullkv --backend v1 \
      [--limit 10]
  python vllm/integration/run_swebench_vllm.py --tag dyn-topp95 --table topp \
      --topp 0.95 --cr 0.9 --backend v1 --fraction 0.1
"""
from __future__ import annotations

import argparse
import os
import time

import runner_common as rc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="lite-oracle",
                    choices=("lite-oracle", "full-oracle", "verified-oracle"),
                    help="SWE-bench oracle-prompt variant. 'verified-oracle' "
                         "(500) is SCAFFOLD: its oracle text is BUILT from the "
                         "full oracle set (swebench.build_verified_oracle) and "
                         "currently raises NotImplementedError until the build "
                         "path is approved — see ours_doc/SWEBENCH_DESIGN.md.")
    ap.add_argument("--max-new-tokens", type=int, default=1600)
    ap.add_argument("--enable-thinking", choices=("on", "off"), default="off",
                    help="chat-template thinking mode (default OFF: the "
                         "oracle prompt demands an immediate <patch> block)")
    rc.add_common_args(ap, default_max_num_seqs=8)
    args = ap.parse_args()

    # Official-style truncation for oracle prompts: instruction at the END of
    # the text => middle truncation (explicit env override respected).
    os.environ.setdefault("KVCOMP_TRUNC_MODE", "middle")

    cr_dir, enforce_eager, max_num_seqs = rc.configure_env(args)

    import yaml
    from transformers import AutoTokenizer

    from kvcomp.benchmarks import swebench
    from kvcomp.prompting import build_prompt_texts, truncate_ctx_ids

    cfg = yaml.safe_load(
        (rc.REPO / "configs" / "models" / f"{args.model}.yaml").read_text())
    thinking = args.enable_thinking == "on"
    max_ctx = int(cfg["max_context_length"]) if cfg.get("max_context_length") else 31000
    tok = AutoTokenizer.from_pretrained(
        args.hf_id, trust_remote_code=getattr(args, "trust_remote_code", False))

    records = swebench.load(args.dataset, fraction=args.fraction, seed=0)
    if args.limit:
        records = records[: args.limit]
    records = rc.slice_records(records, args.record_slice)
    print(f"[runner] swebench/{args.dataset}: {len(records)} records "
          f"tag={args.tag} budget={os.environ.get('KVCOMP_DYN_BUDGET', 'off')} "
          f"trunc={os.environ['KVCOMP_TRUNC_MODE']}", flush=True)

    from vllm.inputs import TokensPrompt
    prompts, params, max_len, n_trunc = [], [], 0, 0
    for r in records:
        ctx_text, q_text = build_prompt_texts(
            tok, r["context"], r["question"], r.get("answer_prefix", ""), thinking)
        q_ids = tok.encode(q_text, add_special_tokens=False)
        fit = min(max_ctx, args.cap - len(q_ids) - args.max_new_tokens - 8)
        raw = tok.encode(ctx_text, add_special_tokens=False)
        ctx_ids = truncate_ctx_ids(raw, fit)
        n_trunc += len(raw) > fit
        ids = ctx_ids + q_ids
        prompts.append(TokensPrompt(prompt_token_ids=ids))
        params.append(rc.greedy_params(args.max_new_tokens,
                                       temperature=args.temperature,
                                       top_p=args.top_p))
        max_len = max(max_len, len(ids) + args.max_new_tokens + 8)

    llm, engine_kwargs = rc.make_llm(args, max_model_len=max_len,
                                     enforce_eager=enforce_eager,
                                     max_num_seqs=max_num_seqs, cap=args.cap)
    t0 = time.time()
    outs = llm.generate(prompts, params)
    wall = time.time() - t0
    for r, o in zip(records, outs):
        r["predicted_answer"] = o.outputs[0].text
        r["_gen_tokens"] = len(o.outputs[0].token_ids)
        r["_finish_reason"] = o.outputs[0].finish_reason

    metrics = swebench.score(records)  # annotates model_patch in place
    latency = rc.request_latency(outs, wall) if args.latency_sidecar else None

    model_name = f"{args.hf_id}+{args.tag}"
    leaf = rc.leaf_dir(args, "swebench", args.dataset, cr_dir)
    manifest = rc.base_manifest(
        args, benchmark="swebench", subset=args.dataset,
        enforce_eager=enforce_eager, max_num_seqs=max_num_seqs,
        n_records=len(records), record_ids=[r["instance_id"] for r in records],
        wall_s=wall, max_new_tokens=args.max_new_tokens,
        enable_thinking=thinking, n_prompts_truncated=n_trunc,
        trunc_mode=os.environ["KVCOMP_TRUNC_MODE"],
        model_name_or_path=model_name,
        engine_kwargs={k: str(v) for k, v in engine_kwargs.items()},
        **{"dataset_" + k: v for k, v in swebench.dataset_info(args.dataset).items()})
    preds = [{"id": r["instance_id"], "instance_id": r["instance_id"],
              "task": r["task"], "answer": r["answer"],
              "model_patch": r["model_patch"],
              "gen_tokens": r["_gen_tokens"],
              "finish_reason": r["_finish_reason"],
              "predicted_answer": r["predicted_answer"]} for r in records]
    rc.write_leaf(leaf, metrics, manifest, predictions=preds, latency=latency)
    # Official harness input format.
    import json
    with open(leaf / "preds.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps({"instance_id": r["instance_id"],
                                "model_name_or_path": model_name,
                                "model_patch": r["model_patch"]},
                               ensure_ascii=False) + "\n")
    print(f"DONE vllm/{args.tag}/swebench/{args.dataset} {cr_dir} -> {metrics} "
          f"| {round(wall, 1)}s | preds: {leaf / 'preds.jsonl'}", flush=True)


if __name__ == "__main__":
    main()
