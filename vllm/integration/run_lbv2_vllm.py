"""Run LongBench-v2 (multiple choice) through vLLM with the dynkv plugin.

Mirrors run_longbench_vllm.py but loads/scores via kvcomp.benchmarks.
longbench_v2 (simonjegou/LongBench-v2 0shot config; answers are a single
letter A-D; a record is correct iff the output contains "The correct answer
is (X)" / "... is X"). Prompt construction is token-parity with the research
harness (kvcomp.prompting.build_prompt_texts) with ONE protocol difference vs
LongBench-v1: the OFFICIAL LBv2 truncation is MIDDLE (THUDM pred.py keeps the
first+last halves) — this runner sets KVCOMP_TRUNC_MODE=middle (env override
respected) and truncates via kvcomp.prompting.truncate_ctx_ids.

Only the official non-CoT protocol ("0shot", max_new_tokens=128) is
supported; "cot" needs the two-stage extraction flow (see longbench_v2.
cot_extraction_prompt) and is rejected here.

Results land under results/<model>-vllm/<tag>/longbench-v2/<subset>/...
mirroring the harness layout (cf. results/qwen2.5-72B-it/nopress/longbench-v2).

Usage:
  python vllm/integration/run_lbv2_vllm.py --tag fullkv --backend v1 [--limit 8]
  python vllm/integration/run_lbv2_vllm.py --tag dyn-topp95 --table topp \
      --topp 0.95 --cr 0.9 --fraction 0.2 --backend v1
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Single source of truth for plugin materialization (honors KVCOMP_VLLM_SITE).
from run_longbench_vllm import ensure_plugin  # noqa: E402

# Model-native context cap (Qwen3-4B: 40960, no YaRN).
CAP = 40960


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="0shot",
                    help="LBv2 protocol config (only '0shot' supported)")
    ap.add_argument("--cr", type=float, default=0.9)
    ap.add_argument("--tag", default="dyn",
                    help="dyn | fullkv | free-form variant tag (e.g. dyn-topp95)")
    ap.add_argument("--model", default="qwen3-4B")
    ap.add_argument("--hf-id", default="Qwen/Qwen3-4B")
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--backend", choices=("v0", "v1"), default="v0",
                    help="v0 = monkeypatch plugin (enforce_eager, seqs=1); "
                         "v1 = real DynKVAttentionBackend")
    ap.add_argument("--max-num-seqs", type=int, default=0,
                    help="0 = backend default (v0: 1, v1: 4)")
    ap.add_argument("--table", default="",
                    help="sets KVCOMP_DYN_TABLE (empty = leave env as-is)")
    ap.add_argument("--topp", type=float, default=0.0,
                    help="sets KVCOMP_DYN_TOPP (0 = leave env as-is)")
    ap.add_argument("--enforce-eager", action="store_true",
                    help="force enforce_eager even with --backend v1")
    args = ap.parse_args()

    if args.subset != "0shot":
        raise SystemExit("run_lbv2_vllm: only --subset 0shot is supported "
                         "(cot needs the two-stage extraction flow)")

    # OFFICIAL LBv2 protocol: middle truncation (THUDM pred.py). Set before any
    # prompt is built; an explicit env override (ablations) is respected.
    os.environ.setdefault("KVCOMP_TRUNC_MODE", "middle")

    ensure_plugin(backend=args.backend)
    if args.tag == "fullkv":
        os.environ["KVCOMP_DYN_DISABLE"] = "1"
        cr_dir = "cr0"
    else:
        os.environ.pop("KVCOMP_DYN_DISABLE", None)
        os.environ["KVCOMP_DYN_BUDGET"] = str(round(1.0 - args.cr, 4))
        cr_dir = f"cr{args.cr:g}"
    if args.table:
        os.environ["KVCOMP_DYN_TABLE"] = args.table
    if args.topp:
        os.environ["KVCOMP_DYN_TOPP"] = str(args.topp)
    enforce_eager = args.backend == "v0" or args.enforce_eager
    max_num_seqs = args.max_num_seqs or (1 if args.backend == "v0" else 4)

    import yaml
    from transformers import AutoTokenizer

    from kvcomp.benchmarks import longbench_v2
    from kvcomp.prompting import build_prompt_texts, truncate_ctx_ids

    cfg = yaml.safe_load((REPO / "configs" / "models" / f"{args.model}.yaml").read_text())
    thinking = bool(cfg.get("enable_thinking", False))
    max_ctx = int(cfg["max_context_length"]) if cfg.get("max_context_length") else 31000
    tok = AutoTokenizer.from_pretrained(args.hf_id)

    records = longbench_v2.load(args.subset, fraction=args.fraction, seed=0)
    if args.limit:
        records = records[: args.limit]
    print(f"[runner] longbench-v2/{args.subset}: {len(records)} records "
          f"tag={args.tag} budget={os.environ.get('KVCOMP_DYN_BUDGET', 'off')} "
          f"trunc={os.environ['KVCOMP_TRUNC_MODE']}", flush=True)

    prompts, params, max_len = [], [], 0
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    for r in records:
        ctx_text, q_text = build_prompt_texts(
            tok, r["context"], r["question"], r.get("answer_prefix", ""), thinking)
        q_ids = tok.encode(q_text, add_special_tokens=False)
        fit = min(max_ctx, CAP - len(q_ids) - int(r["max_new_tokens"]) - 8)
        ctx_ids = truncate_ctx_ids(
            tok.encode(ctx_text, add_special_tokens=False), fit)
        ids = ctx_ids + q_ids
        prompts.append(TokensPrompt(prompt_token_ids=ids))
        params.append(SamplingParams(temperature=0,
                                     max_tokens=int(r["max_new_tokens"])))
        max_len = max(max_len, len(ids) + int(r["max_new_tokens"]) + 8)

    llm = LLM(model=args.hf_id, gpu_memory_utilization=0.85,
              max_model_len=min(max_len, CAP), enforce_eager=enforce_eager,
              max_num_seqs=max_num_seqs)
    t0 = time.time()
    outs = llm.generate(prompts, params)
    wall = round(time.time() - t0, 1)
    for r, o in zip(records, outs):
        r["predicted_answer"] = o.outputs[0].text

    metrics = longbench_v2.score(records)
    part = f"frac{args.fraction:g}" if args.fraction < 1.0 else "full"
    if args.limit:
        part = f"limit{args.limit}"      # never clobber full-run artifacts
    rd = (REPO / "results" / f"{args.model}-vllm" / args.tag / "longbench-v2"
          / args.subset / cr_dir / "seed0" / part)
    rd.mkdir(parents=True, exist_ok=True)
    import vllm as _vllm
    (rd / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    (rd / "manifest.json").write_text(json.dumps({
        "engine": f"vllm-{_vllm.__version__}", "tag": args.tag, "cr": args.cr,
        "benchmark": "longbench-v2", "subset": args.subset,
        "n_records": len(records), "wall_time_s": wall, "limit": args.limit,
        "backend": args.backend, "enforce_eager": enforce_eager,
        "max_num_seqs": max_num_seqs,
        "trunc_mode": os.environ["KVCOMP_TRUNC_MODE"],
        "dyn_env": {k: v for k, v in os.environ.items()
                    if k.startswith("KVCOMP_DYN_")}}, indent=2))
    print(f"DONE vllm/{args.tag}/longbench-v2/{args.subset} {cr_dir} -> "
          f"{metrics} | {wall}s", flush=True)


if __name__ == "__main__":
    main()
