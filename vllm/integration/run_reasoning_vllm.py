"""Run the reasoning suite (MATH-500 / AIME 24+25) through vLLM with the dynkv
plugin (or as FullKV reference).

Short prompts, LONG generations: the KV cache the method selects over is
mostly built at DECODE time (thinking tokens), so this suite probes the
decode-time selection path directly. Prompt construction flows through
kvcomp.prompting.build_prompt_texts (context="" + problem-as-question) for
parity with every other runner; answers are scored by
kvcomp.benchmarks.reasoning (boxed extraction + Hendrycks-MATH normalization).

Thinking mode: --enable-thinking on|off (default ON — Qwen3-4B is a thinking
model and AIME/MATH are its thinking benchmarks; recorded in the manifest).
Decoding: greedy by default; pass --temperature 0.6 --top-p 0.95 --top-k 20
for the Qwen3-recommended sampling config (seeded).

Results land under results/<model>-vllm/<tag>/reasoning/<subset>/... mirroring
the other runners; --record-slice i/n shards records for bench_matrix.

Usage:
  python vllm/integration/run_reasoning_vllm.py --subset math500 --tag fullkv \
      --backend v1 --max-num-seqs 32 [--limit 10]
  python vllm/integration/run_reasoning_vllm.py --subset aime --tag dyn-topp95 \
      --table topp --topp 0.95 --cr 0.9 --backend v1
"""
from __future__ import annotations

import argparse
import time

import runner_common as rc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="math500",
                    help="comma list of math500|aime24|aime25; 'aime' = "
                         "aime24,aime25; 'all' = math500,aime24,aime25")
    ap.add_argument("--max-new-tokens", type=int, default=0,
                    help="0 = per-subset default (math500: 4096, aime: 8192)")
    ap.add_argument("--enable-thinking", choices=("on", "off"), default="on",
                    help="chat-template thinking mode (default ON for "
                         "AIME/MATH; recorded in the manifest)")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 = greedy (default). Qwen3 thinking-recommended "
                         "sampling: 0.6 with --top-p 0.95 --top-k 20")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0,
                    help="sampling seed (used only when temperature > 0)")
    ap.add_argument("--avg-k", type=int, default=1,
                    help="samples/problem for avg@k (vLLM n=k; AIME standard 4+). "
                         "Requires --temperature > 0.")
    rc.add_common_args(ap, default_max_num_seqs=32)
    args = ap.parse_args()
    if args.avg_k > 1 and args.temperature <= 0:
        ap.error("--avg-k > 1 needs --temperature > 0 (avg@k over sampled draws)")

    subsets = {"aime": "aime24,aime25",
               "all": "math500,aime24,aime25"}.get(args.subset, args.subset)
    subsets = [s.strip() for s in subsets.split(",") if s.strip()]

    cr_dir, enforce_eager, max_num_seqs = rc.configure_env(args)
    import os

    from transformers import AutoTokenizer

    from kvcomp.benchmarks import livecodebench, reasoning
    from kvcomp.prompting import build_prompt_texts

    def _mod(subset):
        # lcb = LiveCodeBench (execution-scored); everything else = the
        # answer-matched reasoning suite. Same load()/score() contract.
        return livecodebench if subset == "lcb" else reasoning

    thinking = args.enable_thinking == "on"
    tok = AutoTokenizer.from_pretrained(args.hf_id)

    by_subset = []
    for s in subsets:
        recs = _mod(s).load(s, fraction=args.fraction, seed=0)
        if args.limit:
            recs = recs[: args.limit]
        recs = rc.slice_records(recs, args.record_slice)
        by_subset.append((s, recs))
    records = [r for _, recs in by_subset for r in recs]
    print(f"[runner] reasoning/{'+'.join(subsets)}: {len(records)} records "
          f"tag={args.tag} budget={os.environ.get('KVCOMP_DYN_BUDGET', 'off')} "
          f"thinking={thinking} T={args.temperature}", flush=True)

    from vllm.inputs import TokensPrompt
    prompts, params, max_len = [], [], 0
    for r in records:
        ctx_text, q_text = build_prompt_texts(
            tok, r["context"], r["question"], r.get("answer_prefix", ""), thinking)
        ids = (tok.encode(ctx_text, add_special_tokens=False)
               + tok.encode(q_text, add_special_tokens=False))
        max_new = args.max_new_tokens or int(r["max_new_tokens"])
        r["_max_new"] = max_new
        prompts.append(TokensPrompt(prompt_token_ids=ids))
        params.append(rc.greedy_params(
            max_new, temperature=args.temperature, top_p=args.top_p,
            top_k=args.top_k, seed=args.seed, n=args.avg_k))
        max_len = max(max_len, len(ids) + max_new + 8)

    # rocketkv ONLY (no-op otherwise): the record generation allowance drives
    # its stage-1/stage-2 budget split, exactly as in the official pipeline.
    rc.stamp_record_env(args, records)
    llm, engine_kwargs = rc.make_llm(args, max_model_len=max_len,
                                     enforce_eager=enforce_eager,
                                     max_num_seqs=max_num_seqs)
    t0 = time.time()
    outs = llm.generate(prompts, params)
    wall = time.time() - t0
    # collect the avg_k sampled completions per record (vLLM n=avg_k)
    for r, o in zip(records, outs):
        r["_samples"] = [c.text for c in o.outputs]
        r["_gen_tokens"] = [len(c.token_ids) for c in o.outputs]
        r["_finish_reason"] = [c.finish_reason for c in o.outputs]

    latency = rc.request_latency(outs, wall) if args.latency_sidecar else None

    import statistics as st
    sampling = {"temperature": args.temperature, "seed": args.seed, "avg_k": args.avg_k}
    if args.temperature > 0:
        sampling.update(top_p=args.top_p, top_k=args.top_k)
    for s, recs in by_subset:
        if not recs:
            print(f"[runner] reasoning/{s}: empty slice, skipped", flush=True)
            continue
        # avg@k: score each of the k samples, average per record, mean over records.
        per_rec, preds, extracted_ct = [], [], 0
        gen_toks, n_capped = [], 0
        for r in recs:
            ks = []
            for si, txt in enumerate(r["_samples"]):
                rr = dict(r)
                rr["predicted_answer"] = txt
                _mod(s).score([rr])  # annotates rr in place
                ks.append(1.0 if rr["correct"] else 0.0)
                extracted_ct += int(rr.get("extracted_answer") not in (None, ""))
                gen_toks.append(r["_gen_tokens"][si])
                n_capped += int(r["_finish_reason"][si] == "length")
                preds.append({"id": r["id"], "task": r["task"], "sample": si,
                              "answer": r["answer"],
                              "extracted_answer": rr.get("extracted_answer"),
                              "correct": rr["correct"], "predicted_answer": txt,
                              "gen_tokens": r["_gen_tokens"][si],
                              "finish_reason": r["_finish_reason"][si]})
            per_rec.append(sum(ks) / len(ks))
        n_samp = len(recs) * args.avg_k
        # token accounting: rambling (degraded output) shows up as high avg_gen_tokens
        # and a high fraction hitting the length cap (never concluding).
        metrics = {"accuracy": round(100.0 * st.mean(per_rec), 2),
                   "avg_k": args.avg_k, "n": len(recs),
                   "extraction_rate": round(100.0 * extracted_ct / max(1, n_samp), 2),
                   "avg_gen_tokens": round(st.mean(gen_toks), 1) if gen_toks else 0,
                   "max_gen_tokens": max(gen_toks) if gen_toks else 0,
                   "frac_length_capped": round(n_capped / max(1, len(gen_toks)), 3)}
        leaf = rc.leaf_dir(args, "reasoning", s, cr_dir)
        manifest = rc.base_manifest(
            args, benchmark="reasoning", subset=s,
            enforce_eager=enforce_eager, max_num_seqs=max_num_seqs,
            n_records=len(recs), record_ids=[r["id"] for r in recs],
            wall_s=wall,  # engine shared across subsets: joint wall time
            wall_time_shared_across_subsets=len(by_subset) > 1,
            enable_thinking=thinking, sampling=sampling, budget=args.budget,
            max_new_tokens=args.max_new_tokens or reasoning.DEFAULT_MAX_NEW_TOKENS[s],
            engine_kwargs={k: str(v) for k, v in engine_kwargs.items()},
            **{"dataset_" + k: v for k, v in _mod(s).dataset_info(s).items()})
        rc.write_leaf(leaf, metrics, manifest, predictions=preds, latency=latency)
        print(f"DONE vllm/{args.tag}/reasoning/{s} {cr_dir} -> {metrics} | "
              f"{round(wall, 1)}s (shared engine)", flush=True)


if __name__ == "__main__":
    main()
