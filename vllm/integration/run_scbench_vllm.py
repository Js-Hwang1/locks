"""Run SCBench (multi-turn shared-context) through vLLM with the dynkv plugin
(or as FullKV reference).

Protocol (MInference-faithful, via the vendored kvcomp.benchmarks.scbench):
each record = one long shared context + N sequential turns. Turn prompts come
from scbench.build_prompts (create_multiturn_prompt: turn 0 = templated
context+question, turns 1+ = self-contained continuation strings embedding the
GOLDEN previous answer). The conversation ACCUMULATES: our per-record token
stream is  trunc(turn0_ids) + gen0 + turn1_ids + gen1 + ...  — the same KV
stream MInference builds by reusing past_key_values, realized here by
re-prefilling the accumulated ids each turn (our method compresses at DECODE
time only; prefill is untouched, so re-prefill is correctness-neutral, just
wasteful). --prefix-caching ON lets vLLM reuse the accumulated prefix KV
across turns (identical token stream, same engine args; default OFF because
the collected quality lines all ran without it and its interaction with the
dynkv backend is unvalidated).

Turn-0 truncation is MInference's: middle-truncate to max_input_length(task,
max_new, n_turns, MAX_SEQ) with MAX_SEQ = model cap (40960 for Qwen3-4B), so
every turn's generation budget fits. Qwen3 thinking mode is disabled inside
scbench.build_prompts (MInference parity).

Scoring: per-turn predictions -> kvcomp.benchmarks.scbench.score (vendored
compute_scores + per-turn breakdown). Results land under
results/<model>-vllm/<tag>/scbench/<task>/... ; --record-slice i/n shards
records per task for bench_matrix.

Usage:
  python vllm/integration/run_scbench_vllm.py --tasks scbench_kv --tag fullkv \
      --backend v1 [--limit 4]
  python vllm/integration/run_scbench_vllm.py --tag dyn-topp95 --table topp \
      --topp 0.95 --cr 0.9 --backend v1   # default 5-task set
"""
from __future__ import annotations

import argparse
import time

import runner_common as rc

# Default task set: retr.kv, retr.prefix-suffix, retr.multihop (vt = variable
# tracking), one QA, one summarization — the bench_matrix starter group.
DEFAULT_TASKS = ("scbench_kv,scbench_prefix_suffix,scbench_vt,"
                 "scbench_qa_eng,scbench_summary")

# Safety margin under the model cap for the MInference input-length budget.
MARGIN = 128


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=DEFAULT_TASKS,
                    help="comma list of SCBench task configs "
                         "(e.g. scbench_kv,scbench_qa_eng)")
    ap.add_argument("--prefix-caching", action="store_true",
                    help="enable vLLM prefix caching so the accumulated "
                         "multi-turn prefix KV is reused across turns "
                         "(same token stream + engine args; OFF by default — "
                         "unvalidated with the dynkv backend)")
    ap.add_argument("--max-turns", type=int, default=0,
                    help="cap turns per record (0 = all turns; smoke aid)")
    rc.add_common_args(ap, default_max_num_seqs=4)
    args = ap.parse_args()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    cr_dir, enforce_eager, max_num_seqs = rc.configure_env(args)
    import os

    from transformers import AutoTokenizer

    from kvcomp.benchmarks import scbench

    tok = AutoTokenizer.from_pretrained(args.hf_id)
    eos_id = tok.eos_token_id

    by_task = []
    for t in tasks:
        recs = scbench.load(t, fraction=args.fraction, seed=0)
        if args.limit:
            recs = recs[: args.limit]
        recs = rc.slice_records(recs, args.record_slice)
        by_task.append((t, recs))
    n_total = sum(len(r) for _, r in by_task)
    print(f"[runner] scbench/{'+'.join(tasks)}: {n_total} records "
          f"tag={args.tag} budget={os.environ.get('KVCOMP_DYN_BUDGET', 'off')} "
          f"prefix_caching={args.prefix_caching}", flush=True)

    llm, engine_kwargs = rc.make_llm(
        args, max_model_len=rc.CAP, enforce_eager=enforce_eager,
        max_num_seqs=max_num_seqs, enable_prefix_caching=args.prefix_caching)
    from vllm.inputs import TokensPrompt

    max_seq = rc.CAP - MARGIN
    for task, recs in by_task:
        if not recs:
            print(f"[runner] scbench/{task}: empty slice, skipped", flush=True)
            continue
        t0 = time.time()
        max_new = scbench.max_new_tokens_for(task)
        encs, states = [], []
        for r in recs:
            enc = scbench.build_prompts(r, tok)  # MInference prompt bundle
            gts = scbench.ground_truth(r)
            budget = scbench.max_input_length(task, r["max_new_tokens"],
                                              r["n_turns"], max_seq)
            ids = scbench.truncate_first_prompt_tokens(enc["prompts"][0], tok,
                                                       budget)
            n_turns = len(enc["prompts"])
            if args.max_turns:
                n_turns = min(n_turns, args.max_turns)
            encs.append((enc, gts, n_turns))
            states.append(list(ids))
            r["turns"] = []
        turn_walls = []
        for turn in range(max(nt for _, _, nt in encs)):
            alive = [i for i, (_, _, nt) in enumerate(encs) if turn < nt]
            if not alive:
                break
            prompts, params = [], []
            for i in alive:
                enc, _, _ = encs[i]
                budget_new = scbench.turn_max_new_tokens(max_new, turn, enc)
                # defensive overflow guard (MInference budgets upfront, but a
                # rambling generation could overshoot): middle-clip the
                # accumulated ids so prompt + generation fits the cap.
                room = rc.CAP - budget_new - 8
                if len(states[i]) > room:
                    print(f"[runner] scbench/{task} rec{i} turn{turn}: "
                          f"accumulated {len(states[i])} ids > {room}, "
                          f"middle-clipped", flush=True)
                    half = room // 2
                    states[i] = states[i][:half] + states[i][-half:]
                prompts.append(TokensPrompt(prompt_token_ids=list(states[i])))
                params.append(rc.greedy_params(budget_new))
            tw0 = time.time()
            outs = llm.generate(prompts, params)
            tw = time.time() - tw0
            gen_tok = 0
            for i, o in zip(alive, outs):
                enc, gts, nt = encs[i]
                pred = o.outputs[0].text
                out_ids = list(o.outputs[0].token_ids)
                gen_tok += len(out_ids)
                turn_rec = {"id": recs[i].get("example", {}).get("id", i),
                            "turn_idx": turn, "prediction": pred,
                            "ground_truth": gts[turn]}
                if isinstance(enc.get("task"), list):  # mixed-task configs
                    turn_rec["task"] = enc["task"][turn]
                # carry the metadata the vendored scorer needs (repoqa: repo/
                # lang per example + func name per turn; _write_preds_jsonl
                # forwards exactly these keys when present)
                eg = recs[i].get("example", {})
                mt = eg.get("multi_turns") or []
                if eg.get("repo") is not None:
                    turn_rec["repo"] = eg["repo"]
                if eg.get("lang") is not None:
                    turn_rec["lang"] = eg["lang"]
                if turn < len(mt) and mt[turn].get("name") is not None:
                    turn_rec["func_name"] = mt[turn]["name"]
                recs[i]["turns"].append(turn_rec)
                if turn + 1 < nt:
                    # accumulate: generated ids (+eos if the engine stripped
                    # it) + the next continuation chunk — the MInference
                    # KV-reuse stream.
                    if (o.outputs[0].finish_reason == "stop" and eos_id is not None
                            and (not out_ids or out_ids[-1] != eos_id)):
                        out_ids.append(eos_id)
                    nxt = tok.encode(enc["prompts"][turn + 1],
                                     add_special_tokens=False)
                    states[i] = states[i] + out_ids + nxt
            turn_walls.append({"turn": turn, "n_requests": len(alive),
                               "wall_s": round(tw, 2), "gen_tokens": gen_tok,
                               "gen_tok_per_s": round(gen_tok / tw, 1)})
        wall = time.time() - t0

        metrics = scbench.score(recs)
        leaf = rc.leaf_dir(args, "scbench", task, cr_dir)
        manifest = rc.base_manifest(
            args, benchmark="scbench", subset=task,
            enforce_eager=enforce_eager, max_num_seqs=max_num_seqs,
            n_records=len(recs),
            record_ids=[r.get("example", {}).get("id", i)
                        for i, r in enumerate(recs)],
            wall_s=wall,
            dataset="microsoft/SCBench", dataset_split="test",
            max_new_tokens=max_new, max_turns=args.max_turns or None,
            prefix_caching=args.prefix_caching,
            protocol="multi-turn accumulated ids, re-prefill per turn "
                     "(MInference create_multiturn_prompt, golden context)",
            engine_kwargs={k: str(v) for k, v in engine_kwargs.items()})
        preds = [{"id": r.get("example", {}).get("id", i), "task": task,
                  "n_turns": len(r["turns"]), "turns": r["turns"]}
                 for i, r in enumerate(recs)]
        latency = ({"per_turn": turn_walls, "wall_s": round(wall, 2),
                    "records_per_min": round(60.0 * len(recs) / wall, 3),
                    "_note": "per-turn generate() waves; serving numbers "
                             "come from bench_serve.py"}
                   if args.latency_sidecar else None)
        rc.write_leaf(leaf, metrics, manifest, predictions=preds, latency=latency)
        print(f"DONE vllm/{args.tag}/scbench/{task} {cr_dir} -> "
              f"avg={metrics.get('average')} per_turn={metrics.get('per_turn')} "
              f"| {round(wall, 1)}s", flush=True)


if __name__ == "__main__":
    main()
