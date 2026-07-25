"""Run InfiniteBench (∞Bench) through vLLM for any method (fullkv / locks / ...).

InfiniteBench analogue of run_longbench_vllm.py. Loads a single ∞Bench task via
kvcomp.benchmarks.infinitebench.load (local jsonl at
$KVCOMP_DATA_DIR/infinitebench/<task>.jsonl, else a one-file hub download).
Prompt construction is token-parity with the research harness
(kvcomp.prompting.build_prompt_texts + context truncation), greedy decoding,
per-record max_new_tokens; scoring via kvcomp.benchmarks.infinitebench.score.
Results land under
results/<model>-vllm/<tag>/infinitebench/<task>/<cr|B>/seed0/<part> mirroring
the LongBench/RULER layout.

Two ∞Bench-specific deviations from run_longbench_vllm.py, both because ∞Bench
is a LONG-context (100-200K token) benchmark on a 1M-context model:
  * --max-model-len (default 131072) replaces LongBench's hard 32768 fit; it is
    passed to make_llm as ``cap`` so the model's own context is honored (the
    default runner_common.CAP=40960 is a Qwen3-4B cap, wrong for ∞Bench).
  * context truncation uses kvcomp.prompting.truncate_ctx_ids with
    KVCOMP_TRUNC_MODE default "middle" (the official ∞Bench truncate_input
    manner="middle": keep head+tail of the book so a mid-context needle
    survives). The trailing query+cue (``question``) is always kept intact.
  * --trust-remote-code: GLM-4-9B-chat-1M uses the ChatGLM4 tokenizer + custom
    remote code; both the tokenizer load and the vLLM engine need it.

Method / budget come from runner_common.configure_env (shared with every other
runner): --method fullkv|locks|quest|..., --budget B or --cr.

Requires the self-contained vLLM stack on node-local /tmp (see
reference-cluster-fs-watchdog) and env:
  PYTHONPATH=/tmp/kvcomp_vllm24:$KVCOMP_ROOT/src
  LD_LIBRARY_PATH=<...>/nvidia/*/lib   XDG_CACHE_HOME=/tmp/kvcomp_cache24
  KVCOMP_DATA_DIR=$KVCOMP_ROOT/data   (container_exec.sh sets this)

Usage:
  python vllm/integration/run_infinitebench_vllm.py --subset passkey \
      --method fullkv --tag fullkv --model glm-4-9b-1m \
      --hf-id THUDM/glm-4-9b-chat-1m --trust-remote-code \
      --max-model-len 131072 --limit 3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import runner_common as rc

REPO = Path(__file__).resolve().parents[2]


def _sample_sidecar(args, records) -> Path:
    """Write (or verify) the SHARED, method-independent record-id sidecar for a
    seeded sample, so any later method can assert a byte-identical subset (RULE
    #1). Path: results/<model>-vllm/_sample_ids/infinitebench/<task>_n<n>_seed<s>.json
    Independent of --tag (lives OUTSIDE the tag tree). If it already exists, the
    selected ids MUST match (fails loud on drift)."""
    ids = [r.get("id") for r in records]
    ids_sha = hashlib.sha256(
        json.dumps(ids, default=str).encode("utf-8")).hexdigest()
    d = REPO / "results" / f"{args.model}-vllm" / "_sample_ids" / "infinitebench"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{args.subset}_n{args.sample_n}_seed{args.seed}.json"
    payload = {
        "benchmark": "infinitebench", "task": args.subset,
        "sample_n": args.sample_n, "seed": args.seed,
        "selector": "kvcomp.benchmarks.base.sample_n "
                    "(numpy RandomState(seed).permutation[:n] over canonical jsonl order)",
        "dataset": f"$KVCOMP_DATA_DIR/infinitebench/{args.subset}.jsonl",
        "n_selected": len(ids), "selected_ids": ids, "ids_sha256": ids_sha,
    }
    if path.exists():
        prev = json.loads(path.read_text())
        if prev.get("selected_ids") != ids:
            raise SystemExit(
                f"[sample-id MISMATCH] {path} has a DIFFERENT subset than this "
                f"run selected (RULE #1 violation). prev_sha={prev.get('ids_sha256')} "
                f"now_sha={ids_sha}. Refusing to overwrite.")
    else:
        path.write_text(json.dumps(payload, indent=2, default=str))
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", required=True,
                    help="InfiniteBench task name (see infinitebench.ALL_TASKS)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-model-len", type=int, default=131072,
                    help="engine max_model_len ceiling for this long-context "
                         "benchmark (passed to make_llm as `cap`; the model's "
                         "native context, not the 40960 Qwen cap)")
    ap.add_argument("--trunc-mode", default="middle", choices=("middle", "head"),
                    help="context truncation when a record exceeds the fit "
                         "budget: 'middle' = official ∞Bench (keep head+tail), "
                         "'head' = keep first-N (default middle)")
    ap.add_argument("--trust-remote-code", action="store_true",
                    help="trust remote code for tokenizer + engine (GLM/ChatGLM)")
    ap.add_argument("--max-new-tokens", type=int, default=0,
                    help="override per-record max_new_tokens (0 = upstream "
                         "DATA_NAME_TO_MAX_NEW_TOKENS value). Use only to probe "
                         "output-length truncation (e.g. GLM echoes the key in "
                         "kv_retrieval, overrunning the upstream 50-token budget)")
    ap.add_argument("--sample-n", type=int, default=0,
                    help="deterministic seeded sample of EXACTLY N records "
                         "(base.sample_n); the trackable, method-independent "
                         "subset. Wins over --limit/--fraction; leaf = "
                         "n<N>seed<seed>; ids logged to a shared sidecar.")
    rc.add_common_args(ap, default_max_num_seqs=4)
    args = ap.parse_args()

    cr_dir, enforce_eager, max_num_seqs = rc.configure_env(args)

    # (The quad_rank / quad_c_bits injection was removed 2026-07-22 with the
    # quad/clse score modes: LocksConfig has no such fields and LocksConfig.load
    # REJECTS unknown keys, so this block made every infinitebench cell die at
    # config load with "unknown LocksConfig keys". The summary rank is now
    # LOCKS_R8I4_RANK, read by selection/r8i4_state.py at import.)

    # ∞Bench context truncation manner (read by prompting.truncate_ctx_ids).
    os.environ["KVCOMP_TRUNC_MODE"] = args.trunc_mode

    import yaml
    from transformers import AutoTokenizer

    from kvcomp.benchmarks import infinitebench
    from kvcomp.prompting import build_prompt_texts, truncate_ctx_ids

    cfg = yaml.safe_load((REPO / "configs" / "models" / f"{args.model}.yaml").read_text())
    thinking = bool(cfg.get("enable_thinking", False))
    cfg_ctx = int(cfg["max_context_length"]) if cfg.get("max_context_length") else args.max_model_len
    # The context (book) may be truncated to fit under the engine window; the
    # query+cue and generation budget are always reserved on top.
    max_ctx = min(cfg_ctx, args.max_model_len)
    tok = AutoTokenizer.from_pretrained(args.hf_id, trust_remote_code=args.trust_remote_code)

    records = infinitebench.load(args.subset, fraction=args.fraction,
                                 seed=args.seed, sample_n_count=args.sample_n)
    if not args.sample_n and args.limit:
        records = records[: args.limit]
    # Sidecar BEFORE --record-slice: the sidecar is keyed only by (task, n, seed),
    # so writing it from a sharded subset would stamp e.g. 13 ids under the n50
    # name and make every later method fail the equality check against a subset
    # that was never the canonical one.
    sidecar = _sample_sidecar(args, records) if args.sample_n else None
    records = rc.slice_records(records, args.record_slice)
    print(f"[runner] infinitebench/{args.subset}: {len(records)} records tag={args.tag} "
          f"method={rc.resolve_method(args)} "
          f"budget={args.budget or 'cr' + str(args.cr)} "
          f"sample_n={args.sample_n or '-'} seed={args.seed}"
          + (f" sidecar={sidecar}" if sidecar else ""), flush=True)

    prompts, params, max_len = [], [], 0
    prompt_lens = []          # actual prompt token counts (sanity: real ctx reached the model)
    from vllm.inputs import TokensPrompt
    for r in records:
        mnt = args.max_new_tokens or int(r["max_new_tokens"])
        ctx_text, q_text = build_prompt_texts(
            tok, r["context"], r["question"], r.get("answer_prefix", ""), thinking)
        q_ids = tok.encode(q_text, add_special_tokens=False)
        # Reserve room for the query, the generation budget, and a small margin;
        # truncate the (long) context to what remains, honoring KVCOMP_TRUNC_MODE.
        fit = min(max_ctx, args.max_model_len - len(q_ids) - mnt - 8)
        ctx_ids = truncate_ctx_ids(tok.encode(ctx_text, add_special_tokens=False), fit)
        ids = ctx_ids + q_ids
        prompts.append(TokensPrompt(prompt_token_ids=ids))
        params.append(rc.greedy_params(mnt))
        prompt_lens.append(len(ids))
        max_len = max(max_len, len(ids) + mnt + 8)
    prompt_tokens = {
        "mean": round(sum(prompt_lens) / len(prompt_lens), 1) if prompt_lens else 0,
        "min": min(prompt_lens) if prompt_lens else 0,
        "max": max(prompt_lens) if prompt_lens else 0,
    }
    print(f"[runner] prompt tokens: {prompt_tokens} (max_model_len={args.max_model_len}, "
          f"trunc={args.trunc_mode})", flush=True)

    # longbook_sum_eng is the one task whose scorer needs HF `evaluate` +
    # rouge_score. Load it NOW: discovering a missing/unreachable metric after
    # 50 x 1200-token generations over 130K-token prompts throws the run away.
    if args.subset == "longbook_sum_eng":
        infinitebench.rouge_scorer()
        print("[runner] rougeLsum scorer loaded (pre-generation fail-fast)", flush=True)

    # stamp_record_env is a no-op for every method except rocketkv; guard it so
    # this runner works against either runner_common revision (the helper is
    # absent in some branches). InfiniteBench never runs rocketkv here.
    if hasattr(rc, "stamp_record_env"):
        rc.stamp_record_env(args, records)
    llm, engine_kwargs = rc.make_llm(
        args, max_model_len=max_len, cap=args.max_model_len,
        enforce_eager=enforce_eager, max_num_seqs=max_num_seqs,
        trust_remote_code=args.trust_remote_code)
    t0 = time.time()
    outs = llm.generate(prompts, params)
    wall = time.time() - t0
    for r, o in zip(records, outs):
        r["predicted_answer"] = o.outputs[0].text

    metrics = infinitebench.score(records)
    if args.sample_n:
        # Deterministic-sample leaf: .../<task>/<cr>/seed<seed>/n<N>seed<seed>/
        # (clearly labeled + comparable across methods; does not collide with
        # limit/frac/full runs).
        leaf = (REPO / "results" / f"{args.model}-vllm" / args.tag
                / "infinitebench" / args.subset / cr_dir / f"seed{args.seed}"
                / f"n{args.sample_n}seed{args.seed}")
        leaf.mkdir(parents=True, exist_ok=True)
    else:
        leaf = rc.leaf_dir(args, "infinitebench", args.subset, cr_dir)
    # per-record max_new actually used (post GLM-verbosity override); flag it.
    mnt_used = sorted({args.max_new_tokens or int(r["max_new_tokens"]) for r in records})
    manifest = rc.base_manifest(
        args, benchmark="infinitebench", subset=args.subset,
        enforce_eager=enforce_eager, max_num_seqs=max_num_seqs,
        n_records=len(records), record_ids=[r.get("id", i) for i, r in enumerate(records)],
        wall_s=wall, budget=args.budget, max_model_len=args.max_model_len,
        prompt_tokens=prompt_tokens, max_new_tokens_override=args.max_new_tokens or None,
        max_new_tokens_used=mnt_used,
        # Generation-budget provenance: which table produced max_new_tokens_used.
        # The GLM-verbosity override is applied inside infinitebench.load, i.e.
        # identically for every method, but a reader of one manifest cannot tell
        # that from the effective number alone -- so stamp the source explicitly.
        max_new_tokens_upstream=infinitebench.DATA_NAME_TO_MAX_NEW_TOKENS[args.subset],
        max_new_tokens_source=(
            "cli --max-new-tokens" if args.max_new_tokens
            else "upstream DATA_NAME_TO_MAX_NEW_TOKENS"
            if os.environ.get("KVCOMP_INFINITEBENCH_NO_MAXNEW_OVERRIDE")
            else ("MAXNEW_GLM_OVERRIDE" if args.subset in infinitebench.MAXNEW_GLM_OVERRIDE
                  else "upstream DATA_NAME_TO_MAX_NEW_TOKENS")),
        locks_config=os.environ.get("LOCKS_CONFIG"),  # resolved config read-back
        sample_n=args.sample_n or None, sample_seed=args.seed,
        sample_ids_sidecar=(str(sidecar) if sidecar else None),
        trunc_mode=args.trunc_mode, trust_remote_code=args.trust_remote_code,
        template_model=os.environ.get("KVCOMP_INFINITEBENCH_TEMPLATE",
                                      infinitebench.DEFAULT_TEMPLATE_MODEL),
        engine_kwargs={k: str(v) for k, v in engine_kwargs.items()})
    preds = [{"id": r.get("id", i), "answer": r.get("answer"),
              "predicted_answer": r["predicted_answer"]}
             for i, r in enumerate(records)]
    rc.write_leaf(leaf, metrics, manifest, predictions=preds)
    print(f"DONE vllm/{args.tag}/infinitebench/{args.subset} {cr_dir} -> {metrics} | "
          f"{round(wall, 1)}s", flush=True)


if __name__ == "__main__":
    main()
