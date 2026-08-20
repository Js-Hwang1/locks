"""Standalone in-vLLM token-dump driver for the LOCKS-fast serving tests.

Run as a SUBPROCESS (one engine per config) by ``tests/_serving.py`` so each run
gets an isolated ``LOCKS_CONFIG`` / ``LOCKS_DISABLE`` / ``use_cuda`` (the LOCKS
config + the CUDA-vs-Triton latch are process singletons -> a fresh process is
the only clean way to switch them).  Greedy + ignore_eos + fixed RULER-16K
prompts => deterministic; the dumped ``token_ids`` are what the tests diff.

Adapted from ``scratch_r8g/run_r8.py`` (same engine caps for the r8-mirror OOM):
adds ``--use-cuda {0,1}`` (the hand-CUDA Hopper kernels vs the Triton reference)
so a matched-mns CUDA-vs-Triton run pair is a bitwise regression net.

  --mode fullkv : LOCKS_DISABLE=1 -> stock FlashAttention (reference line).
  --mode dense  : LOCKS-fast, budget=1.0 -> selects ALL pages (dense gate).
  --mode sparse : LOCKS-fast, budget=<--budget> -> real static top-b.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "vllm" / "integration"))


def install_locks_plugin() -> None:
    """Materialise an ``locks`` vLLM general-plugin entry point in the node-local
    site so it loads in the spawned EngineCore process (from run_r8.py)."""
    site = Path(os.environ.get("KVCOMP_VLLM_SITE", "/tmp/kvcomp_vllm24"))
    shutil.rmtree(site / "dynkv_plugin-0.1.dist-info", ignore_errors=True)
    di = site / "locks-0.1.dist-info"
    di.mkdir(parents=True, exist_ok=True)
    (di / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: locks\nVersion: 0.1\n")
    (di / "entry_points.txt").write_text(
        "[vllm.general_plugins]\nlocks = locks.backend.register:register\n")
    (di / "RECORD").write_text("")
    stub = site / "flash_attn"
    stub.mkdir(exist_ok=True)
    (stub / "__init__.py").write_text(
        'raise ModuleNotFoundError("flash_attn stubbed out (locks)")\n')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True,
                    choices=("fullkv", "dense", "sparse"))
    ap.add_argument("--budget", type=float, default=0.10)
    ap.add_argument("--use-cuda", type=int, default=1, choices=(0, 1))
    ap.add_argument("--mns", type=int, default=1)
    ap.add_argument("--length", type=int, default=16384)
    ap.add_argument("--nreq", type=int, default=6)
    ap.add_argument("--gen", type=int, default=24)
    ap.add_argument("--sink", type=int, default=1)
    ap.add_argument("--window", type=int, default=1)
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--score", default="r8", choices=("r8", "quad", "clse"),
                    help="selection score mode (r8 default | quad | clse)")
    ap.add_argument("--quad-rank", type=int, default=2)
    ap.add_argument("--gpu-blocks", type=int, default=12000)
    ap.add_argument("--gpu-util", type=float, default=0.55)
    ap.add_argument("--model", default="llama3.1-8B")
    ap.add_argument("--hf-id", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--subsets",
                    default="niah_multikey_2,niah_multikey_3,vt,qa_1")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    install_locks_plugin()
    if args.mode == "fullkv":
        os.environ["LOCKS_DISABLE"] = "1"
        os.environ.pop("LOCKS_CONFIG", None)
    else:
        os.environ.pop("LOCKS_DISABLE", None)
        budget = 1.0 if args.mode == "dense" else round(args.budget, 4)
        locks_cfg = {
            "variant": "fast", "budget": budget,
            "sink_pages": args.sink, "window_pages": args.window,
            "use_cuda": bool(args.use_cuda)}
        # (score / quad_rank were dropped 2026-07-22 with the quad/clse/r8
        # variants; rki4 is the only score and LocksConfig.load REJECTS unknown
        # keys, so injecting them killed the cell before the engine started.)
        os.environ["LOCKS_CONFIG"] = json.dumps(locks_cfg)

    import yaml
    from transformers import AutoTokenizer

    from kvcomp.benchmarks import ruler
    from kvcomp.prompting import build_prompt_texts
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    cfg = yaml.safe_load(
        (REPO / "configs" / "models" / f"{args.model}.yaml").read_text())
    thinking = bool(cfg.get("enable_thinking", False))
    tok = AutoTokenizer.from_pretrained(args.hf_id)

    subsets = [s for s in args.subsets.split(",") if s]
    per = (args.nreq + len(subsets) - 1) // len(subsets)
    records = []
    for t in subsets:
        recs = ruler.load(f"{args.length}:{t}", model=args.model,
                          fraction=1.0, seed=0)
        records.extend(recs[:per])
    records = records[: args.nreq]

    prompts, max_len = [], 0
    for r in records:
        ctx_text, q_text = build_prompt_texts(
            tok, r["context"], r["question"], r.get("answer_prefix", ""),
            thinking)
        q_ids = tok.encode(q_text, add_special_tokens=False)
        ctx_ids = tok.encode(ctx_text, add_special_tokens=False)
        ids = (ctx_ids + q_ids)[: args.length - args.gen - 8]
        prompts.append(TokensPrompt(prompt_token_ids=ids))
        max_len = max(max_len, len(ids) + args.gen + 8)

    sp = SamplingParams(temperature=0, max_tokens=args.gen, ignore_eos=True)
    llm = LLM(model=args.hf_id, gpu_memory_utilization=args.gpu_util,
              max_model_len=min(max_len, 32768), enforce_eager=args.eager,
              max_num_seqs=args.mns,
              num_gpu_blocks_override=(args.gpu_blocks
                                       if args.mode != "fullkv" else None))
    t0 = time.time()
    outs = llm.generate(prompts, [sp] * len(prompts))
    wall = round(time.time() - t0, 1)

    dump = {"meta": {"mode": args.mode, "budget": args.budget, "mns": args.mns,
                     "use_cuda": bool(args.use_cuda), "length": args.length,
                     "gen": args.gen, "nreq": len(prompts), "wall_s": wall,
                     "eager": args.eager, "gpu_blocks": args.gpu_blocks,
                     "prompt_lens": [len(p["prompt_token_ids"])
                                     for p in prompts]},
            "tokens": {i: list(o.outputs[0].token_ids)
                       for i, o in enumerate(outs)}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(dump))
    print(f"[serving-driver] mode={args.mode} budget={args.budget} "
          f"use_cuda={bool(args.use_cuda)} mns={args.mns} "
          f"nreq={len(prompts)} gen={args.gen} eager={args.eager} "
          f"wall={wall}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
