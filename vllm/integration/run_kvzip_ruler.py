"""KVzip on RULER, 2-phase (torch reconstruction score -> vLLM sparse decode).

KVzip's query-agnostic score needs attention weights vLLM's FA does not expose, so
it cannot score in the decode path (unlike snapkv/quest). Instead:

  --phase score  (transformers 4.57, OUR src/kvzip/reference.py scorer, NO kvpress):
     for each RULER record build the SAME ctx_ids the decoder will prefill, run the
     reconstruction scorer once, and save top-B per (layer,kv-head) for every budget
     to <ksdir>/<length>/<task>/rec<idx>.pt  (+ ctx_len).
  --phase decode (vLLM, src/kvzip backend): for each record load its kept-set for the
     requested budget, make it active (kept_store), generate ONE record (max_num_seqs
     =1), collect. Score with kvcomp.benchmarks.ruler.score; write the standard leaf
     results/<model>-vllm/kvzip/ruler/<length>/<task>/B<budget>/... .

Both phases build ctx_ids via kvcomp.prompting.build_prompt_texts with identical
truncation, so kept-set indices (context frame [0:L_ctx)) map 1:1 to prompt positions.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
CAP = 40960
TASKS = ["niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1",
         "niah_multikey_2", "niah_multikey_3", "niah_multivalue", "niah_multiquery",
         "vt", "cwe", "fwe", "qa_1", "qa_2"]
BUDGETS = [64, 128, 256, 512, 1024, 2048]


def build_ctx_q_ids(tok, r, thinking, max_ctx):
    """Identical in both phases -> positions align. Returns (ctx_ids, q_ids)."""
    from kvcomp.prompting import build_prompt_texts
    ctx_text, q_text = build_prompt_texts(
        tok, r["context"], r["question"], r.get("answer_prefix", ""), thinking)
    q_ids = tok.encode(q_text, add_special_tokens=False)
    fit = min(max_ctx, CAP - len(q_ids) - int(r["max_new_tokens"]) - 8)
    ctx_ids = tok.encode(ctx_text, add_special_tokens=False)[:fit]
    return ctx_ids, q_ids


def load_records(args):
    from kvcomp.benchmarks import ruler
    tasks = TASKS if args.subset == "all" else args.subset.split(",")
    out = []
    for t in tasks:
        recs = ruler.load(f"{args.length}:{t}", model=args.model,
                          fraction=args.fraction, seed=0)
        if args.limit:
            recs = recs[: args.limit]
        out.append((t, recs))
    return out


def _tok_cfg(args):
    import yaml
    from transformers import AutoTokenizer
    cfg = yaml.safe_load((REPO / "configs" / "models" / f"{args.model}.yaml").read_text())
    thinking = bool(cfg.get("enable_thinking", False))
    max_ctx = int(cfg["max_context_length"]) if cfg.get("max_context_length") else 31000
    tok = AutoTokenizer.from_pretrained(args.hf_id)
    return tok, thinking, max_ctx


# --------------------------------------------------------------------------- #
def phase_score(args):
    """transformers 4.57 + OUR scorer (NO kvpress). Save per-record kept-sets."""
    import transformers
    # The pin used to be `startswith("4.5")`, which the post-reboot node-local
    # stack (transformers 5.14.1) fails -- the score phase was UNRUNNABLE. The
    # scorer only needs: LlamaAttention called with keyword hidden_states /
    # position_embeddings / past_key_values, rotate_half importable, and a Cache
    # exposing .layers or .key_cache. All three hold on 4.5x and 5.x (checked by
    # import on the live stack), so accept both majors and fail loudly elsewhere.
    _major = int(transformers.__version__.split(".")[0])
    assert _major in (4, 5), (
        f"kvzip scorer validated on transformers 4.5x / 5.x, got "
        f"{transformers.__version__}")
    import sys
    sys.path.insert(0, str(REPO / "src"))
    from transformers import AutoModelForCausalLM
    from kvzip.config import KVzipConfig
    from kvzip.reference import KVzipScorer
    from kvzip import kept_store

    tok, thinking, max_ctx = _tok_cfg(args)
    # flash_attn is stubbed in this stack (ABI-incompatible); the scorer recomputes
    # attention manually in its hook, so the model forward's impl only affects the
    # hidden states -> sdpa is correct and the only importable option here.
    model = AutoModelForCausalLM.from_pretrained(
        args.hf_id, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa").to("cuda").eval()
    cfg = KVzipConfig(budget=max(BUDGETS), n_sink=args.n_sink)
    scorer = KVzipScorer(model, cfg)
    ksdir = Path(args.ksdir)
    t0 = time.time()
    for t, recs in load_records(args):
        for i, r in enumerate(recs):
            out = ksdir / str(args.length) / t / f"rec{i}.pt"
            if out.exists():
                continue
            ctx_ids, _ = build_ctx_q_ids(tok, r, thinking, max_ctx)
            ids = torch.tensor([ctx_ids], device="cuda")
            scorer.kept_indices(ids)                     # fills scorer.score_val
            sv = scorer.score_val[:, 0].float()          # (n_layer, nKV, L)
            nL, nKV, L = sv.shape
            flat = sv.reshape(-1)
            for B in BUDGETS:
                # GLOBAL top-k across all (layer, kv-head, position) -- faithful to
                # kvpress KVzipPress.compress_post: total kept = B * nL * nKV, giving
                # each (layer, kv-head) a VARIABLE count (retrieval heads keep more).
                # Uniform per-head top-B (the old code) crowds the needle span out of
                # the retrieval heads and destroys retrieval (ns3/mk3 -> 0).
                total = min(min(B, L) * nL * nKV, flat.numel())
                keep_idx = flat.topk(total).indices
                mask = torch.zeros(flat.numel(), dtype=torch.bool, device=flat.device)
                mask[keep_idx] = True
                mask = mask.view(nL, nKV, L)
                kept = {l: [torch.nonzero(mask[l, kv]).flatten().sort().values
                            for kv in range(nKV)] for l in range(nL)}
                kept_store.save_kept(out.with_name(f"rec{i}_B{B}.pt"), kept, L,
                                     {"task": t, "length": args.length, "B": B, "rec": i})
            out.write_bytes(b"")                         # done marker
            print(f"[score] {args.length}/{t}/rec{i} L={L} ({time.time()-t0:.0f}s)",
                  flush=True)
    print(f"[score] DONE {args.length}/{args.subset} in {time.time()-t0:.0f}s", flush=True)


# --------------------------------------------------------------------------- #
def phase_decode(args):
    """vLLM. Per record: load kept-set for --budget, activate, generate one record."""
    import runner_common as rc
    cr_dir, enforce_eager, max_num_seqs = rc.configure_env(args)   # sets plugin + budget
    import sys
    sys.path.insert(0, str(REPO / "src"))
    from kvzip import kept_store
    from vllm.inputs import TokensPrompt
    from kvcomp.benchmarks import ruler

    tok, thinking, max_ctx = _tok_cfg(args)
    by_task = load_records(args)
    records = [(t, i, r) for t, recs in by_task for i, r in enumerate(recs)]

    max_len = 0
    built = []
    for t, i, r in records:
        ctx_ids, q_ids = build_ctx_q_ids(tok, r, thinking, max_ctx)
        ids = ctx_ids + q_ids
        built.append((t, i, r, ids, len(ctx_ids)))
        max_len = max(max_len, len(ids) + int(r["max_new_tokens"]) + 8)

    llm, engine_kwargs = rc.make_llm(args, max_model_len=max_len,
                                     enforce_eager=enforce_eager, max_num_seqs=1)
    ksdir = Path(args.ksdir)
    budgets = [int(b) for b in str(args.budgets).split(",")] if args.budgets else [args.budget]

    for B in budgets:                                     # reuse the loaded model
        t0 = time.time()
        # ONE engine serves every budget in --budgets, so the process-global
        # activation / workload counters must be zeroed per budget pass or the
        # B{n} manifests would each carry all earlier passes' rows too. Reset is
        # per PASS, not per task: every task leaf written by this pass therefore
        # reports the same pass-wide counters, which is a superset of its own
        # rows and can only make the gate stricter, never looser.
        from kvzip.backend.attn import reset_activation as _kz_reset_act
        from kvzip.decode import reset_workload as _kz_reset_wl
        _kz_reset_act(); _kz_reset_wl()
        # NO existence-based skip here. Resumability belongs to benchmarks/
        # sweep.py::cell_ok, which is GATE-AWARE: an existence check protects a
        # CONTAMINATED cell from being re-run, and worse, it would deadlock the
        # retry path -- a cell that exists but fails the gate gets re-dispatched,
        # this skip fires, no fresh manifest is written, and run.py's gate reports
        # "the cell produced NO RESULT" forever.
        for t, i, r, ids, L_ctx in built:
            kpath = ksdir / str(args.length) / t / f"rec{i}_B{B}.pt"
            kept, ctx_len, _ = kept_store.load_kept(kpath)
            kept = {l: [t.cuda() for t in kept[l]] for l in kept}   # ragged per kv-head
            kept_store.set_active(kept, ctx_len)
            o = llm.generate([TokensPrompt(prompt_token_ids=ids)],
                             rc.greedy_params(int(r["max_new_tokens"])), use_tqdm=False)
            r[f"pred_B{B}"] = o[0].outputs[0].text
            kept_store.clear_active()
        wall = time.time() - t0
        for t, recs in by_task:
            if not recs:
                continue
            for r in recs:
                r["predicted_answer"] = r.get(f"pred_B{B}", "")
            metrics = ruler.score(recs)
            leaf = rc.leaf_dir(args, f"ruler/{args.length}", t, f"B{B}")
            manifest = rc.base_manifest(
                args, benchmark="ruler", subset=f"{args.length}/{t}",
                enforce_eager=enforce_eager, max_num_seqs=1, n_records=len(recs),
                record_ids=[j for j in range(len(recs))], wall_s=wall,
                length=args.length, budget=B)
            preds = [{"id": j, "answer": r.get("answer"),
                      "predicted_answer": r.get(f"pred_B{B}", "")}
                     for j, r in enumerate(recs)]
            rc.write_leaf(leaf, metrics, manifest, predictions=preds)
            print(f"DONE vllm/kvzip/ruler/{args.length}/{t} B{B} "
                  f"-> {metrics} | {round(wall,1)}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["score", "decode"])
    ap.add_argument("--length", type=int, required=True, choices=[4096, 8192, 16384, 32768])
    ap.add_argument("--subset", default="all")
    ap.add_argument("--model", default="llama3.1-8B")
    ap.add_argument("--hf-id", required=True)
    ap.add_argument("--budget", type=int, default=0)         # decode: single budget
    ap.add_argument("--budgets", default="",                  # decode: loop these (reuse model)
                    help="comma list e.g. 64,128,256,512,1024,2048")
    ap.add_argument("--n-sink", type=int, default=4)
    ap.add_argument("--fraction", type=float, default=0.1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ksdir", required=True, help="kept-set dir (shared by phases)")
    ap.add_argument("--cr", type=float, default=0.9)         # unused; rc compat
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--record-slice", default="")
    # --- the standard runner interface, so `--phase decode` is dispatchable
    # through benchmarks/run.py exactly like every other arm and gets its
    # post-run correctness gate. Only `--phase score` stays outside run.py:
    # it is a torch reconstruction pass, not a vLLM run, so there is no
    # activation to gate and no engine for run.py to configure. ---
    ap.add_argument("--method", default="kvzip")
    ap.add_argument("--tag", default="kvzip")
    ap.add_argument("--backend", default="v1")
    ap.add_argument("--max-num-seqs", type=int, default=1)
    args = ap.parse_args()
    if args.method != "kvzip":
        raise SystemExit(f"this runner serves method 'kvzip', got {args.method!r}")
    if int(args.max_num_seqs) != 1:
        # NOT silently ignored: kvzip binds ONE kept-set at a time (see
        # src/kvzip/kept_store.py), so decode.py asserts R == 1. Say so loudly
        # and record 1 in the manifest, which is what actually ran.
        print(f"[kvzip] max_num_seqs={args.max_num_seqs} requested, FORCED to 1 "
              f"(one global kept-set; mns>1 is a hard assert, not a fallback)",
              flush=True)
        args.max_num_seqs = 1
    # fields runner_common.{configure_env,base_manifest,make_llm,leaf_dir} expect
    args.backend = "v1"
    args.latency_sidecar = False
    args.tag = "kvzip"
    args.method = "kvzip"
    args.quest_page = 16
    args.score = ""
    args.table = ""
    args.topp = 0.0
    if args.phase == "score":
        phase_score(args)
    else:
        phase_decode(args)


if __name__ == "__main__":
    main()
