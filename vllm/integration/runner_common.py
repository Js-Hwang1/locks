"""Shared scaffolding for the NEW vLLM benchmark runners (reasoning / scbench /
swebench) and the bench_matrix orchestrator.

Existing runners (run_longbench_vllm.py / run_ruler_vllm.py / run_lbv2_vllm.py)
are deliberately untouched — this module only IMPORTS ensure_plugin from
run_longbench_vllm (the single source of truth for plugin materialization) and
replicates their env/tag/results conventions so all runners behave identically:

  * --tag fullkv  => KVCOMP_DYN_DISABLE=1, results under .../cr0/...
  * dyn tags      => KVCOMP_DYN_BUDGET=1-cr (+ optional TABLE/TOPP), .../cr<cr>/
  * --limit N     => results under limitN/ ; --fraction f (<1) => fracf/ ;
    else full/ — limited runs NEVER clobber full-data artifacts.
  * --record-slice i/n => shard i of n (records[i::n] AFTER fraction/limit, so
    the union over slices is exactly the unsharded record set); results land in
    an extra sliceIofN/ leaf that scripts/bench_matrix.py merges + re-scores.

New-runner extras (not in the old runners):
  * manifests record git rev, dataset pins, record ids, sampling params and
    records/min so identical-subset comparisons are auditable;
  * --latency-sidecar writes latency.json (aggregate wall/token throughput
    always; per-request TTFT/decode-tok/s when the engine exposes
    RequestOutput.metrics — offline LLM.generate() timing, i.e. TTFT includes
    in-engine queueing of the batched wave, NOT a serving-latency claim; use
    bench_serve.py for paper serving numbers).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[2]

# Single source of truth for v0/v1 plugin materialization + flash-attn stub.
from run_longbench_vllm import ensure_plugin  # noqa: E402

# Model-native context cap (Qwen3-4B: 40960, no YaRN) — same as run_ruler/lbv2.
CAP = 40960


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #
def add_common_args(ap: argparse.ArgumentParser, *, default_max_num_seqs: int = 0,
                    default_backend: str = "v1") -> None:
    ap.add_argument("--tag", default="dyn",
                    help="dyn | fullkv | quest | free-form variant tag "
                         "(e.g. dyn-topp95); also names the results dir")
    ap.add_argument("--method", default="",
                    help="fullkv | locks | quest (empty = infer from --tag: "
                         "fullkv*->fullkv, quest*->quest, else locks)")
    ap.add_argument("--budget", type=int, default=0,
                    help="fixed per-(kv-head,query-head) TOKEN budget B for the "
                         "matched-B baseline axis (0 = use --cr). quest: "
                         "KVCOMP_QUEST_BUDGET; locks: BUDGET_ABS/FIXB = B//page. "
                         "Results land under a B<budget>/ leaf.")
    ap.add_argument("--quest-page", type=int, default=16,
                    help="Quest / LOCKS selection page size (default 16)")
    ap.add_argument("--magicpig-k", type=int, default=10,
                    help="MagicPIG SimHash bits/table K (headline K10)")
    ap.add_argument("--magicpig-l", type=int, default=150,
                    help="MagicPIG number of SimHash tables L (headline L150)")
    ap.add_argument("--rkv-buffer", type=int, default=128,
                    help="R-KV buffer: extra slots before a compaction fires. "
                         "PUBLISHED reasoning setting 128 (README B_buffer=128); "
                         "64 was the throughput vLLM-fork default (NOT reported).")
    ap.add_argument("--model", default="qwen3-4B")
    ap.add_argument("--hf-id", default="Qwen/Qwen3-4B")
    ap.add_argument("--cr", type=float, default=0.9)
    ap.add_argument("--table", default="",
                    help="sets KVCOMP_DYN_TABLE (empty = leave env as-is)")
    ap.add_argument("--score", default="",
                    help="locks page score: quad|lse (empty = quad flagship)")
    ap.add_argument("--topp", type=float, default=0.0,
                    help="sets KVCOMP_DYN_TOPP (0 = leave env as-is)")
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--backend", choices=("v0", "v1"), default=default_backend,
                    help="v0 = monkeypatch plugin (enforce_eager, seqs=1); "
                         "v1 = real DynKVAttentionBackend (default here)")
    ap.add_argument("--max-num-seqs", type=int, default=default_max_num_seqs,
                    help="0 = backend default (v0: 1, v1: 4)")
    ap.add_argument("--block-size", type=int, default=0,
                    help="engine KV block size (0 = engine default, 16; all "
                         "collected results + oracle evidence are page 16; "
                         "pass 32 explicitly for the page-32 ablation)")
    # Sampling knobs (added for the DeepSeek-V3.2 SWE-bench runs). Some
    # runners (run_reasoning_vllm.py) define their own protocol-specific
    # --temperature/--top-p BEFORE calling add_common_args -- skip ours then
    # (theirs wins; adding twice is an argparse hard error).
    existing = {o for a in ap._actions for o in a.option_strings}
    if "--temperature" not in existing:
        ap.add_argument("--temperature", type=float, default=0.0,
                        help="sampling temperature (0 = greedy; DeepSeek-V3.2 "
                             "official = 1.0)")
    if "--top-p" not in existing:
        ap.add_argument("--top-p", type=float, default=1.0,
                        help="nucleus top_p (DeepSeek-V3.2 official = 0.95)")
    ap.add_argument("--cap", type=int, default=CAP,
                    help="max_model_len upper bound (default CAP=40960; raise "
                         "for reasoning models that need prompt+CoT+answer, "
                         "e.g. 98304 for DeepSeek-V3.2)")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--tensor-parallel-size", type=int, default=1,
                    help="tensor-parallel degree (default 1; DeepSeek V3/V3.2 "
                         "fp8 need 8 for one 8xH200 node)")
    ap.add_argument("--trust-remote-code", action="store_true",
                    help="pass trust_remote_code=True to the engine (DeepSeek)")
    ap.add_argument("--enforce-eager", action="store_true",
                    help="force enforce_eager even with --backend v1")
    ap.add_argument("--record-slice", default="",
                    help="'i/n': run shard i of n (0-based; records[i::n]); "
                         "results land under sliceIofN/ for bench_matrix merge")
    ap.add_argument("--latency-sidecar", action="store_true",
                    help="write latency.json (aggregate + best-effort "
                         "per-request TTFT/decode tok/s) next to metrics.json")


def resolve_method(args: argparse.Namespace) -> str:
    """fullkv | locks | quest | magicpig, explicit --method winning over --tag."""
    if args.method:
        assert args.method in ("fullkv", "locks", "quest",
                               "magicpig", "rkv", "snapkv", "lse", "kvzip",
                               "shadowkv", "pariskv", "rocketkv",
                               "triattention", "tova",
                               "lazyeviction"), args.method
        return args.method
    if args.tag.startswith("locks"):
        return "locks"
    if args.tag.startswith("fullkv"):
        return "fullkv"
    if args.tag.startswith("quest"):
        return "quest"
    if args.tag.startswith("magicpig"):
        return "magicpig"
    if args.tag.startswith("rkv"):
        return "rkv"
    if args.tag.startswith("triattention"):
        return "triattention"
    if args.tag.startswith("tova"):
        return "tova"
    if args.tag.startswith("lazyeviction"):
        return "lazyeviction"
    if args.tag.startswith("snapkv"):
        return "snapkv"
    if args.tag.startswith("kvzip"):
        return "kvzip"
    if args.tag.startswith("pariskv"):
        return "pariskv"
    if args.tag.startswith("rocketkv"):
        return "rocketkv"
    if args.tag.startswith("lse"):
        return "lse"
    return "locks"


def _clear_selection_env() -> None:
    for k in ("KVCOMP_DYN_DISABLE", "KVCOMP_QUEST_DISABLE", "KVCOMP_DYN_BUDGET",
              "KVCOMP_DYN_BUDGET_ABS", "KVCOMP_DYN_FIXB", "KVCOMP_QUEST_BUDGET",
              "KVCOMP_QUEST_BUDGET_PAGES", "KVCOMP_DYN_TABLE", "KVCOMP_DYN_TOPP",
              "KVCOMP_DYN_SCORE", "LOCKS_DISABLE", "VLLM_PLUGINS",
              "KVCOMP_MAGICPIG_DISABLE", "KVCOMP_MAGICPIG_K", "KVCOMP_MAGICPIG_L",
              "KVCOMP_RKV_DISABLE", "KVCOMP_RKV_BUDGET", "KVCOMP_RKV_BUFFER",
              "KVCOMP_SNAPKV_DISABLE", "KVCOMP_SNAPKV_BUDGET", "KVCOMP_SNAPKV_WINDOW",
              "KVCOMP_KVZIP_DISABLE", "KVCOMP_KVZIP_BUDGET",
              "KVCOMP_PARISKV_DISABLE", "KVCOMP_PARISKV_BUDGET",
              "KVCOMP_PARISKV_TOPK", "KVCOMP_PARISKV_SINK", "KVCOMP_PARISKV_LOCAL",
              "KVCOMP_PARISKV_UPDATE_INTERVAL", "KVCOMP_PARISKV_FULL_ATTN",
              "KVCOMP_LSE_DISABLE", "KVCOMP_LSE_BUDGET",
              # NOTE: only the knobs configure_env itself owns. The paper
              # hyperparameters (KVCOMP_ROCKETKV_WINDOW/KERNEL/R) are sweep-script
              # overrides and must survive, exactly like LOCKS_R8_RANK.
              "KVCOMP_ROCKETKV_DISABLE", "KVCOMP_ROCKETKV_BUDGET",
              "KVCOMP_ROCKETKV_MAXNEW",
              "VLLM_ENABLE_V1_MULTIPROCESSING"):
        os.environ.pop(k, None)


# --------------------------------------------------------------------------- #
# THE DEPLOYED KERNEL SET -- the PRODUCTION DEFAULT of every locks cell.
#
# The set itself, the arch/config resolver and the announcement live in
# benchmarks/registry.py so the HOST (run.py, hence --dry-run) and the ENGINE
# (here, hence the manifest) cannot drift apart -- one function, two callers.
# The whole failure this prevents is written up there and in
# ours_doc/PRODUCTION_DEFAULT_2026-07-22.md.
#
# Loaded BY PATH: benchmarks/ is not on the container PYTHONPATH (which is the
# vLLM stack + <ROOT>/src), and registry.py is stdlib-only, so a file-location
# import is both sufficient and side-effect free.
# --------------------------------------------------------------------------- #
def _registry():
    import importlib.util
    import sys
    name = "kvcomp_bench_registry"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, REPO / "benchmarks" / "registry.py")
    mod = importlib.util.module_from_spec(spec)
    # MUST be in sys.modules BEFORE exec: @dataclass resolves annotations via
    # sys.modules[cls.__module__].__dict__, which is None for an unregistered
    # module (AttributeError deep inside dataclasses, not an obvious import bug).
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        del sys.modules[name]
        raise
    return mod


# the resolution this process applied, handed to base_manifest() so the cell's
# own artifact records the lane set that produced its score.
_LANE_RESOLUTION: Dict[str, Any] = {}


def _ctx_ceiling(args: argparse.Namespace) -> int:
    """Upper bound on the decoded context, from whatever the runner exposes
    (0 = unbounded/unknown, which never triggers a reduction)."""
    for a in ("max_model_len", "length"):
        v = int(getattr(args, a, 0) or 0)
        if v:
            return v
    return 0


def _apply_deployed_kernel_env(args: argparse.Namespace,
                               max_num_seqs: int) -> None:
    """Resolve + APPLY the deployed kernel set for this cell.

    Env values already present WIN (an explicit --env override always beats the
    bundle, and run.py's own resolution is already in the env). Whatever wins is
    read back so the banner and the manifest report the EFFECTIVE configuration
    rather than the intended one."""
    R = _registry()
    # LOCKS_DEPLOYED is the HUMAN knob and wins; LOCKS_LANES is run.py's own
    # resolution, which the engine may only reduce further (both call the same
    # resolver, and reductions are monotone deployed -> noco -> off, so the
    # engine can never silently re-expand what the host dropped).
    requested = os.environ.get("LOCKS_DEPLOYED") or ""
    source = "LOCKS_DEPLOYED" if requested else ""
    if not requested:
        requested = os.environ.get("LOCKS_LANES") or ""
        source = "LOCKS_LANES (run.py)" if requested else ""
    try:
        upstream = json.loads(os.environ.get("LOCKS_LANES_WHY") or "[]")
    except ValueError:
        upstream = []
    lane = R.resolve_lane_set(
        requested=requested,
        model_key=getattr(args, "model", "") or "",
        hf_id=getattr(args, "hf_id", "") or "",
        max_num_seqs=max_num_seqs,
        ctx_ceiling=_ctx_ceiling(args),
        root=str(REPO))
    for k, v in lane["env"].items():
        os.environ.setdefault(k, v)
    effective = {k: os.environ.get(k) for k in R.DEPLOYED_KEYS}
    overrides = {k: effective[k] for k in R.DEPLOYED_KEYS
                 if effective[k] != lane["env"].get(k)}
    for line in R.lane_banner(lane, "engine", source, upstream):
        print(line, flush=True)
    if overrides:
        # not a failure: an explicit override is a legitimate ablation. It is
        # printed and stamped so the cell can never claim the resolved set.
        print("[locks] LANE OVERRIDDEN in env: "
              + " ".join(f"{k}={v}" for k, v in sorted(overrides.items())),
              flush=True)
    here = [dict(r) for r in lane["reductions"]]
    _LANE_RESOLUTION.clear()
    _LANE_RESOLUTION.update({
        "requested": lane["requested"],
        "requested_from": source or "default",
        "resolved": lane["resolved"],
        "resolved_env": lane["env"],
        "effective_env": effective,
        "overridden": bool(overrides),
        # run.py's reductions first, then anything the engine added on top
        "reductions": upstream + [r for r in here if r not in upstream],
        "facts": lane["facts"],
    })


def configure_env(args: argparse.Namespace) -> Tuple[str, bool, int]:
    """Materialize the right plugin + set its env for the resolved method.

    method=fullkv : plugin disabled (same-engine FullKV reference line).
    method=locks  : dynkv plugin/backend (v1 default). Budget: --budget>0 =>
                    BUDGET_ABS (v1) / FIXB (v0) = B//page; else fractional --cr.
    method=quest  : standalone src/quest backend (genuinely sparse, no dense
                    pass). Budget: --budget => KVCOMP_QUEST_BUDGET (token budget).

    A --budget>0 run lands under a B<budget>/ leaf; else cr<cr>/ (fullkv: cr0/).
    Returns (cr_dir, enforce_eager, max_num_seqs).
    """
    method = resolve_method(args)
    page = args.quest_page
    _clear_selection_env()

    if method == "fullkv":
        # Truly dense: exclude the auto-loading locks backend plugin entirely
        # (VLLM_PLUGINS="" = load none) so the engine uses stock FlashAttention
        # over the full KV cache. LOCKS_DISABLE + DYN/QUEST_DISABLE are belt-and-
        # suspenders in case a plugin does load.
        ensure_plugin(backend="v1")
        os.environ["VLLM_PLUGINS"] = ""
        os.environ["LOCKS_DISABLE"] = "1"
        os.environ["KVCOMP_DYN_DISABLE"] = "1"
        os.environ["KVCOMP_QUEST_DISABLE"] = "1"
        # locks plugin (excluded here) normally sets the in-process EngineCore;
        # without it vLLM forks EngineCore and dies re-initializing CUDA.
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        enforce_eager = args.enforce_eager
        max_num_seqs = args.max_num_seqs or 4
        return "cr0", enforce_eager, max_num_seqs

    if method == "shadowkv":
        # Standalone ShadowKV backend (src/shadowkv): pre-RoPE SVD of K
        # concatenated across KV heads + mean landmarks + min-cosine OUTLIER
        # chunks + exact V. Selects PER KV HEAD via the GQA group max, so there
        # is no union tax and achieved == nominal b exactly.
        # outlier_chunk defaults to the paper's ACCURACY-class 48 (paper 5.1);
        # with 32 local that is a FIXED 416 tok/(layer,kv-head) floor, so
        # b <= 256 cannot fit and falls through to dense (excluded from the grid).
        ensure_plugin(backend="shadowkv")
        os.environ["VLLM_PLUGINS"] = "shadowkv"
        os.environ["LOCKS_DISABLE"] = "1"
        os.environ["KVCOMP_DYN_DISABLE"] = "1"
        os.environ["KVCOMP_QUEST_DISABLE"] = "1"
        os.environ["KVCOMP_LSE_DISABLE"] = "1"
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        if args.budget > 0:
            os.environ["KVCOMP_SHADOWKV_BUDGET"] = str(args.budget)
        os.environ["KVCOMP_SHADOWKV_PAGE"] = str(page)
        # HF id MUST be the model actually being served: ShadowKV reads its
        # config for the model-native RoPE (rope.rope_spec_for_model) and un-RoPEs
        # the paged keys with it. A stale Llama path here would un-RoPE GLM keys
        # with Llama's full-Neox rotary -- silently wrong selection, no crash,
        # gate still green. Derive it from --hf-id, overriding registry.env.
        if getattr(args, "hf_id", ""):
            os.environ["KVCOMP_SHADOWKV_HF_ID"] = args.hf_id
        cr_dir = f"B{args.budget}" if args.budget > 0 else f"cr{args.cr:g}"
        enforce_eager = True
        max_num_seqs = args.max_num_seqs or 4
        return cr_dir, enforce_eager, max_num_seqs

    if method == "quest":
        # Standalone genuinely-sparse Quest backend (src/quest). VLLM_PLUGINS=
        # "quest" loads ONLY its entry point (name "quest"); it excludes the
        # auto-loading locks plugin (name "locks"), and LOCKS_DISABLE=1 makes the
        # locks register inert if it loads anyway. Quest keeps K AND V resident,
        # so no K-only spec patch is involved.
        ensure_plugin(backend="quest")
        os.environ["VLLM_PLUGINS"] = "quest"
        os.environ["LOCKS_DISABLE"] = "1"
        os.environ["KVCOMP_DYN_DISABLE"] = "1"
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        if args.budget > 0:
            os.environ["KVCOMP_QUEST_BUDGET"] = str(args.budget)
        os.environ["KVCOMP_QUEST_PAGE"] = str(page)
        cr_dir = f"B{args.budget}" if args.budget > 0 else f"cr{args.cr:g}"
        # eager: data-dependent top-K / gather is not cudagraph-capturable.
        enforce_eager = True
        max_num_seqs = args.max_num_seqs or 4
        return cr_dir, enforce_eager, max_num_seqs

    if method == "magicpig":
        # Standalone genuinely-sparse MagicPIG backend (src/magicpig). Same
        # isolation contract as quest: VLLM_PLUGINS="magicpig" loads ONLY its
        # entry point (excludes the auto-loading locks plugin), LOCKS_DISABLE=1.
        # MagicPIG's knob is (K,L) SimHash, NOT a token budget; the leaf encodes
        # the config (K{k}L{l}) and the achieved sampled fraction is measured at
        # run time and reported on the same achieved-tokens/KV-head axis.
        ensure_plugin(backend="magicpig")
        os.environ["VLLM_PLUGINS"] = "magicpig"
        os.environ["LOCKS_DISABLE"] = "1"
        os.environ["KVCOMP_DYN_DISABLE"] = "1"
        os.environ["KVCOMP_QUEST_DISABLE"] = "1"
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        os.environ["KVCOMP_MAGICPIG_K"] = str(args.magicpig_k)
        os.environ["KVCOMP_MAGICPIG_L"] = str(args.magicpig_l)
        cr_dir = f"K{args.magicpig_k}L{args.magicpig_l}"
        # eager: data-dependent LSH sampling / gather is not cudagraph-capturable.
        enforce_eager = True
        max_num_seqs = args.max_num_seqs or 4
        return cr_dir, enforce_eager, max_num_seqs

    if method == "lse":
        # Standalone exact log-sum-exp page selection (src/lse): the LOCKS
        # objective with NO summary. --budget B is a token budget (B{budget} leaf,
        # same axis as Quest/LOCKS); sink+recent pages are counted inside B.
        ensure_plugin(backend="lse")
        os.environ["VLLM_PLUGINS"] = "lse"
        os.environ["LOCKS_DISABLE"] = "1"
        os.environ["KVCOMP_DYN_DISABLE"] = "1"
        os.environ["KVCOMP_QUEST_DISABLE"] = "1"
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        if args.budget > 0:
            os.environ["KVCOMP_LSE_BUDGET"] = str(args.budget)
        os.environ["KVCOMP_LSE_PAGE"] = str(page)
        cr_dir = f"B{args.budget}" if args.budget > 0 else f"cr{args.cr:g}"
        enforce_eager = True
        max_num_seqs = args.max_num_seqs or 4
        return cr_dir, enforce_eager, max_num_seqs

    if method in ("rkv", "snapkv"):
        # Standalone genuinely-sparse eviction backends (src/rkv, src/snapkv).
        # Both are FIXED-budget: --budget B is a real token budget (same B{budget}
        # leaf / achieved axis as Quest). Same isolation contract as quest.
        ensure_plugin(backend=method)
        os.environ["VLLM_PLUGINS"] = method
        os.environ["LOCKS_DISABLE"] = "1"
        os.environ["KVCOMP_DYN_DISABLE"] = "1"
        os.environ["KVCOMP_QUEST_DISABLE"] = "1"
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        if method == "rkv":
            if args.budget > 0:
                os.environ["KVCOMP_RKV_BUDGET"] = str(args.budget)
            os.environ["KVCOMP_RKV_BUFFER"] = str(args.rkv_buffer)
            # PUBLISHED reasoning hyperparameters (HF run_math.py): mix_lambda 0.1
            # (NOT the 0.07 R1KV class default), retain_ratio 0.2. Forced here so
            # the runtime + manifest are the reported config regardless of defaults.
            os.environ.setdefault("KVCOMP_RKV_LAMBDA", "0.1")
            os.environ.setdefault("KVCOMP_RKV_RETAIN_RATIO", "0.2")
        else:
            if args.budget > 0:
                os.environ["KVCOMP_SNAPKV_BUDGET"] = str(args.budget)
        cr_dir = f"B{args.budget}" if args.budget > 0 else f"cr{args.cr:g}"
        # eager: data-dependent top-k / gather is not cudagraph-capturable.
        enforce_eager = True
        max_num_seqs = args.max_num_seqs or 4
        return cr_dir, enforce_eager, max_num_seqs

    if method == "lazyeviction":
        # Standalone src/lazyeviction backend: decode-time lagged eviction.
        # --budget B => KVCOMP_LAZYEVICT_BUDGET = max_kv_capacity (per query-head).
        # W (obs_size) is derived from the published AIME ratio 363/1492*B unless
        # KVCOMP_LAZYEVICT_WINDOW is set; alpha defaults to published Qwen 1e-4.
        ensure_plugin(backend="lazyeviction")
        os.environ["VLLM_PLUGINS"] = "lazyeviction"
        os.environ["LOCKS_DISABLE"] = "1"
        os.environ["KVCOMP_DYN_DISABLE"] = "1"
        os.environ["KVCOMP_QUEST_DISABLE"] = "1"
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        if args.budget > 0:
            os.environ["KVCOMP_LAZYEVICT_BUDGET"] = str(args.budget)
        os.environ.setdefault("KVCOMP_LAZYEVICT_ALPHA", "1e-4")   # published Qwen
        cr_dir = f"B{args.budget}" if args.budget > 0 else f"cr{args.cr:g}"
        enforce_eager = True
        max_num_seqs = args.max_num_seqs or 4
        return cr_dir, enforce_eager, max_num_seqs

    if method == "tova":
        # Standalone src/tova backend: TOVA attention-based decode-time eviction.
        # --budget B => KVCOMP_TOVA_BUDGET = cache_size (total resident tokens per
        # layer, SHARED across KV heads). No sink / local / buffer / lambda knobs.
        ensure_plugin(backend="tova")
        os.environ["VLLM_PLUGINS"] = "tova"
        os.environ["LOCKS_DISABLE"] = "1"
        os.environ["KVCOMP_DYN_DISABLE"] = "1"
        os.environ["KVCOMP_QUEST_DISABLE"] = "1"
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        if args.budget > 0:
            os.environ["KVCOMP_TOVA_BUDGET"] = str(args.budget)
        cr_dir = f"B{args.budget}" if args.budget > 0 else f"cr{args.cr:g}"
        enforce_eager = True
        max_num_seqs = args.max_num_seqs or 4
        return cr_dir, enforce_eager, max_num_seqs

    if method == "triattention":
        # Standalone src/triattention backend: decode-time trigonometric selection.
        # --budget B => KVCOMP_TRIATT_BUDGET; the config DERIVES final_topk =
        # max(1, B - sink - local) (sink=0, local=64), so achieved ~= B (same
        # B{budget} leaf / achieved axis as Quest). Calibrated per-model stats +
        # hf_id (RoPE basis) are REQUIRED; stats live under src/triattention/
        # calibration/<model>.pt.
        ensure_plugin(backend="triattention")
        os.environ["VLLM_PLUGINS"] = "triattention"
        os.environ["LOCKS_DISABLE"] = "1"
        os.environ["KVCOMP_DYN_DISABLE"] = "1"
        os.environ["KVCOMP_QUEST_DISABLE"] = "1"
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        if args.budget > 0:
            os.environ["KVCOMP_TRIATT_BUDGET"] = str(args.budget)
        # FIX-3 (faithfulness): the published HF reasoning method has NO sink pin and
        # NO recent-window pin -- the whole PROMPT is the protection (decode.py) and
        # the freely-selected count is budget - prompt_len. Force sink=local=0.
        os.environ.setdefault("KVCOMP_TRIATT_SINK", "0")
        os.environ.setdefault("KVCOMP_TRIATT_LOCAL", "0")
        os.environ["KVCOMP_TRIATT_STATS"] = str(
            REPO / "src" / "triattention" / "calibration" / f"{args.model.lower()}.pt")
        if getattr(args, "hf_id", ""):
            os.environ["KVCOMP_TRIATT_HF_ID"] = args.hf_id
        cr_dir = f"B{args.budget}" if args.budget > 0 else f"cr{args.cr:g}"
        enforce_eager = True
        max_num_seqs = args.max_num_seqs or 4
        return cr_dir, enforce_eager, max_num_seqs

    if method == "kvzip":
        # Standalone KVzip backend (src/kvzip): torch reconstruction scorer
        # (stage 1) produces a per-(layer,kv-head) top-B kept-set; this vLLM
        # backend decodes sparsely over that FROZEN kept-set (loaded per record
        # via kept_store; needs max_num_seqs=1 so exactly one record is active).
        # --budget B => KVCOMP_KVZIP_BUDGET (same B{budget} leaf as Quest/SnapKV).
        ensure_plugin(backend="kvzip")
        os.environ["VLLM_PLUGINS"] = "kvzip"
        os.environ["LOCKS_DISABLE"] = "1"
        os.environ["KVCOMP_DYN_DISABLE"] = "1"
        os.environ["KVCOMP_QUEST_DISABLE"] = "1"
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        if args.budget > 0:
            os.environ["KVCOMP_KVZIP_BUDGET"] = str(args.budget)
        cr_dir = f"B{args.budget}" if args.budget > 0 else f"cr{args.cr:g}"
        enforce_eager = True
        max_num_seqs = 1          # one record active -> one kept-set at a time
        return cr_dir, enforce_eager, max_num_seqs

    if method == "rocketkv":
        # Standalone faithful RocketKV backend (src/rocketkv; parity-gated
        # against the exec'd official NVlabs source, src/rocketkv/test_parity.py).
        # Stage 1 = SnapKV++ permanent prompt eviction (GQA-group-summed scores,
        # maxpool kernel 63, observation window 32 -- BOTH fixed by the paper,
        # 3.3 "we empirically set the kernel size to 63 in all our experiments";
        # infllm_utils.py:140-141 hardcodes them, so they are NOT budget-derived).
        # Stage 2 = HSA top-k2 every decode step over the stage-1 survivors.
        # --budget B is the paper's TOKEN BUDGET t (3.6): total decode KV traffic
        # per (layer, attention GROUP) in K+V-pair equivalents, split evenly
        # between HSA step 2 (estimation, k1 head dims over ceil(L/chunk) pages)
        # and step 3 (attention, k2 = t//2 tokens). It is a TRAFFIC budget, not a
        # residency budget: stage-1 keeps prompt_budget = t*c^(1-r) tokens
        # resident, which is several times B. Achieved-vs-nominal is stamped per
        # run (rocketkv.reads_per_head_pair_mean == B is the on-budget check).
        # KVCOMP_ROCKETKV_MAXNEW is stamped per record set by stamp_record_env
        # and is LOAD-BEARING: the official code always passes the generation
        # allowance (infllm_utils.py:208), and with MAXNEW=0 on a long-generation
        # run the decomposition degenerates to chunk_size=1 / k1=head_dim, i.e.
        # no reduction at all.
        ensure_plugin(backend="rocketkv")
        os.environ["VLLM_PLUGINS"] = "rocketkv"
        os.environ["LOCKS_DISABLE"] = "1"
        os.environ["KVCOMP_DYN_DISABLE"] = "1"
        os.environ["KVCOMP_QUEST_DISABLE"] = "1"
        os.environ["KVCOMP_LSE_DISABLE"] = "1"
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        if args.budget > 0:
            os.environ["KVCOMP_ROCKETKV_BUDGET"] = str(args.budget)
        cr_dir = f"B{args.budget}" if args.budget > 0 else f"cr{args.cr:g}"
        # eager: data-dependent top-k / gather is not cudagraph-capturable.
        enforce_eager = True
        max_num_seqs = args.max_num_seqs or 4
        return cr_dir, enforce_eager, max_num_seqs

    if method == "pariskv":
        # Standalone faithful ParisKV backend (src/pariskv): pure-torch analytic
        # PolarANN + 6-tier collision + 4-bit RaBitQ selection, decoded through our
        # sparse token attention. FIXED-budget: --budget B => KVCOMP_PARISKV_BUDGET
        # (same B{budget} leaf / achieved axis as Quest/SnapKV); final_topk =
        # B - sink - local, achieved = sink+local+buffer+final_topk logged per run.
        # Same isolation contract as quest. sink/local/interval overridable via
        # KVCOMP_PARISKV_{SINK,LOCAL,UPDATE_INTERVAL,TOPK,FULL_ATTN} (pass-through).
        ensure_plugin(backend="pariskv")
        os.environ["VLLM_PLUGINS"] = "pariskv"
        os.environ["LOCKS_DISABLE"] = "1"
        os.environ["KVCOMP_DYN_DISABLE"] = "1"
        os.environ["KVCOMP_QUEST_DISABLE"] = "1"
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        if args.budget > 0:
            os.environ["KVCOMP_PARISKV_BUDGET"] = str(args.budget)
        cr_dir = f"B{args.budget}" if args.budget > 0 else f"cr{args.cr:g}"
        # eager: data-dependent collision/rerank top-k + gather is not
        # cudagraph-capturable.
        enforce_eager = True
        max_num_seqs = args.max_num_seqs or 4
        return cr_dir, enforce_eager, max_num_seqs

    if method == "locks":
        # USE the shipped src/locks LOCKS-Fast vLLM plugin AS-IS (no plugin code
        # changes): variant=fast, CLSE score + nrm GQA combine + lookahead d=2, on
        # the Triton path (sm_120). Page size = engine block_size (--block-size 16).
        # Verified-live banners: [locks] ACTIVE variant=fast / lookahead d=2 WIRED /
        # QuadState score=clse combine=nrm. The plugin's budget knob is a page
        # FRACTION (1-cr), NOT absolute tokens, so the leaf is cr<cr> (or cov<c>
        # for adaptive coverage); the achieved per-unit budget is recorded per run.
        import json as _json
        os.environ["VLLM_PLUGINS"] = "locks"
        os.environ.pop("LOCKS_DISABLE", None)          # register() MUST fire
        os.environ["KVCOMP_DYN_DISABLE"] = "1"
        os.environ["KVCOMP_QUEST_DISABLE"] = "1"
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        # ONE score (rki4, the packed rank-8 int-4 S4 hand-CUDA scorer); the
        # quad/clse/r8 variants and the --score flag were deleted 2026-07-22.
        # rki4 is CUDA-ONLY (no Triton reference), so use_cuda is forced.
        assert not args.score or args.score == "rki4", (
            f"locks: --score {args.score!r} no longer exists; rki4 is the only "
            "score")
        cfg = {
            "variant": "fast", "quad_combine": "nrm",
            "r8_rank": int(os.environ.get("LOCKS_R8_RANK", "8")),
            "use_cuda": True,
            "force_eager": True,
            "sink_pages": int(os.environ.get("LOCKS_SINK_PAGES", "1")),
            "window_pages": int(os.environ.get("LOCKS_WINDOW_PAGES", "1")),
        }
        if args.budget > 0:
            # FIXED absolute per-(layer,kv-head) budget = EXACTLY B tokens
            # RESIDENT (a hard memory limit), matching the baselines' axis. The
            # always-on sink + recent window pages are counted INSIDE B (the
            # plugin adds them on top of `budget_pages`), so the SELECTED count
            # is B//page - sink - window and total attended = B//page pages.
            cfg["budget_pages"] = max(
                1, args.budget // page - cfg["sink_pages"] - cfg["window_pages"])
            cr_dir = f"B{args.budget}"
        elif args.cr and args.cr > 0:
            cfg["budget"] = round(1.0 - args.cr, 4)
            cr_dir = f"cr{args.cr:g}"
        else:
            cfg["coverage"] = float(os.environ.get("LOCKS_COVERAGE", "0.95"))
            cr_dir = f"cov{cfg['coverage']:g}"
        os.environ["LOCKS_CONFIG"] = _json.dumps(cfg)
        enforce_eager = True
        max_num_seqs = args.max_num_seqs or 4
        # AFTER max_num_seqs is known: the CO lane's support depends on it.
        _apply_deployed_kernel_env(args, max_num_seqs)
        return cr_dir, enforce_eager, max_num_seqs

    # locks: run as ISOLATED full-KV selection via the dynkv backend/plugin
    # (VLLM_PLUGINS=dynkv excludes the auto-loading locks MEM plugin, whose
    # default K-only cache carries the mns>1 V-corruption bug and would measure
    # the mem system, not pure selection). Apples-to-apples with quest: both are
    # isolated, full-KV, continuous-batched selection; only the page score
    # differs (locks quad/lse vs quest envelope).
    ensure_plugin(backend=args.backend)
    os.environ["VLLM_PLUGINS"] = "dynkv"
    os.environ["LOCKS_DISABLE"] = "1"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    if args.budget > 0:
        b_pages = str(max(1, args.budget // page))
        os.environ["KVCOMP_DYN_BUDGET_ABS" if args.backend == "v1"
                   else "KVCOMP_DYN_FIXB"] = b_pages
        cr_dir = f"B{args.budget}"
    else:
        os.environ["KVCOMP_DYN_BUDGET"] = str(round(1.0 - args.cr, 4))
        cr_dir = f"cr{args.cr:g}"
    os.environ["KVCOMP_DYN_TABLE"] = args.table or "qhead"
    os.environ["KVCOMP_DYN_SCORE"] = args.score or "quad"
    if args.topp:
        os.environ["KVCOMP_DYN_TOPP"] = str(args.topp)
    # eager: the isolated dynkv backend does a CPU<->CUDA copy the (excluded)
    # locks mem plugin normally makes cudagraph-safe; capture would fail. Accuracy
    # is identical eager vs graph (same selection), and it matches quest (eager).
    enforce_eager = True
    # v0 accuracy gate: decode rows in mixed prefill+decode waves fall
    # back to dense (only pure-decode waves are byte-identical), so mns>1
    # under-tests the method. v1 handles mns>1 natively. The batched
    # dynkv_plugin.py loops over all rows in a pure-decode wave, so an explicit
    # --max-num-seqs is honored for v0 (short-prompt reasoning: mixed waves are
    # a negligible fraction of decode steps); default stays 1 when unspecified.
    max_num_seqs = (args.max_num_seqs or 1) if args.backend == "v0" \
        else (args.max_num_seqs or 4)
    return cr_dir, enforce_eager, max_num_seqs


# --------------------------------------------------------------------------- #
# Record sharding / results layout                                             #
# --------------------------------------------------------------------------- #
def parse_slice(spec: str) -> Optional[Tuple[int, int]]:
    if not spec:
        return None
    i, n = spec.split("/")
    i, n = int(i), int(n)
    if not (0 <= i < n):
        raise ValueError(f"bad --record-slice {spec!r} (want 0<=i<n)")
    return i, n


def slice_records(records: List[Any], spec: str) -> List[Any]:
    sl = parse_slice(spec)
    return records if sl is None else records[sl[0]:: sl[1]]


def part_dir(args: argparse.Namespace) -> str:
    """limitN > fracX > full — limited runs never clobber full-run artifacts."""
    if args.limit:
        return f"limit{args.limit}"
    if args.fraction < 1.0:
        return f"frac{args.fraction:g}"
    return "full"


def leaf_dir(args: argparse.Namespace, benchmark: str, subset: str,
             cr_dir: str) -> Path:
    leaf = (REPO / "results" / f"{args.model}-vllm" / args.tag / benchmark
            / subset / cr_dir / f"seed{getattr(args, 'seed', 0) or 0}"
            / part_dir(args))
    sl = parse_slice(args.record_slice)
    if sl is not None:
        leaf = leaf / f"slice{sl[0]}of{sl[1]}"
    leaf.mkdir(parents=True, exist_ok=True)
    return leaf


def git_rev() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              cwd=REPO, capture_output=True, text=True,
                              timeout=10).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def base_manifest(args: argparse.Namespace, *, benchmark: str, subset: str,
                  enforce_eager: bool, max_num_seqs: int,
                  n_records: int, record_ids: List[Any], wall_s: float,
                  **extra: Any) -> Dict[str, Any]:
    import vllm as _vllm
    man = {
        "engine": f"vllm-{_vllm.__version__}",
        "benchmark": benchmark,
        "subset": subset,
        "tag": args.tag,
        "cr": args.cr,
        "n_records": n_records,
        "record_ids": record_ids,
        "wall_time_s": round(wall_s, 1),
        "records_per_min": round(60.0 * n_records / wall_s, 3) if wall_s else None,
        "fraction": args.fraction,
        "limit": args.limit,
        "record_slice": args.record_slice or None,
        "backend": args.backend,
        "enforce_eager": enforce_eager,
        "max_num_seqs": max_num_seqs,
        "block_size": args.block_size or None,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "hf_id": args.hf_id,
        "git_rev": git_rev(),
        "hostname": os.uname().nodename,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "vllm_env": {k: v for k, v in os.environ.items()
                     if k.startswith("VLLM_") and k != "VLLM_LOGGING_LEVEL"},
        "dyn_env": {k: v for k, v in os.environ.items()
                    if k.startswith("KVCOMP_DYN_")},
    }
    # Quest: stamp (a) SPARSE ACTIVATION -- the fraction of eligible decode rows
    # that actually took the sparse path, and (b) the measured GQA union tax.
    # (a) is a VALIDITY gate, not a statistic: under vLLM V1 chunked prefill with
    # max_num_seqs > 1 a decode row rides along with a prefill chunk, max_query_len
    # is then the chunk size rather than 1, and the whole step is silently served by
    # dense FlashAttention -- a cell that scores like FullKV under a quest tag.
    # Anything below 1.0 means the cell is NOT a Quest result and must be discarded.
    # LOCKS/LOCKS: same validity gate as quest. src/locks/backend/attn.py has the
    # identical `max_query_len != 1` disjunct, so under chunked prefill with
    # max_num_seqs > 1 some DECODE ROWS are served by stock FA -- measured as
    # FullKV under the locks tag, which INFLATES us. Stamp it so every cell is
    # auditable; frac < 1.0 means the cell is partially dense.
    if resolve_method(args) == "shadowkv":
        man["shadowkv"] = {
            "budget": args.budget,
            "rank": int(os.environ.get("KVCOMP_SHADOWKV_RANK", "160")),
            "chunk_size": int(os.environ.get("KVCOMP_SHADOWKV_CHUNK", "8")),
            "local_chunk": int(os.environ.get("KVCOMP_SHADOWKV_LOCAL", "4")),
            # MUST match the name src/shadowkv/config.py:from_env reads. A mismatch
            # here made every manifest report 48 while the runs used 0/0/24.
            "outlier_chunk": int(os.environ.get("KVCOMP_SHADOWKV_OUTLIER_CHUNK", "48")),
            "sparse_budget_pinned": os.environ.get("KVCOMP_SHADOWKV_SPARSE_BUDGET"),
        }
        try:
            from shadowkv.backend.attn import get_activation as _sk_act
            a = _sk_act()
            if a is not None:
                man["shadowkv_activation"] = {
                    "eligible_steps": a["eligible"], "sparse_steps": a["sparse"],
                    # the gate requires dense_decode_rows explicitly; omitting it
                    # made every cell fail with dense_decode_rows=None even at a
                    # measured 100.00% activation.
                    "dense_decode_rows": a["eligible"] - a["sparse"],
                    "frac": a["frac"],
                    "dense_reasons": a.get("dense_fallback_reasons", {}),
                    "VALID": bool(a["frac"] >= 1.0),
                }
        except Exception as e:  # noqa: BLE001
            man["shadowkv_activation"] = {"ERROR": repr(e)}
        # decode.get_workload()'s dense_step_frac counts ONLY the degenerate
        # branch INSIDE the sparse decode; steps that bail at the attn gate never
        # reach it. Stamped under a DIFFERENT name so it can never be mistaken
        # for the activation gate.
        try:
            from shadowkv.decode import get_workload as _sk_wl
            w = _sk_wl()
            if w:
                man["shadowkv_workload"] = w
        except Exception:  # noqa: BLE001
            pass

    # KVzip: EVICTION-based and query-agnostic, so the kept-set is frozen before
    # decode rather than re-selected per step. Per-step activation is STILL the
    # right validity gate -- a decode row that bails to stock FA is a FullKV row
    # under the kvzip tag exactly as it is for quest -- but it is NOT sufficient
    # for kvzip, so two more invariants are stamped alongside it:
    #   * kvzip_workload.ctx_kept_per_kv_head_mean == the nominal budget (the
    #     global top-k gives each unit a VARIABLE count whose mean is B), and
    #     reads_per_kv_head_mean, which additionally counts the always-kept tail
    #     (question + generated) that KVzip never evicts and B does not cover;
    #   * kept_set_bound: the decode asserts the active kept-set's ctx_len is
    #     consistent with the row it is serving, so a cell can no longer be
    #     produced from the WRONG record's selection.
    if resolve_method(args) == "kvzip":
        man["kvzip"] = {
            "budget": args.budget,
            "n_sink": int(os.environ.get("KVCOMP_KVZIP_NSINK", "4")),
            "chunk_size": int(os.environ.get("KVCOMP_KVZIP_CHUNK", "2048")),
            "prev_postfix": int(os.environ.get("KVCOMP_KVZIP_PREV_POSTFIX", "8")),
            "kvzip_plus": os.environ.get("KVCOMP_KVZIP_PLUS", "0") == "1",
            "layerwise": os.environ.get("KVCOMP_KVZIP_LAYERWISE", "0") == "1",
            "level": ("pair-uniform"
                      if os.environ.get("KVCOMP_KVZIP_LAYERWISE", "0") == "1"
                      else "pair"),
            "selection_granularity": "token",
            "selection_unit": "kv_head",
        }
        try:
            from kvzip.backend.attn import get_activation as _kz_act
            a = _kz_act()
            if a is not None:
                man["kvzip_activation"] = {
                    "eligible_steps": a["eligible"], "sparse_steps": a["sparse"],
                    # the gate requires dense_decode_rows explicitly; omitting it
                    # makes every cell fail with dense_decode_rows=None even at a
                    # measured 100.00% activation.
                    "dense_decode_rows": a["eligible"] - a["sparse"],
                    "frac": round(a["frac"], 6),
                    "dense_reasons": a.get("dense_fallback_reasons", {}),
                    "VALID": bool(a["frac"] >= 1.0),
                }
        except Exception as e:  # noqa: BLE001
            man["kvzip_activation"] = {"ERROR": repr(e)}
        try:
            from kvzip.decode import get_workload as _kz_wl
            w = _kz_wl()
            if w:
                man["kvzip_workload"] = w
                if args.budget:
                    man["kvzip_workload"]["achieved_over_nominal_ctx"] = round(
                        w["ctx_kept_per_kv_head_mean"] / float(args.budget), 4)
                    man["kvzip_workload"]["achieved_over_nominal_reads"] = round(
                        w["reads_per_kv_head_mean"] / float(args.budget), 4)
        except Exception:  # noqa: BLE001
            pass

    if resolve_method(args) == "locks":
        # THE LANE STAMP. Before 2026-07-22 a cell's kernel configuration was
        # recoverable only by grepping banners out of an engine log that may not
        # have been kept, which is how the accuracy and efficiency lanes ran
        # different systems for months without anyone being able to prove it.
        #   resolved_env  : what the resolver chose for this (arch, mns, ctx)
        #   effective_env : what os.environ ACTUALLY held (an --env override
        #                   wins over the bundle, so these can differ; when
        #                   they do, `overridden` is true and effective_env is
        #                   the configuration that produced the score)
        #   reductions    : every lane dropped, with the fact that dropped it
        man["locks_lanes"] = dict(_LANE_RESOLUTION) or {
            "resolved": "unresolved",
            "WARNING": "configure_env did not resolve a lane set for this cell",
        }
        # every locks-facing env var actually present, so the stamp survives
        # future flags nobody thought to enumerate here.
        man["locks_env"] = {k: v for k, v in sorted(os.environ.items())
                            if k.startswith(("LOCKS_", "RKI4_"))
                            and k != "LOCKS_CONFIG"}
        try:
            from locks.backend.attn import get_activation as _locks_act
            a = _locks_act()
            if a is not None:
                man.setdefault("locks_activation", {})
                man["locks_activation"]["sparse_decode_rows"] = a["sparse"]
                man["locks_activation"]["dense_decode_rows"] = a["dense"]
                man["locks_activation"]["frac"] = round(a["frac"], 6)
                man["locks_activation"]["dense_reasons"] = a["dense_reasons"]
                man["locks_activation"]["VALID"] = bool(a["frac"] >= 1.0)
        except Exception as e:  # noqa: BLE001
            man["locks_activation"] = {"error": str(e)}
    # LSE (exact log-sum-exp oracle): same validity gate as locks/quest.
    # src/lse/backend/attn.py had the identical `max_query_len != 1` disjunct
    # (fixed 2026-07-22 with the same batch-split mechanism); stamp the
    # accounting so every lse cell is auditable exactly like an locks cell.
    # frac < 1.0 means part of the cell was served FullKV and is INFLATED.
    if resolve_method(args) == "lse":
        man["lse"] = {
            "budget": args.budget,
            "page": int(os.environ.get("KVCOMP_LSE_PAGE", "16")),
            "sink_pages": int(os.environ.get("KVCOMP_LSE_SINK_PAGES", "1")),
            "recent_pages": int(os.environ.get("KVCOMP_LSE_RECENT_PAGES", "1")),
            "dense_layers": 0,       # FROZEN (src/lse/config.py)
            "combine": "nrm"    # FROZEN (src/lse/config.py),
        }
        try:
            from lse.backend.attn import get_activation as _lse_act
            a = _lse_act()
            if a is not None:
                man["lse_activation"] = {
                    "sparse_decode_rows": a["sparse"],
                    "dense_decode_rows": a["dense"],
                    "frac": round(a["frac"], 6),
                    "dense_reasons": a["dense_reasons"],
                    "kernel_path": a["kernel_path"],
                    "VALID": bool(a["frac"] >= 1.0),
                }
        except Exception as e:  # noqa: BLE001
            man["lse_activation"] = {"error": str(e)}
    if resolve_method(args) == "rkv":
        man["rkv"] = {"budget": args.budget,
                      "buffer": int(os.environ.get("KVCOMP_RKV_BUFFER", "128")),
                      "window_size": int(os.environ.get("KVCOMP_RKV_WINDOW", "8")),
                      "kernel_size": int(os.environ.get("KVCOMP_RKV_KERNEL", "7")),
                      "mix_lambda": float(os.environ.get("KVCOMP_RKV_LAMBDA", "0.1")),
                      "retain_ratio": float(os.environ.get("KVCOMP_RKV_RETAIN_RATIO", "0.2")),
                      "retain_direction": os.environ.get("KVCOMP_RKV_RETAIN_DIR", "last")}
        try:
            from rkv.backend.attn import get_activation as _rkv_act
            a = _rkv_act()
            if a is not None:
                man["rkv_activation"] = {
                    "sparse_decode_rows": a["sparse"],
                    "dense_decode_rows": a["dense"],
                    "frac": round(a["frac"], 6),
                    "dense_reasons": a["dense_reasons"],
                    "VALID": bool(a["frac"] >= 1.0),
                }
        except Exception as e:  # noqa: BLE001
            man["rkv_activation"] = {"error": str(e)}
    if resolve_method(args) == "triattention":
        man["triattention"] = {"budget": args.budget}
        try:
            from triattention.backend.attn import get_activation as _tri_act
            a = _tri_act()
            if a is not None:
                man["triattention_activation"] = {
                    "sparse_decode_rows": a["sparse"],
                    "dense_decode_rows": a["dense"],
                    "frac": round(a["frac"], 6),
                    "dense_reasons": a["dense_reasons"],
                    "VALID": bool(a["frac"] >= 1.0),
                }
        except Exception as e:  # noqa: BLE001
            man["triattention_activation"] = {"error": str(e)}
    if resolve_method(args) == "tova":
        man["tova"] = {"budget": args.budget}
        try:
            from tova.backend.attn import get_activation as _tova_act
            a = _tova_act()
            if a is not None:
                man["tova_activation"] = {
                    "sparse_decode_rows": a["sparse"],
                    "dense_decode_rows": a["dense"],
                    "frac": round(a["frac"], 6),
                    "dense_reasons": a["dense_reasons"],
                    "VALID": bool(a["frac"] >= 1.0),
                }
        except Exception as e:  # noqa: BLE001
            man["tova_activation"] = {"error": str(e)}
    if resolve_method(args) == "lazyeviction":
        man["lazyeviction"] = {
            "budget": args.budget,
            "window": int(os.environ.get("KVCOMP_LAZYEVICT_WINDOW", "0")) or None,
            "window_ratio": float(os.environ.get("KVCOMP_LAZYEVICT_WINDOW_RATIO",
                                                 str(363.0 / 1492.0))),
            "alpha": float(os.environ.get("KVCOMP_LAZYEVICT_ALPHA", "1e-4"))}
        try:
            from lazyeviction.backend.attn import get_activation as _lz_act
            a = _lz_act()
            if a is not None:
                man["lazyeviction_activation"] = {
                    "sparse_decode_rows": a["sparse"],
                    "dense_decode_rows": a["dense"],
                    "frac": round(a["frac"], 6),
                    "dense_reasons": a["dense_reasons"],
                    "VALID": bool(a["frac"] >= 1.0)}
        except Exception as e:  # noqa: BLE001
            man["lazyeviction_activation"] = {"error": str(e)}
    if resolve_method(args) == "quest":
        man["quest"] = {"budget": args.budget, "page": args.quest_page}
        try:
            from quest.backend.attn import get_activation
            act = get_activation()
            if act is not None:
                man["quest"]["sparse_activation"] = round(act["frac"], 6)
                man["quest"]["sparse_steps"] = act["sparse"]
                man["quest"]["eligible_steps"] = act["eligible"]
                man["quest"]["dense_fallback_reasons"] = act["dense_fallback_reasons"]
                man["quest"]["VALID"] = bool(act["frac"] >= 1.0)
        except Exception as e:  # never let accounting break a run
            man["quest"]["activation_error"] = str(e)
        try:
            from quest.decode import read_stats
            st = read_stats()
            if st is not None:
                union, qhead, total, units, kp = st
                man["quest"]["union_pages_per_kv_head"] = round(union / units, 3)
                man["quest"]["k_pages_per_q_head"] = round(kp / units, 3)
                man["quest"]["gqa_union_tax"] = round(union / max(kp, 1.0), 4)
                man["quest"]["read_frac"] = round(union / max(total, 1.0), 6)
        except Exception as e:  # noqa: BLE001
            man["quest"]["stats_error"] = str(e)
    # MagicPIG: record the ACHIEVED sampled fraction (the honest budget axis vs
    # Quest). The backend runs in-process (V1_MULTIPROCESSING=0), so its decode
    # counter is readable here. Also stamp the (K,L) config.
    if resolve_method(args) == "magicpig":
        man["magicpig"] = {"K": args.magicpig_k, "L": args.magicpig_l}
        try:
            from magicpig.decode import get_workload
            wl = get_workload()
            if wl is not None:
                man["magicpig"]["achieved_frac"] = round(wl["frac"], 5)
                man["magicpig"]["attended_per_head"] = round(
                    wl["attended"] / max(1, wl["steps"]), 2)
                man["magicpig"]["decode_steps"] = wl["steps"]
        except Exception as e:  # never let accounting break a run
            man["magicpig"]["workload_error"] = str(e)
    # RocketKV: (a) SPARSE ACTIVATION -- the same validity gate as quest/shadowkv
    # (src/rocketkv/backend/attn.py had the identical `max_query_len != 1` whole-
    # step bail until the batch-split landed, so pre-fix cells could be part
    # FullKV under the rocketkv tag); (b) the ACHIEVED read decomposition, which
    # for RocketKV is NOT just the attended tokens: the paper (3.6) defines the
    # token budget as the TOTAL decode traffic, half for HSA step-2 estimation
    # and half for step-3 attention, so `reads_per_head_pair_mean` (K+V-pair
    # equivalents, the paper's own unit) is the achieved-vs-nominal axis.
    if resolve_method(args) == "rocketkv":
        man["rocketkv"] = {
            "token_budget": args.budget,
            "max_new_tokens": int(os.environ.get("KVCOMP_ROCKETKV_MAXNEW", "0")),
            "window_size": int(os.environ.get("KVCOMP_ROCKETKV_WINDOW", "32")),
            "kernel_size": int(os.environ.get("KVCOMP_ROCKETKV_KERNEL", "63")),
            "r_override": os.environ.get("KVCOMP_ROCKETKV_R") or None,
        }
        try:
            from rocketkv.decode import get_workload as _rk_wl
            w = _rk_wl()
            if w is not None:
                man["rocketkv"].update(w)
                if args.budget > 0:
                    man["rocketkv"]["achieved_over_nominal_pair"] = round(
                        w["reads_per_head_pair_mean"] / args.budget, 4)
                # a non-zero count here means some sequence decoded with NO
                # stage-1 eviction at all (its observation window was never
                # seeded) -- strictly more generous than RocketKV, and invisible
                # to the activation gate, so surface it explicitly.
                man["rocketkv"]["stage1_intact"] = (
                    w.get("stage1_skipped_no_window", 0) == 0)
        except Exception as e:  # noqa: BLE001  never let accounting break a run
            man["rocketkv"]["workload_error"] = str(e)
        try:
            from rocketkv.backend.attn import get_activation as _rk_act
            a = _rk_act()
            if a is not None:
                man["rocketkv_activation"] = {
                    "sparse_decode_rows": a["sparse"],
                    "dense_decode_rows": a["eligible"] - a["sparse"],
                    "frac": round(a["frac"], 6),
                    "dense_reasons": a["dense_fallback_reasons"],
                    "VALID": bool(a["frac"] >= 1.0),
                }
        except Exception as e:  # noqa: BLE001
            man["rocketkv_activation"] = {"ERROR": repr(e)}
    # ParisKV: record the ACHIEVED attended tokens/kv-head + dense-step fraction
    # (the honest budget axis; in-process since V1_MULTIPROCESSING=0). Stamp the
    # config knobs so achieved-vs-nominal is auditable.
    if resolve_method(args) == "pariskv":
        man["pariskv"] = {
            "budget": args.budget,
            "sink": int(os.environ.get("KVCOMP_PARISKV_SINK", "4")),
            "local": int(os.environ.get("KVCOMP_PARISKV_LOCAL", "64")),
            "update_interval": int(os.environ.get("KVCOMP_PARISKV_UPDATE_INTERVAL", "128")),
            "final_topk": int(os.environ.get("KVCOMP_PARISKV_TOPK", "0"))
            or max(1, args.budget - int(os.environ.get("KVCOMP_PARISKV_SINK", "4"))
                   - int(os.environ.get("KVCOMP_PARISKV_LOCAL", "64"))),
        }
        try:
            from pariskv.decode import get_workload
            wl = get_workload()
            if wl is not None:
                man["pariskv"].update(wl)
        except Exception as e:  # never let accounting break a run
            man["pariskv"]["workload_error"] = str(e)
    man.update(extra)
    return man


def write_leaf(leaf: Path, metrics: Dict[str, Any], manifest: Dict[str, Any],
               predictions: Optional[List[Dict[str, Any]]] = None,
               latency: Optional[Dict[str, Any]] = None) -> None:
    (leaf / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    (leaf / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    if predictions is not None:
        with open(leaf / "predictions.jsonl", "w", encoding="utf-8") as f:
            for p in predictions:
                f.write(json.dumps(p, ensure_ascii=False, default=str) + "\n")
    if latency is not None:
        (leaf / "latency.json").write_text(json.dumps(latency, indent=2, default=str))


# --------------------------------------------------------------------------- #
# Per-record env stamping                                                      #
# --------------------------------------------------------------------------- #
def stamp_record_env(args: argparse.Namespace, records: List[Any]) -> None:
    """Stamp per-run env that a plugin reads at construction time.

    No-op for every method EXCEPT rocketkv: its stage-1 prompt-budget formula
    (src/rocketkv/reference.py::rocket_params) needs the record generation
    length, read from ``KVCOMP_ROCKETKV_MAXNEW`` (src/rocketkv/config.py:74,
    default 0). RULER / InfiniteBench run ONE task per invocation, so all
    records share ``max_new_tokens``; we stamp the max to be safe.

    THIS IS LOAD-BEARING, not a nicety. The official code ALWAYS passes the
    generation allowance (infllm_utils.py:208 ``max_seq_len =
    min(len(tokenized_prompt) + max_new_tokens, model_max_len)``; :210 passes
    ``eval_params['max_new_tokens']`` as total_max_new_tokens), and the whole
    adaptive decomposition is computed against that total. Leaving it 0 on a
    long-generation run collapses the intermediate compression ratio c2 to 1.0,
    which makes chunk_size=1 and k1=head_dim -- i.e. the HSA estimation performs
    NO reduction at all and rescans every resident token's full key each step.
    That is a configuration artifact, NOT RocketKV behaviour: with the correct
    value the estimation costs exactly t/2 even at 39K generated tokens.
    Every runner that builds records must call this.
    """
    if getattr(args, "method", None) != "rocketkv":
        return
    if not records:
        return
    mn = max(int(r.get("_max_new", r.get("max_new_tokens", 0)) or 0)
             for r in records)
    os.environ["KVCOMP_ROCKETKV_MAXNEW"] = str(mn)


# --------------------------------------------------------------------------- #
# Engine + latency sidecar                                                     #
# --------------------------------------------------------------------------- #
def make_llm(args: argparse.Namespace, *, max_model_len: int, enforce_eager: bool,
             max_num_seqs: int, enable_prefix_caching: bool = False,
             cap: int = CAP, **extra: Any):
    # ``cap`` upper-bounds max_model_len. Default = CAP (40960, the Qwen3-4B /
    # LongBench / RULER native cap). Long-context benchmarks (InfiniteBench,
    # 100-200K tokens) pass a larger cap so the model's own context is honored.
    from vllm import LLM
    kwargs: Dict[str, Any] = dict(
        model=args.hf_id,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=min(max_model_len, cap),
        enforce_eager=enforce_eager,
        max_num_seqs=max_num_seqs,
        enable_prefix_caching=enable_prefix_caching,
        # multi-GPU for large models (DeepSeek V3/V3.2 need TP=8); default 1 keeps
        # every existing single-GPU run byte-unchanged.
        tensor_parallel_size=int(getattr(args, "tensor_parallel_size", 1) or 1),
    )
    if getattr(args, "trust_remote_code", False):
        kwargs["trust_remote_code"] = True
    if args.block_size:
        kwargs["block_size"] = args.block_size
    if getattr(args, "latency_sidecar", False):
        # offline LLM defaults disable_log_stats=True -> RequestOutput.metrics
        # is None; the sidecar needs engine stats on.
        kwargs["disable_log_stats"] = False
    kwargs.update(extra)
    return LLM(**kwargs), kwargs


def request_latency(outs: List[Any], wall_s: float) -> Dict[str, Any]:
    """Best-effort per-request latency from RequestOutput.metrics + aggregates.

    Offline-batched semantics: all requests are submitted at once, so
    ``ttft_s`` (when available) includes in-engine queueing behind the batch —
    a throughput-mode number, NOT the serving TTFT (use bench_serve.py for
    that). ``decode_tok_per_s`` = (gen_tokens-1)/(last_token-first_token) is a
    per-request decode-rate and is comparable across configs.
    """
    per_req = []
    have_metrics = 0
    total_gen = total_prompt = 0
    for o in outs:
        gen = len(o.outputs[0].token_ids) if o.outputs else 0
        d: Dict[str, Any] = {
            "request_id": getattr(o, "request_id", None),
            "prompt_tokens": len(o.prompt_token_ids or []),
            "gen_tokens": gen,
            "finish_reason": o.outputs[0].finish_reason if o.outputs else None,
        }
        total_gen += gen
        total_prompt += d["prompt_tokens"]
        m = getattr(o, "metrics", None)
        try:
            if m is not None:
                # vLLM 0.24 (v1 RequestStateStats): first_token_latency +
                # monotonic first/last_token_ts. Older engines: arrival_time +
                # first/last_token_time (wall). Support both.
                got = False
                ttft = getattr(m, "first_token_latency", None)
                first = (getattr(m, "first_token_ts", None)
                         or getattr(m, "first_token_time", None))
                last = (getattr(m, "last_token_ts", None)
                        or getattr(m, "last_token_time", None))
                if not ttft and first and getattr(m, "arrival_time", None):
                    ttft = first - m.arrival_time
                if ttft:
                    d["ttft_s"] = round(ttft, 4)
                    got = True
                if gen > 1 and first and last and last > first:
                    d["decode_tok_per_s"] = round((gen - 1) / (last - first), 2)
                    got = True
                have_metrics += got
        except Exception:  # noqa: BLE001 — sidecar must never kill a run
            pass
        per_req.append(d)
    n = len(outs)
    return {
        "n_requests": n,
        "wall_s": round(wall_s, 2),
        "prompt_tokens": total_prompt,
        "gen_tokens": total_gen,
        "gen_tok_per_s": round(total_gen / wall_s, 2) if wall_s else None,
        "records_per_min": round(60.0 * n / wall_s, 3) if wall_s else None,
        "per_request_engine_metrics": have_metrics,
        "per_request": per_req,
        "_note": "offline llm.generate() wave; ttft includes in-engine "
                 "queueing — serving numbers come from bench_serve.py",
    }


def greedy_params(max_tokens: int, *, temperature: float = 0.0,
                  top_p: float = 1.0, top_k: int = -1, seed: int = 0, n: int = 1):
    """SamplingParams: greedy when temperature==0, else seeded sampling. n>1
    draws n samples per prompt (avg@k; vLLM shares the prefill across samples)."""
    from vllm import SamplingParams
    if temperature and temperature > 0:
        return SamplingParams(temperature=temperature, top_p=top_p,
                              top_k=top_k, seed=seed, max_tokens=max_tokens, n=n)
    return SamplingParams(temperature=0, max_tokens=max_tokens, n=n)
