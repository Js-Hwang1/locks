"""benchmarks/registry.py -- the SINGLE SOURCE OF TRUTH for how every
accuracy benchmark is run in vLLM on this cluster.

One place answers: for a given (method, benchmark, budget), what plugin runs,
what env is exported, which runner is invoked, on which model, with which
flags, on which vLLM backend, and where the results land. `benchmarks/run.py`
reads ONLY this file; `benchmarks/REPRODUCE.md` mirrors it.

WHY THIS EXISTS
---------------
The method->plugin mapping already lives in ONE authoritative place at run time:
`vllm/integration/runner_common.py::configure_env()`, which every runner calls
and which sets VLLM_PLUGINS + the core KVCOMP_* per --method. This registry does
NOT duplicate that; it captures the three things configure_env() does NOT own:

  (1) the sm_120 CONTAINER ENV BLOCK (HOME, node-local /tmp stack, cache dirs,
      LD_LIBRARY_PATH glob, attention-backend policy) that the ~40 sweep
      scripts each copy-paste inside `container_exec.sh bash -lc '...'`;
  (2) the PER-METHOD EXTRAS the sweep scripts export but configure_env() does
      not (KVCOMP_LSE_COMBINE=nrm; LOCKS_R8_RANK + LOCKS_LOOKAHEAD; the dynkv
      KVCOMP_DYN_* score/window flags; --score / --table / --cr flags); and
  (3) the locks entry-point dist-info materialization.

TWO LOCKS DISPATCH PATHS (they are different plugins on different axes)
----------------------------------------------------------------------
  * locksfast (src/locks plugin, VLLM_PLUGINS=locks): FIXED per-(layer,kv-head)
    TOKEN budget. Driven by `--budget B --score {clse,quad,r8,rki4}` on the
    shared grid {64,128,256,512,1024,2048}; backend v1; cr_dir = B{budget}.
    This is the apples-to-apples budget line and the deployable release.
  * locks / dynkv (dynkv plugin, VLLM_PLUGINS=dynkv): ADAPTIVE per-head COVERAGE.
    Driven by `--cr C --table kvunion` + KVCOMP_DYN_SCORE; backend v0; cr_dir =
    cr{C}. This is the topp+kvunion flagship (CLAUDE.md STATUS).
  Both plugins PATCH their own attention backend, so neither sets
  VLLM_ATTENTION_BACKEND. locksfast materializes its entry-point dist-info;
  dynkv is pre-registered in the stack.

ENV-BLOCK FAMILIES (verified against every scripts/*.sh that sets --method)
--------------------------------------------------------------------------
  family "locksfast" : no VLLM_ATTENTION_BACKEND; stub flash_attn; materialize
                       the locks general-plugin dist-info in KVCOMP_VLLM_SITE.
  family "dynkv"     : no VLLM_ATTENTION_BACKEND; no materialization (dynkv is
                       registered in the stack). Adds VLLM_ENABLE_V1_MULTI-
                       PROCESSING=0 + HF_HUB_OFFLINE=1 (v0 path).
  family "fa"        : standard vLLM attention + a KV-selection hook;
                       VLLM_ATTENTION_BACKEND=FLASH_ATTN (FA2 on sm_120). Some
                       reasoning sweeps omit it (Qwen3-4B auto-selects FA2 on
                       sm_120); run.py sets it uniformly for family "fa" and
                       exposes --attn-backend to override.

RESULTS LAYOUT (owned by runner_common.leaf_dir/part_dir; preserved exactly)
----------------------------------------------------------------------------
  results/{model}-vllm/{tag}/{benchmark}/{subset}/{cr_dir}/seed{seed}/{part}
    cr_dir : B{budget} (tokens) | cr{C} (coverage) | cr0 (fullkv) |
             K{k}L{l} (magicpig)
    part   : limit{N} > frac{f} > full   (full == fraction 1.0)
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple


# --------------------------------------------------------------------------- #
# node-local vLLM 0.24 stack + sm_120 container env block (identical across
# every sweep script; <ROOT> is substituted with $KVCOMP_ROOT at build time).
# --------------------------------------------------------------------------- #
VLLM_STACK = "/tmp/kvcomp_vllm24"          # node-local self-contained torch 2.8 stack
CACHE_ROOT = "/tmp/kvcomp_cache24"
HOME_DIR = "/tmp/kvcomp_home"

# base exports shared by ALL families. LD_LIBRARY_PATH / PYTHONPATH are
# shell-computed and emitted specially by run.py.
BASE_ENV: Dict[str, str] = {
    "HOME": HOME_DIR,
    "KVCOMP_VLLM_SITE": VLLM_STACK,
    "XDG_CACHE_HOME": CACHE_ROOT,
    "VLLM_CACHE_ROOT": f"{CACHE_ROOT}/vllm",
    "TRITON_CACHE_DIR": f"{CACHE_ROOT}/triton",
    "TRITON_LIBCUDA_PATH": "/.singularity.d/libs",
    "HF_HOME": "<ROOT>/hf_cache",
    "FLASHINFER_DISABLE_VERSION_CHECK": "1",   # sm_120 import-time cubin bypass
    "VLLM_LOGGING_LEVEL": "WARNING",
}
PYTHONPATH_TMPL = f"{VLLM_STACK}:<ROOT>/src"
LD_LIBRARY_PATH_SHELL = (
    f'$(ls -d {VLLM_STACK}/nvidia/*/lib 2>/dev/null | tr "\\n" ":")${{LD_LIBRARY_PATH:-}}'
)
FA_BACKEND = "FLASH_ATTN"                    # family "fa" attention backend (FA2 on sm_120)

# locks entry-point + flash_attn-stub materialization (family "locksfast" only;
# idempotent, byte-for-byte from locks_r_sweep.sh lines 26-32).
LOCKS_MATERIALIZE = f"""\
mkdir -p {VLLM_STACK}/locks-0.1.dist-info {VLLM_STACK}/flash_attn
printf 'Metadata-Version: 2.1\\nName: locks\\nVersion: 0.1\\n' > {VLLM_STACK}/locks-0.1.dist-info/METADATA
printf '[vllm.general_plugins]\\nlocks = locks.backend.register:register\\n' > {VLLM_STACK}/locks-0.1.dist-info/entry_points.txt
: > {VLLM_STACK}/locks-0.1.dist-info/RECORD
printf 'raise ModuleNotFoundError("flash_attn stubbed out (locks)")\\n' > {VLLM_STACK}/flash_attn/__init__.py"""

# extra exports family "dynkv" adds on the v0 coverage path (lbv1_budget_sweep.sh)
DYNKV_ENV: Dict[str, str] = {
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "HF_HUB_OFFLINE": "1",
    "KVCOMP_DYN_WINDOW_PAGES": "16",
}


# --------------------------------------------------------------------------- #
# MODELS: name -> HF id / plain-dir path. Retrieval uses the PLAIN local dir
# (flat symlinks outside the hub cache) so vLLM loads it directly and never runs
# a snapshot-completeness check on the gated Llama repo (works with or without
# HF_HUB_OFFLINE). Reasoning uses the ungated Qwen3-4B id. <ROOT> -> $KVCOMP_ROOT.
# --------------------------------------------------------------------------- #
# ``model_type`` is the arch key the LANE RESOLVER (below) keys off. It is a
# CACHE of the model's own config.json, not a second source of truth:
# ``model_type_of()`` prefers the on-disk config whenever the model resolves to
# a local directory and only falls back to this table for hub ids.
MODELS: Dict[str, dict] = {
    "llama3.1-8B": {
        "hf_id": "<ROOT>/models/Llama-3.1-8B-Instruct",
        "model_type": "llama",
        "note": "plain-dir symlink (bypasses gated-repo snapshot check on sm_120)",
    },
    "qwen3-4B": {
        "hf_id": "Qwen/Qwen3-4B",
        "model_type": "qwen3",       # QK-norm: refuses the QFIRST_CO lane
        "note": "ungated + cached; runner default for reasoning (thinking ON)",
    },
    "qwen3-32B": {
        "hf_id": "Qwen/Qwen3-32B",
        "model_type": "qwen3",       # QK-norm: refuses the QFIRST_CO lane
        "note": "architecture-generality SCALE cell (4B -> 32B, same family/"
                "protocol; 64q/8kv = G8, d128). ungated + cached (62G, 17 "
                "shards). Reasoning thinking ON; single-GPU on b40x4 (97GB) "
                "needs small --max-num-seqs (weights 62G + ~8.6GB KV/32K seq).",
    },
    "qwen3-30b-a3b": {
        "hf_id": "Qwen/Qwen3-30B-A3B-Thinking-2507",
        "model_type": "qwen3_moe",
        "note": "architecture-generality MoE cell (same family/generation/"
                "~params as qwen3-32B dense -> clean dense-vs-MoE ablation; "
                "32q/4kv = G8, d128, 3B active). cached 57G.",
    },
    "ernie-21b-a3b": {
        "hf_id": "baidu/ERNIE-4.5-21B-A3B-Thinking",
        "model_type": "ernie4_5_moe",
        "note": "architecture-generality cell: DIFFERENT-FAMILY MoE (Baidu; "
                "20q/4kv = G5 -> exercises the generic g-tile lane; d128, "
                "131K ctx, thinking). Replaces the Qwen pair per user pivot "
                "2026-07-27 (breadth over same-family ablation).",
    },
    "r1-distill-32b": {
        "hf_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        "model_type": "qwen2",
        "note": "architecture-generality cell: DIFFERENT-FAMILY large dense "
                "reasoner (DeepSeek R1 distillation on Qwen2 arch; 40q/8kv = "
                "G5 -> generic g-tile lane; d128, 131K ctx). REPLACED "
                "exaone-deep-32b (user 2026-07-27): its 32K window forced a "
                "30720 generation cap vs the 38912 standard -- R1-Distill "
                "runs the FULL standard protocol with zero deviations.",
    },
    "glm-4-9b-1m": {
        "hf_id": "THUDM/glm-4-9b-chat-1m",
        "model_type": "chatglm",
        "note": "ungated + cached (hf_cache/hub/models--THUDM--glm-4-9b-chat-1m); "
                "ChatGLM4 arch (chatglm model_type), native vLLM impl but needs "
                "trust_remote_code for the ChatGLM4 tokenizer; native 1M context; "
                "InfiniteBench long-context model (thinking OFF).",
    },
}

BUDGET_GRID = (64, 128, 256, 512, 1024, 2048)   # shared per-(layer,kv-head) token grid
COVERAGE_GRID = (0.90, 0.95)                     # dynkv adaptive-coverage points (1-cr)


# =========================================================================== #
# THE DEPLOYED LANE SET -- the PRODUCTION DEFAULT of every locks accuracy cell
# =========================================================================== #
# WHY THIS EXISTS (a twice-repeated failure, not hygiene).
#
# The deployed kernel configuration has always lived in ONE place --
# benchmarks/efficiency/e2e.py::arm_setup -- and only the EFFICIENCY lane read
# it. The ACCURACY lane (runner_common.configure_env, driven by run.py) never
# learned about it, so:
#
#   * every accuracy number ever collected ran with QFIRST_CO, FIX-C, HMAX,
#     SELECT-V2, TAIL-GRAPH and EXACTB OFF while every latency number ran with
#     them ON. The two lanes have never measured the same system, and the
#     question "is your fast path the one you validated?" had no answer;
#   * the same disease one layer down: runner_common defaulted AMASS_LOOKAHEAD
#     to "2", so the production accuracy method silently ran a DEPRECATED
#     selection path for months.
#
# Owner ruling 2026-07-22: "make the default be the PRODUCTION so we do NOT
# make mistakes." So: the default below is the FULL DEPLOYED SET, and the
# opt-DOWN is the thing you have to type.
#
# THE DESIGN PROBLEM. Two configurations cannot take the whole set today:
#   * QK-norm archs (Qwen3, Gemma-3): LOCKS_QFIRST_CO absorbs the rope into
#     kernels that apply no per-head norm, so enabling it there is WRONG, not
#     merely unsupported. attnwire.wire() refuses it by name at boot.
#   * max_num_seqs > 1: attn.py::_forward_fast_batchsplit asserts
#     `not _Q_ABSORBED` (a decode row riding a prefill chunk reconstructs q,
#     which the q-absorbed lanes do not publish on that path).
#
# WHY A REDUCTION HERE IS NOT SILENT DEGRADATION. Three properties, all of
# which the historical failure lacked:
#   1. a reduction happens ONLY on a POSITIVELY IDENTIFIED incompatibility
#      (a known QK-norm model_type, a measured mns > 1 against a probe of the
#      actual assert in the tree, a ctx above the deployed gate). Anything
#      unknown keeps the FULL set and is left to fail loudly in the engine --
#      guessing is what produced this round;
#   2. every reduction is ANNOUNCED on stdout with the lane, the arch/config
#      fact that caused it, and the flag that forces it back; and
#   3. the RESOLVED lane set is STAMPED IN THE MANIFEST next to the config
#      read-back, so "which configuration produced this number" is a property
#      of the artifact and not of a log that may not have been kept.
#
# The knob (LOCKS_DEPLOYED, exported into the container like everything else):
#   unset / "auto" -> deployed, reduced-and-announced where positively needed
#   "1" / "force"  -> deployed, NO automatic reduction (engine refuses loudly)
#   "noco"         -> the portable subset (everything except the two
#                     rope-absorbing flags); valid on every arch, every mns
#   "0" / "off"    -> none of it (the pre-2026-07-22 accuracy lane; ablations)
# --------------------------------------------------------------------------- #

# verbatim from benchmarks/efficiency/e2e.py::arm_setup (the ctx<=64K cell)
DEPLOYED_KERNEL_ENV: Dict[str, str] = {
    "RKI4_MMA": "1",
    "LOCKS_RKI4_RANK": "8",
    "LOCKS_TAIL_GRAPH": "1",
    "LOCKS_HMAX": "1",
    "LOCKS_SEL_V2": "1",
    "LOCKS_SEL_EXACTB": "1",
    "LOCKS_PDL": "0",
}
# the two rope-absorbing flags: one lane, always resolved together (FIX-C is
# the CO lane's cover schedule; e2e sets both or neither).
DEPLOYED_CO_ENV: Dict[str, str] = {
    "LOCKS_QFIRST_CO": "1",
    "LOCKS_QFIRST_FIXC": "1",
}
DEPLOYED_KEYS: Tuple[str, ...] = (tuple(DEPLOYED_KERNEL_ENV)
                                  + tuple(DEPLOYED_CO_ENV))
CO_LANE = "LOCKS_QFIRST_CO+LOCKS_QFIRST_FIXC"
# e2e gates the CO lane at ctx <= 64K (arm_setup: `if ctx <= 65536`); above it
# the lane regresses and at >= 512K it hard-fails the AOS score assert. An
# accuracy cell above the gate must therefore run the same reduced set the
# efficiency cell would.
CO_CTX_CEILING = 65536

# model_type values whose attention applies a PER-HEAD q_norm/k_norm. Membership
# is the ONLY positive QK-norm signal used; a model_type outside this set is
# taken as non-QK-norm, and if that is ever wrong the engine refuses loudly
# (attnwire.wire names the arch and the opt-down) rather than mis-scoring.
QK_NORM_MODEL_TYPES = frozenset({
    "qwen3", "qwen3_moe", "qwen3_next",
    "gemma3", "gemma3_text", "gemma2",
    "olmo2", "cohere2",
})


def model_type_of(model_key: str = "", hf_id: str = "") -> str:
    """The model's HF ``model_type``, or "" when it cannot be determined
    WITHOUT guessing. Prefers the model's own config.json (authoritative);
    falls back to the MODELS table for hub ids that are not local dirs."""
    if hf_id and os.path.isdir(hf_id):
        try:
            with open(os.path.join(hf_id, "config.json")) as f:
                mt = json.load(f).get("model_type") or ""
            if mt:
                return str(mt)
        except (OSError, ValueError):
            pass
    if model_key in MODELS:
        return str(MODELS[model_key].get("model_type") or "")
    return ""


def batchsplit_qabsorbed_ok(root: str) -> Tuple[Any, str]:
    """Can the fast batch-split path (mns > 1) serve the q-absorbed lanes?

    Probes the ACTUAL guard in the tree instead of hardcoding today's answer,
    because that guard is being lifted in a separate change: if the assert is
    gone the resolver stops reducing on its own, and if it is still there the
    resolver keeps CO off at mns > 1. Returns (True | False | None, why);
    None means "cannot tell", which by rule 1 above does NOT reduce."""
    ov = os.environ.get("LOCKS_BATCHSPLIT_QABSORBED", "")
    if ov in ("0", "1"):
        return ov == "1", f"LOCKS_BATCHSPLIT_QABSORBED={ov} (explicit override)"
    path = os.path.join(root, "src", "locks", "backend", "attn.py")
    try:
        with open(path) as f:
            src = f.read()
    except OSError as e:
        return None, f"cannot read {path}: {e}"
    m = re.search(r"\n    def _forward_fast_batchsplit\b", src)
    if m is None:
        return True, "attn.py has no _forward_fast_batchsplit (path retired)"
    body = src[m.end():]
    nxt = re.search(r"\n    def ", body)
    if nxt:
        body = body[:nxt.start()]
    # STATEMENT position only (`^\s*assert`). The first version of this probe
    # matched anywhere on the line and so kept firing on the fix's own comment
    # -- `# ... this used to be \`assert not _NOROPE and not _Q_ABSORBED\`` --
    # i.e. it read the tombstone as the guard and reduced a lane that was
    # already supported. A probe that cannot tell code from prose is not a
    # probe.
    if re.search(r"^[ \t]*assert\s+not\b[^\n]*_Q_ABSORBED", body, re.M):
        return False, ("attn.py::_forward_fast_batchsplit still asserts "
                       "not _Q_ABSORBED")
    return True, ("attn.py::_forward_fast_batchsplit no longer asserts "
                  "not _Q_ABSORBED")


def normalize_lane_request(value: str) -> str:
    """LOCKS_DEPLOYED / LOCKS_LANES spelling -> auto | force | noco | off."""
    v = (value or "").strip().lower()
    if v in ("", "auto", "default", "deployed"):
        return "auto"
    if v in ("1", "true", "on", "force"):
        return "force"
    if v == "noco":
        return "noco"
    if v in ("0", "false", "off", "none"):
        return "off"
    raise SystemExit(
        f"LOCKS_DEPLOYED={value!r}: expected auto (default) | 1 | noco | 0")


def resolve_lane_set(*, requested: str = "", model_key: str = "",
                     hf_id: str = "", max_num_seqs: int = 1,
                     ctx_ceiling: int = 0, root: str = "") -> Dict[str, Any]:
    """Resolve the kernel lane set for ONE locks cell. Pure: same inputs ->
    same answer on the host (run.py, so --dry-run shows the truth) and inside
    the container (runner_common, which stamps it into the manifest).

    Returns a dict that is BOTH the applied env and the manifest record."""
    req = normalize_lane_request(requested)
    root = root or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    mt = model_type_of(model_key, hf_id)
    bs_ok, bs_why = batchsplit_qabsorbed_ok(root)
    facts: Dict[str, Any] = {
        "model_key": model_key or None,
        "model_type": mt or "unknown",
        "max_num_seqs": int(max_num_seqs or 0),
        "ctx_ceiling": int(ctx_ceiling or 0),
        "batchsplit_qabsorbed": bs_ok,
        "batchsplit_probe": bs_why,
    }
    reductions: List[Dict[str, str]] = []

    if req == "off":
        env: Dict[str, str] = {}
        resolved = "off"
    elif req == "noco":
        env = dict(DEPLOYED_KERNEL_ENV)
        resolved = "noco"
    else:
        if req == "auto":
            if mt in QK_NORM_MODEL_TYPES:
                reductions.append({
                    "lane": CO_LANE,
                    "reason": (f"arch {mt} applies a per-head QK-norm; the CO "
                               "lane absorbs the rope into kernels that apply "
                               "no head norm, so it would be WRONG here "
                               "(attnwire.wire refuses it at boot)"),
                    "force": "LOCKS_DEPLOYED=1",
                })
            if int(max_num_seqs or 0) > 1 and bs_ok is False:
                reductions.append({
                    "lane": CO_LANE,
                    "reason": (f"max_num_seqs={max_num_seqs} > 1 and {bs_why}; "
                               "a decode row riding a prefill chunk takes the "
                               "batch-split path, which has no q-absorbed "
                               "variant and asserts"),
                    "force": "LOCKS_DEPLOYED=1",
                })
            if int(ctx_ceiling or 0) > CO_CTX_CEILING:
                reductions.append({
                    "lane": CO_LANE,
                    "reason": (f"ctx ceiling {ctx_ceiling} > {CO_CTX_CEILING}: "
                               "e2e::arm_setup gates the CO lane at ctx<=64K, "
                               "so above it the DEPLOYED configuration is the "
                               "portable subset"),
                    "force": "LOCKS_DEPLOYED=1",
                })
        env = dict(DEPLOYED_KERNEL_ENV)
        if reductions:
            resolved = "noco"
        else:
            env |= DEPLOYED_CO_ENV
            resolved = "deployed"
    return {
        "requested": req,
        "resolved": resolved,
        "env": env,
        "reductions": tuple(reductions),
        "facts": facts,
    }


def lane_banner(lane: Dict[str, Any], where: str, source: str = "",
                upstream: Any = ()) -> List[str]:
    """The announcement. Printed by run.py (host) and by runner_common (in the
    engine process) so a reduction can never happen quietly.

    ``source`` names where the REQUEST came from ("LOCKS_DEPLOYED" = a human
    opt-down, "LOCKS_LANES" = run.py's own resolution, "" = the default), and
    ``upstream`` replays the reductions run.py already made, so the engine log
    states the full reason even though the engine only sees the outcome."""
    f = lane["facts"]
    out = [f"[locks] LANE SET ({where}): requested={lane['requested']}"
           + (f" (from {source})" if source else " (default)")
           + f" resolved={lane['resolved']} "
           f"arch={f['model_type']} mns={f['max_num_seqs']} "
           f"ctx_ceiling={f['ctx_ceiling'] or 'n/a'}",
           "[locks] LANE ENV: " + (" ".join(f"{k}={v}" for k, v in
                                            sorted(lane["env"].items()))
                                   or "(none)")]
    for r in list(upstream) + list(lane["reductions"]):
        out.append(f"[locks] LANE REDUCED: dropped {r['lane']} -- {r['reason']}"
                   f"  [force with {r['force']}]")
    if (lane["resolved"] != "deployed" and not lane["reductions"]
            and not list(upstream)):
        out.append(f"[locks] LANE OPT-DOWN: LOCKS_DEPLOYED={lane['requested']} "
                   "was requested explicitly; this is NOT the deployed set")
    return out


def effective_max_num_seqs(bench: "Bench", override: Any = None) -> int:
    """The max_num_seqs the runner will actually use: an explicit --max-num-seqs
    wins (argparse last-wins), else the bench default, else the runner default
    (4 for locks). Needed HOST-side so run.py resolves the same lane set the
    container does."""
    if override is not None:
        return int(override)
    ea = list(bench.extra_args)
    if "--max-num-seqs" in ea:
        return int(ea[ea.index("--max-num-seqs") + 1])
    return 4


def bench_ctx_ceiling(bench: "Bench", length: Any = None) -> int:
    """An UPPER BOUND on the context a cell of this bench will decode over, or
    0 when it cannot be bounded without guessing (0 never reduces)."""
    ea = list(bench.extra_args)
    if "--max-model-len" in ea:
        return int(ea[ea.index("--max-model-len") + 1])
    if bench.length_axis:                       # RULER: --length is the ctx
        return int(length) if length else max(bench.length_axis)
    if bench.leaf == "longbench":
        return 32768        # run_longbench_vllm.py: max_model_len=min(L, 32768)
    if bench.leaf == "reasoning":
        return 40960        # runner_common.CAP (Qwen3-4B native, no YaRN)
    return 0


# --------------------------------------------------------------------------- #
# METHODS: human name -> how to run it.
#   runner_method : value passed to the runner's --method (resolve_method set:
#                   fullkv|locks|locksfast|quest|magicpig|rkv|snapkv|lse).
#   family        : "locksfast" | "dynkv" | "fa" -- selects the container-env block.
#   budget_style  : "tokens"   -> --budget B (grid BUDGET_GRID); cr_dir=B{b}; v1.
#                   "coverage" -> --cr C --table kvunion; cr_dir=cr{C}; v0.
#                   "dense"    -> no budget (fullkv); cr_dir=cr0.
#                   "klsh"     -> --magicpig-k/-l; cr_dir=K{k}L{l}.
#   backend       : default vLLM backend for this method (v1 fixed-budget /
#                   v0 dynkv coverage). Always overridable via --backend.
#   tag           : default results tag (matches the PUBLISHED results dir).
#   env           : EXTRA exports NOT set by configure_env() (sweep-script only).
#   flags         : extra runner flags (e.g. --score rki4). --table kvunion for
#                   coverage methods is added by run.py from budget_style.
#   stub          : parent still porting the backend; listed for discoverability.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Method:
    key: str
    runner_method: str
    family: str = "fa"                       # "locksfast" | "dynkv" | "fa"
    budget_style: str = "tokens"             # "tokens" | "coverage" | "dense" | "klsh"
    backend: str = "v1"
    tag: str = ""                            # "" -> defaults to key
    env: Dict[str, str] = field(default_factory=dict)
    flags: Tuple[str, ...] = ()
    # Per-benchmark-leaf runner override. Empty -> the bench's own runner. Set
    # only when a method's vLLM phase cannot be served by the standard runner
    # (kvzip: the decode must activate a precomputed kept-set per record).
    runner_by_leaf: Dict[str, str] = field(default_factory=dict)
    stub: bool = False
    note: str = ""

    @property
    def result_tag(self) -> str:
        return self.tag or self.key


METHODS: Dict[str, Method] = {
    # ---- dense reference (every table needs a same-engine FullKV line) --------
    "fullkv": Method(
        "fullkv", "fullkv", family="fa", budget_style="dense", backend="v1",
        flags=("--table", "fullkv", "--enforce-eager"),
        note="dense; KVCOMP_DYN_DISABLE=1 (configure_env). cr_dir=cr0. Set "
             "--backend v0 to match a dynkv-compared table.",
    ),

    # ---- LOCKS-Fast: FIXED-budget deployable release (src/locks plugin) --------
    # THE MAINLINE.  One score (rki4), no --score flag, no lookahead: the
    # quad/clse/r8 variants and the lookahead path were deleted 2026-07-22.
    "locks": Method(
        "locks", "locks", family="locks", budget_style="tokens",
        backend="v1", tag="locks-rki4",
        note="the shipped LOCKS plugin (src/locks): rank-8 int-4 page summary, "
             "fixed --budget in tokens/unit (production 2048). tag locks-rki4.",
    ),
    "locks-quad": Method(
        "locks-quad", "locks", family="dynkv", budget_style="coverage",
        backend="v0", tag="quad",
        env={"KVCOMP_DYN_R8": "8", "KVCOMP_DYN_R8_INT8": "1",
             "KVCOMP_DYN_SCORE": "quad", "KVCOMP_DYN_QUAD_RP": "2"},
        note="dynkv adaptive coverage, quad page score (lbv1_budget_sweep.sh). "
             "--cr on {0.90,0.95}; cr_dir=cr{C}; backend v0. Published tags "
             "quad5 (cr0.95)/quad10 (cr0.90) -- pass --tag to match.",
    ),
    "locks-lse-cov": Method(
        "locks-lse-cov", "locks", family="dynkv", budget_style="coverage",
        backend="v0", tag="lse5",
        env={"KVCOMP_DYN_R8": "8", "KVCOMP_DYN_R8_INT8": "1"},
        note="dynkv adaptive coverage, exact-LSE page mass (lbv1_budget_sweep.sh "
             "lse5 spec). --cr on {0.90,0.95}; backend v0.",
    ),

    # ---- exact-LSE oracle, FIXED budget (matched-GQA nrm combine) -------------
    "lse": Method(
        "lse", "lse", family="fa", budget_style="tokens", backend="v1",
        tag="lse-nrm", env={},   # defaults now live in src/lse/config.py (dense_layers=0, combine=nrm)
        note="exact log-sum-exp page mass, nrm GQA combine, fixed --budget "
             "(lse_nrm_*.sh). tag lse-nrm.",
    ),

    # ---- LOCKS: lse fork with ONLY the score swapped to clean-room rki4 -------
    "quest": Method("quest", "quest", family="fa", budget_style="tokens",
                    backend="v1",
                    note="Quest page-max bound selection (src/quest)."),
    "snapkv": Method("snapkv", "snapkv", family="fa", budget_style="tokens",
                     backend="v1",
                     note="SnapKV prefill-commit eviction (src/snapkv)."),
    "rkv": Method("rkv", "rkv", family="fa", budget_style="tokens", backend="v1",
                  note="R-KV redundancy+importance eviction (src/rkv)."),
    "triattention": Method("triattention", "triattention", family="fa",
                           budget_style="tokens", backend="v1",
                           note="TriAttention trigonometric decode-time selection "
                                "(src/triattention); final_topk = B - sink - local."),
    "tova": Method("tova", "tova", family="fa", budget_style="tokens",
                   backend="v1",
                   note="TOVA attention-based decode-time eviction (src/tova); "
                        "cache_size = B, one kept-set shared across KV heads."),
    "lazyeviction": Method(
        "lazyeviction", "lazyeviction", family="fa",
        budget_style="tokens", backend="v1",
        note="LazyEviction lagged decode-time eviction (src/lazyeviction; "
             "parity-gated vs official Window_LAZY). --budget B => "
             "KVCOMP_LAZYEVICT_BUDGET = max_kv_capacity (per QUERY-head); "
             "W=obs_size defaults to published AIME ratio 363/1492*B "
             "(KVCOMP_LAZYEVICT_WINDOW to override), alpha=1e-4."),
    "magicpig": Method(
        "magicpig", "magicpig", family="fa", budget_style="klsh", backend="v1",
        flags=("--magicpig-k", "10", "--magicpig-l", "150"),
        note="MagicPIG LSH sampling; knob = (K,L) not a token budget. "
             "cr_dir=K10L150.",
    ),
    "shadowkv": Method(
        "shadowkv", "shadowkv", family="fa", budget_style="tokens", backend="v1",
        # KVCOMP_SHADOWKV_HF_ID is set by runner_common.configure_env from the
        # served --hf-id (model-native RoPE); no static default here so it can
        # never disagree with the model being run.
        env={},
        note="ShadowKV (src/shadowkv; parity-gated vs the official accuracy "
             "class). Pre-RoPE SVD of K concatenated across KV heads (rank 160) "
             "+ mean landmarks (chunk 8) + min-cosine OUTLIER chunks + exact V. "
             "--budget B => KVCOMP_SHADOWKV_BUDGET, solved so achieved == B "
             "(verified 1.000x). Selects PER-KV-HEAD via the GQA group max, so "
             "NO union tax -- at the same nominal B it reads ~58% of Quest, "
             "which must be compared on the ACHIEVED axis. Fixed overhead "
             "32 local + 48*8 outliers = 416 tok/(layer,kv-head). Two distinct limits follow: b<=256 CANNOT FIT (416 > 256, the solver returns sparse_budget=0 and the cell falls through to dense, so those points are structurally excluded); b=512 fits but spends 81% of the budget on fixed overhead, leaving only 96 selectable tokens, so it is a feasible but heavily degraded operating point. Reported at b in {512,1024,2048}. "
             "KVCOMP_SHADOWKV_HF_ID is MANDATORY (RoPE inverse needs it).",
    ),

    "rocketkv": Method(
        "rocketkv", "rocketkv", family="fa", budget_style="tokens", backend="v1",
        note="RocketKV (Behnam et al., ICML 2025; src/rocketkv, parity-gated "
             "against the exec'd official NVlabs source in "
             "src/rocketkv/test_parity.py). TWO stages: (1) SnapKV++ permanent "
             "prompt eviction -- GQA-group-summed scores, maxpool kernel 63 and "
             "observation window 32, BOTH fixed by the paper (3.3) and hardcoded "
             "in infllm_utils.py:140-141, NOT budget-derived; (2) HSA top-k2 "
             "re-selection every decode step over the stage-1 survivors, with a "
             "per-chunk key envelope and a k1-largest-|q| head-dim reduction. "
             "--budget B => KVCOMP_ROCKETKV_BUDGET is the paper's TOKEN BUDGET t "
             "(3.6): total decode KV traffic per (layer, KV head) in K+V-pair "
             "equivalents, split EVENLY between HSA estimation (step 2) and "
             "attention (step 3), so attended == B/2 by construction and the "
             "on-budget check is reads_per_head_pair_mean == B (measured 0.96-1.00x "
             "across 64..2048). It is a TRAFFIC budget, not a residency budget: "
             "stage-1 leaves prompt_budget = t*c^(1-r) tokens resident, several "
             "times B. Selects PER KV HEAD (group mean, rocket.py:268) so there is "
             "no GQA union tax. Whole grid 64..2048 is natively supported.",
    ),

    "pariskv": Method(
        "pariskv", "pariskv", family="fa", budget_style="tokens", backend="v1",
        note="ParisKV analytic PolarANN + 6-tier collision + 4-bit RaBitQ "
             "selection (src/pariskv; faithful pure-torch, parity-gated). "
             "--budget B => KVCOMP_PARISKV_BUDGET; final_topk=B-sink-local, "
             "achieved=sink+local+buffer+final_topk logged (cr_dir=B{budget}). "
             "Knobs KVCOMP_PARISKV_{SINK=4,LOCAL=64,UPDATE_INTERVAL=128,TOPK,"
             "FULL_ATTN=2000}. B<=256 hits the sink+local floor (off-regime).",
    ),

    # ---- stubs: parent porting the backend. Config knobs captured; NOT yet
    #      dispatchable through run.py. ----------------------------------------
    "kvzip": Method(
        "kvzip", "kvzip", family="fa", budget_style="tokens", backend="v1",
        flags=("--phase", "decode",
               "--ksdir", "<ROOT>/results/_kvzip_keptsets"),
        runner_by_leaf={
            "ruler": "vllm/integration/run_kvzip_ruler.py",
            "longbench": "vllm/integration/run_kvzip_longbench.py"},
        note="KVzip context-reconstruction (Kim et al., NeurIPS'25; src/kvzip). "
             "TWO phases. Only the SCORE phase is outside run.py, and only "
             "because it is not a vLLM run at all: it is a torch reconstruction "
             "pass (transformers + src/kvzip/reference.py) that writes per-record "
             "kept-sets to --ksdir, so there is no engine to configure and no "
             "decode activation to gate. Run it with "
             "benchmarks/kvzip_sweep.py --phase score. "
             "The DECODE phase IS dispatched through run.py like every other "
             "arm and gets the same post-run correctness gate; it needs its own "
             "runner (runner_by_leaf) only because the standard runner never "
             "activates a kept-set, and without one every decode step would trip "
             "the `no_kept_set` gate and be served by stock FullKV. "
             "max_num_seqs is FORCED to 1 (runner_common.configure_env): "
             "kept_store binds ONE record at a time and the backend cannot map a "
             "batch row to its record, so mns>1 is a hard assert rather than "
             "cross-record corruption. "
             "SELECTION: token-level (no pages), per KV HEAD (score is the max "
             "over the GQA group), so there is no GQA union tax. "
             "BUDGET: --budget B => KVCOMP_KVZIP_BUDGET, and the offline eviction "
             "is the official `--level pair` GLOBAL top-k across all "
             "(layer, KV-head, position) with the total pinned to B*n_layer*nKV, "
             "so B is the MEAN tokens/(layer,KV-head), not a per-unit cap. "
             "ACHIEVED > NOMINAL: KVzip never evicts the question or the "
             "generated turn, so the decode also reads the whole tail "
             "[ctx_len, S); manifest kvzip_workload stamps "
             "ctx_kept_per_kv_head_mean (== B) and reads_per_kv_head_mean "
             "(== B + tail), and comparisons must use the latter. "
             "Knobs KVCOMP_KVZIP_{NSINK=4,CHUNK=2048,PREV_POSTFIX=8,PLUS,"
             "LAYERWISE,DENSE_LAYERS}; LAYERWISE=1 is the paper's `pair-uniform` "
             "ABLATION (App. C.4) and must not be used for a KVzip row. "
             "Paper-validated regime is a RETAINED RATIO of 0.1..0.9, i.e. "
             "B >= 0.1*L_ctx; below that KVzip still runs (its only floor is "
             "n_sink=4) but is outside anything the authors report.",
    ),
    "vattention": Method(
        "vattention", "vattention", family="fa", budget_style="tokens",
        backend="v1", stub=True,
        note="vAttention adaptive-sampling masker (baselines/sparse-attention-"
             "hub). NOT a vLLM plugin: runs via the hub's HF ModelAdapter "
             "harness (baselines/smoke_vattention.py); knob = base_rate_sampling "
             "(epsilon=0.1, delta=0.05), NOT a token budget. Different dispatch "
             "path -- STUB.",
    ),
}


# --------------------------------------------------------------------------- #
# BENCHES: name -> runner + model + subset handling + default args (extracted
# from the sweep scripts). run.py fills the budget/coverage + fraction/limit.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Bench:
    key: str
    runner: str
    model: str
    leaf: str                                # benchmark segment in the results path
    subsets: Tuple[str, ...] = ()
    length_axis: Tuple[int, ...] = ()
    default_frac: float = 1.0
    extra_args: Tuple[str, ...] = ()
    pass_model: bool = True
    note: str = ""


LONGBENCH_V1_SUBSETS = (
    "narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique",
    "dureader", "gov_report", "qmsum", "multi_news", "trec", "triviaqa", "samsum",
    "passage_retrieval_en",
)
RULER_TASKS = (
    "niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1",
    "niah_multikey_2", "niah_multikey_3", "niah_multivalue", "niah_multiquery",
    "vt", "cwe", "fwe", "qa_1", "qa_2",
)
RULER_LENGTHS = (4096, 8192, 16384, 32768)
INFINITEBENCH_TASKS = (
    "passkey", "number_string", "kv_retrieval", "longdialogue_qa_eng",
    "longbook_sum_eng", "longbook_choice_eng", "longbook_qa_eng",
    "longbook_qa_chn", "math_find", "math_calc", "code_run", "code_debug",
)

BENCHES: Dict[str, Bench] = {
    "longbenchv2": Bench(
        "longbenchv2", "vllm/integration/run_longbench_vllm.py", "llama3.1-8B",
        leaf="longbench_v2", subsets=("0shot", "cot"), default_frac=1.0,
        extra_args=("--dataset", "v2"),
        note="LongBench-v2 MCQ, OFFICIAL THUDM protocol: MIDDLE truncation to "
             "the model window (KVCOMP_TRUNC_MODE=middle, set by the runner), "
             "0shot = direct 128-token answer; cot = two-stage (1024-token "
             "reasoning + document-free 128-token extraction). Metric = "
             "accuracy (+ per-difficulty/length splits from the scorer).",
    ),
    "longbenchv1": Bench(
        "longbenchv1", "vllm/integration/run_longbench_vllm.py", "llama3.1-8B",
        leaf="longbench", subsets=LONGBENCH_V1_SUBSETS, default_frac=1.0,
        pass_model=True,
        extra_args=("--block-size", "16", "--max-num-seqs", "4",
                    "--gpu-memory-utilization", "0.85"),
        note="14 subsets; leaf=longbench; --subset required (or 'all').",
    ),
    "ruler": Bench(
        "ruler", "vllm/integration/run_ruler_vllm.py", "llama3.1-8B",
        leaf="ruler", subsets=RULER_TASKS, length_axis=RULER_LENGTHS,
        default_frac=0.1, pass_model=True,
        extra_args=("--block-size", "16", "--max-num-seqs", "4",
                    "--gpu-memory-utilization", "0.85"),
        note="--length {4096,8192,16384,32768} + --subset all (13 tasks).",
    ),
    "infinitebench": Bench(
        "infinitebench", "vllm/integration/run_infinitebench_vllm.py",
        "glm-4-9b-1m", leaf="infinitebench", subsets=INFINITEBENCH_TASKS,
        default_frac=1.0, pass_model=True,
        extra_args=("--block-size", "16", "--max-num-seqs", "4",
                    "--gpu-memory-utilization", "0.85",
                    "--max-model-len", "131072", "--trust-remote-code"),
        note="∞Bench 12 tasks on GLM-4-9B-chat-1M; leaf=infinitebench; --subset "
             "required (one of INFINITEBENCH_TASKS). Long context (100-200K "
             "tokens): --max-model-len 131072 (make_llm cap), middle "
             "truncation, trust_remote_code (ChatGLM4).",
    ),
    "math500": Bench(
        "math500", "vllm/integration/run_reasoning_vllm.py", "qwen3-4B",
        leaf="reasoning", subsets=("math500",), default_frac=0.1, pass_model=False,
        extra_args=("--subset", "math500", "--max-new-tokens", "16384",
                    "--temperature", "0.6", "--top-p", "0.95", "--top-k", "20",
                    "--block-size", "16", "--max-num-seqs", "24"),
        note="Qwen3-4B thinking ON; frac0.1 default. Cap 16384 = R-KV "
             "(NeurIPS'25) MATH-500 protocol (4096 truncated 42%). mns=24 "
             "fits 16384-cap KV (~2.4GB/seq) on 80GB H200.",
    ),
    "aime25": Bench(
        "aime25", "vllm/integration/run_reasoning_vllm.py", "qwen3-4B",
        leaf="reasoning", subsets=("aime25",), default_frac=1.0, pass_model=False,
        extra_args=("--subset", "aime25", "--max-new-tokens", "38912",
                    "--temperature", "0.6", "--top-p", "0.95", "--top-k", "20",
                    "--avg-k", "1", "--block-size", "16", "--max-num-seqs", "16"),
        note="Qwen3-4B thinking ON; full set; avg@k (AIME protocol, ~38912 tok).",
    ),
    "aime26": Bench(
        "aime26", "vllm/integration/run_reasoning_vllm.py", "qwen3-4B",
        leaf="reasoning", subsets=("aime26",), default_frac=1.0, pass_model=False,
        extra_args=("--subset", "aime26", "--max-new-tokens", "38912",
                    "--temperature", "0.6", "--top-p", "0.95", "--top-k", "20",
                    "--avg-k", "4", "--block-size", "16", "--max-num-seqs", "16"),
        # avg@4 (user protocol ruling 2026-07-27): 30 problems x 4 samples.
        note="AIME 2026 (Feb 2026), post-dates Qwen3 training -> contamination "
             "clean. Same protocol as aime25 (thinking ON, avg@k, ~38912 tok); "
             "replaces aime25 as the reasoning-suite headline.",
    ),
    "lcb": Bench(
        "lcb", "vllm/integration/run_reasoning_vllm.py", "qwen3-4B",
        leaf="reasoning", subsets=("lcb",), default_frac=1.0, pass_model=False,
        extra_args=("--subset", "lcb", "--max-new-tokens", "32768",
                    "--temperature", "0.6", "--top-p", "0.95", "--top-k", "20",
                    "--avg-k", "1", "--block-size", "16", "--max-num-seqs", "16"),
        note="LiveCodeBench code_generation_lite (EXECUTION-scored; replaces "
             "SWE-bench per user 2026-07-27 -- no docker/cloud/patch-apply). "
             "Window via LCB_START/LCB_END (default >=2025-02-01, post-Qwen3; "
             "tighten per model, e.g. DeepSeek-V3.2 arms). Short prompts, "
             "long thinking+code generations -> probes DECODE-time selection "
             "like AIME. Checker reimplemented, arm-consistent.",
    ),

    # ---- SCAFFOLD (2026-07-24, ours_doc/SWEBENCH_DESIGN.md; awaiting user go) --
    # SWE-bench VERIFIED (500), single-shot patch generation + ORACLE retrieval.
    # Mirrors the reasoning benches: the subset is baked into extra_args as
    # --dataset (the swebench runner keys on --dataset, not --subset), so run.py
    # treats leaf=="swebench" like reasoning (no --subset appended). pass_model
    # is False -> the runner's default model (qwen3-4B) is used for the LOCKS
    # lossless curve; DeepSeek-V4-Flash is a separate serving decision (§8).
    # NOT RUNNABLE YET: swebench.build_verified_oracle() raises until the user
    # approves the oracle-build path, and RESOLUTION scoring is OFF-CLUSTER
    # (no docker/podman on the GPU nodes; scripts/swebench_eval_README.md).
    "swebench": Bench(
        "swebench", "vllm/integration/run_swebench_vllm.py", "qwen3-4B",
        leaf="swebench", subsets=("verified-oracle",), default_frac=0.1,
        pass_model=False,
        extra_args=("--dataset", "verified-oracle", "--max-new-tokens", "2048",
                    "--enable-thinking", "off",
                    "--block-size", "16", "--max-num-seqs", "8",
                    "--gpu-memory-utilization", "0.85"),
        note="SWE-bench Verified (500), single-shot + oracle retrieval. Greedy "
             "patch gen (no --temperature => runner greedy_params), thinking OFF "
             "(oracle prompt demands an immediate <patch> block), cap 2048 tok. "
             "leaf=swebench; subset fixed as --dataset verified-oracle. "
             "default_frac=0.1 (50/500 = the >=50-record floor); headline uses "
             "--fraction 1.0. metrics.json is the GENERATION gate only; the real "
             "resolved-% is scored OFF-CLUSTER on preds.jsonl (design doc §2). "
             "SCAFFOLD: verified-oracle build + resolution wrapper are stubs; "
             "smoke a --limit 2 run through run.py to confirm the activation gate "
             "before any sweep (never dispatched via run.py before).",
    ),
}


# --------------------------------------------------------------------------- #
# helpers (used by run.py; kept here so the mapping stays in one file)
# --------------------------------------------------------------------------- #
def resolve_method(name: str) -> Method:
    if name not in METHODS:
        raise KeyError(
            f"unknown method {name!r}. known: {', '.join(sorted(METHODS))}")
    return METHODS[name]


def resolve_bench(name: str) -> Bench:
    if name not in BENCHES:
        raise KeyError(
            f"unknown benchmark {name!r}. known: {', '.join(sorted(BENCHES))}")
    return BENCHES[name]


def cr_dir_for(method: Method, budget=None, cr=None) -> str:
    """The results cr_dir segment produced by runner_common.leaf_dir for this
    method+budget (mirror only -- the runner is authoritative)."""
    style = method.budget_style
    if style == "dense":
        return "cr0"
    if style == "klsh":
        return "K10L150"
    if style == "coverage":
        return f"cr{cr}" if cr is not None else "cr<C>"
    return f"B{budget}" if budget is not None else "B<budget>"
