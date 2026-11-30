#!/usr/bin/env python3
"""End-to-end decode latency instrument (the only one). TTFT / TPOT / ITL.

    python benchmarks/efficiency/e2e.py --arm dense-fa3 --gpu 0 --ctx 16k,64k,256k
    python benchmarks/efficiency/e2e.py --arm locks --rank 8 --gpu 3 --ctx 1m
    python benchmarks/efficiency/e2e.py --arm locks --tp 4 --gpu 4,5,6,7 --ctx 32k,128k --bs 16,64

Runs OUTSIDE the container; spawns one containerized measurement process per
ctx (fresh engine per ctx = the config the cell claims), writes one JSON per
(arm, tp, ctx, bs) cell to the honeycomb:

    results/e2e/tp<TP>/<arm>/ctx<CTX>_bs<BS>.json      arm: dense-fa3|dense-fi|locks[-r4|-r2]

WHAT IS MEASURED (vLLM V1 `engine.step()` driven, output_kind=DELTA, so one
step == one model forward and step timings are real per-token latencies):
  TTFT   submission -> first token, from the measurement prefill
  ITL    per-step time in steady-state decode windows; TPOT = mean ITL
  decode throughput = B / mean_step_time

MEASUREMENT SHAPE (per cell): one warm prefill + clock-ramp decode (JIT,
FlashInfer autotune, graph replay, SM-clock steady detection), then ONE
measurement prefill followed by `--reps` consecutive windows of `--steps`
decode steps on the same live batch. Re-prefilling per rep would cost minutes
per cell at long ctx and adds nothing to the decode metric; window KV drift is
reps*steps tokens (<0.4% at 16K). Requests are aborted, never finished.

VALIDITY GUARDS (each exists because its absence silently corrupts a result):
  lockstep   every window step must emit exactly B tokens (KV pressure makes
             vLLM quietly shrink the batch); violating windows are excluded.
  telemetry  clocks cannot be locked on this cluster: SM clock / power / temp /
             NVML throttle reasons are sampled per window; windows with real
             slowdown reasons (hw/thermal/brake) are excluded. sw_power_cap is
             recorded, not excluded (it is the normal boost governor state).
  kv-cap     if the KV cache cannot hold B*(ctx+n_out) tokens the cell is
             refused, not mislabelled (a .SKIP marker records the refusal so
             the ladder does not re-attempt it forever).
  no-clean   a cell with ZERO clean windows is REFUSED (.DIRTY forensics
             file), never published from dirty windows.
  TP scope   at --tp>1, telemetry and peak-memory fields cover the driver
             GPU/process only and the cell says so (tp_scope_note).
  backend    the resolved attention class / FA version vLLM actually
             dispatches is recorded in the cell (proof, not intent).
  sentinel   locks cells are quarantined (.NOSENTINEL) unless the plugin
             printed "[locks] ACTIVE" inside the engine process.

Hardware identity (host, GPU name/UUID, clocks, power limit) lives INSIDE the
JSON, never in the path. Matched pairs = same GPU, same session, sequential;
cross-node or cross-session cells are never an A/B.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import shlex
import signal
import statistics as st
import subprocess
import threading
import time
from dataclasses import dataclass

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_DEFAULT = "THUDM/glm-4-9b-chat-1m"
LADDER_DEFAULT = "16k,32k,64k,128k,256k,512k,1m"
STACK = "/tmp/kvcomp_vllm24"
STUB = "/tmp/kvcomp_nofa"          # flash_attn shadow (broken NGC .so vs torch 2.11)

TEXT = (
    "The archivists of the floating city catalogued every brass device that arrived "
    "by ferry that long grey season, and each was assigned a drawer, a number, and a "
    "short description written in a hand that nobody could later identify. Some of the "
    "devices ticked. Others were silent, and those were the ones that unsettled the "
    "junior staff, who preferred a mechanism whose intentions could be heard. In the "
    "third winter the catalogue outgrew its room and was moved, drawer by drawer, into "
    "the disused observatory, where the great lens had been removed and sold. There the "
    "numbering continued, though the descriptions grew terser, and by spring they had "
    "become single words: hinge, spiral, whistle, mirror, nothing. A visiting scholar "
    "argued that the collection was itself a device, that the drawers were its teeth and "
    "the ledger its escapement, and that it had been quietly measuring something since "
    "before the city was lifted from its foundations. She was not invited back. "
)


# ================================================================ shared
# (profiler.py imports everything in this section; define once, here)

def parse_ctx(s: str) -> list[int]:
    out = []
    for t in s.split(","):
        t = t.strip().lower()
        mult = 1024 if t.endswith("k") else (1024 * 1024 if t.endswith("m") else 1)
        out.append(int(float(t.rstrip("km")) * mult) if mult > 1 else int(t))
    return out


def arm_dir(arm: str, rank: int) -> str:
    return f"locks-r{rank}" if arm == "locks" and rank != 8 else arm


_DEV_GB: dict[str, float] = {}
_DEV_NAME: dict[str, str] = {}


def device_name(gpu: str) -> str:
    """Product name of the first device in `gpu` ("" if undetectable);
    cached per gpu. Used for silicon-scoped config gates (the PDL flip)."""
    key = str(gpu)
    if key not in _DEV_NAME:
        try:
            idx = key.split(",")[0].strip()
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader",
                 "-i", idx], capture_output=True, text=True, timeout=30)
            _DEV_NAME[key] = out.stdout.strip().splitlines()[0]
        except Exception:
            _DEV_NAME[key] = ""
    return _DEV_NAME[key]


def device_total_gb(gpu: str) -> float:
    """Total memory (GiB) of the first device in `gpu`; 0.0 if undetectable.

    Queried with nvidia-smi (no torch in the outer process). Cached per gpu."""
    key = str(gpu)
    if key not in _DEV_GB:
        try:
            idx = key.split(",")[0].strip()
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits",
                 "-i", idx], capture_output=True, text=True, timeout=30)
            _DEV_GB[key] = float(out.stdout.strip().splitlines()[0]) / 1024.0
        except Exception:
            _DEV_GB[key] = 0.0
    return _DEV_GB[key]


# The LOCKS summary build runs a chunked eigh whose transient (~2.4 GiB at the
# shipped _EIGH_CHUNK) is allocated OUTSIDE vLLM's utilization accounting, on
# top of the summary slabs, so "gpu_util" does NOT bound peak usage for this
# arm. MEASURED failures at util 0.90: GH200 96 GiB at 128K (short by
# 0.03-0.12 GiB) and h200x4-02 139.8 GiB at 128K ("tried to allocate 2.40 GiB,
# 2.40 GiB free") -- the same cell had passed earlier the same day, i.e. the
# margin is allocator-state dependent and the cell is FLAKY, not merely tight.
# Guard: an absolute free-byte floor, which binds only on small-memory devices
# (GH200 96 GiB -> 0.854; H200 139.8 GiB -> inactive, stays 0.90/0.88 by ctx).
# NOT lowered globally: a same-GPU A/B at 64K measured util 0.88 as 0.83%
# SLOWER than 0.90 (8.245 vs 8.178 ms, p50 8.186 vs 8.117;
# results/e2e_pairs/util0718/), i.e. utilization is NOT free at bs=1 -- fewer
# KV blocks change the physical block layout the decode gather walks. Lowering
# it everywhere would bias every LOCKS cell against us by ~0.8%. The residual
# large-card OOM risk is therefore accepted and handled by re-running the cell
# (the instrument quarantines a failed cell rather than publishing it); the
# real fix is a smaller eigh transient, which is method code behind the
# approval gate.
LOCKS_FREE_GIB = 14.0


def arm_setup(arm: str, ctx: int, rank: int, tp: int, tag: str, gpu: str = "",
              budget_tokens: int = 2048):
    """(backend, fa_version, env, gpu_util) for one cell -- the single source
    of the deployed configuration, shared by e2e and profiler so the profile
    is always OF the configuration the cell measured."""
    # Utilization is treated as a MEASUREMENT CONDITION shared by every arm:
    # one value per (device, ctx). Not because it is expensive -- a CONTROLLED
    # A/B/A at 512K (0.90 / 0.88 / 0.90 on one GPU, sequential) measured
    # 16.4921 / 16.5191 / 16.5367 ms, i.e. the series drifts upward with TIME
    # (+0.27% over the three cells) and the utilization effect after drift
    # correction is +0.03%, indistinguishable from zero. (An earlier
    # uncontrolled A-then-B at 64K read 0.83% and was pure drift -- the reason
    # utilization A/Bs must be A/B/A.) Sharing the value across arms is
    # therefore a free consistency property, not a correction for a known cost,
    # and the pre-2026-07-18 asymmetry (LOCKS 0.88 vs dense 0.90 at >=512K) did
    # NOT materially bias the published ratios.
    util = 0.88 if ctx >= 512 * 1024 else 0.90
    tot = device_total_gb(gpu) if gpu else 0.0
    if tot:
        util = min(util, round(1.0 - LOCKS_FREE_GIB / tot, 3))

    dense_env = {"VLLM_PLUGINS": "", "KVCOMP_DYN_DISABLE": "1"}
    if arm == "dense-fa3":
        return "FLASH_ATTN", 3, dense_env, util
    if arm == "dense-fi":
        return "FLASHINFER", 0, dense_env, util
    if arm in ("locks", "locks-mem"):
        cfg = f"/tmp/locks_cfg/{tag}_{arm}_b{budget_tokens}_{ctx}.json"
        os.makedirs("/tmp/locks_cfg", exist_ok=True)
        # The offloaded arm uses the same rki4 scoring and selection settings
        # as the resident arm, with variant mem-kv and host-backed K/V.
        # The token budget includes sink and current pages. budget_pages counts
        # only selectable pages, so subtract sink and window pages from b/page.
        # The fraction budget still controls hot-cache sizing.
        body = {"variant": "fast",
                "budget": min(1.0, budget_tokens / ctx),
                "budget_pages": max(1, budget_tokens // 16 - 2)}
        if arm == "locks-mem":
            body["variant"] = "mem-kv"
            body["r8_screen"] = True
            # Store summary-sized records in the engine pool instead of a full
            # resident key copy. Summary construction gathers keys from the tier.
            # LOCKS_RECORDS=0 disables this layout.
            if os.environ.get("LOCKS_RECORDS", "1") == "1":
                body["mem_summary_cache"] = True
            # The hot-cache capacity scales with the attended working set rather
            # than context length. A larger ratio trades GPU memory for fewer
            # host-memory fetches, capped by the number of context pages.
            body["hot_ratio"] = 24
            # Run residency classification and claims on the side stream in PLAN
            # mode. Pinned misses do not depend on the claim's output in the same
            # step; transport and promotion consume it in subsequent steps.
        with open(cfg, "w") as f:
            json.dump(body, f)
        env = {"VLLM_PLUGINS": "locks", "LOCKS_CONFIG": cfg,
               "RKI4_MMA": "1", "LOCKS_RKI4_RANK": str(rank)}
        # Capture the page-finalization refresh around the cuSOLVER eigensolve
        # using static buffers. This reduces host launch overhead when a new
        # page completes. Validate changes at a decode step after a page
        # boundary so the test exercises a refresh.
        env["LOCKS_TAIL_GRAPH"] = "1"
        # Enable separate query projection and fused-QKV scheduling only at
        # contexts up to 64K. Larger-context paths use different score layouts
        # and retain their existing projection/RoPE sequence.
        # LOCKS_QFIRST_CO=0 disables this path.
        if ctx <= 65536:
            env["LOCKS_QFIRST_CO"] = "1"
            # FIX-C schedules KV projection and RoPE/cache writes alongside page
            # selection at contexts up to 64K. Q projection and page scoring remain
            # on their existing paths. The KV GEMV omits its dependency fence
            # because its inputs precede this chain; the RoPE/write kernel retains
            # the fence on KV completion. Decode is ordered after both operations.
            # The fused-QKV path is disabled at larger contexts. Set
            # LOCKS_QFIRST_FIXC=0 to disable this schedule.
            env["LOCKS_QFIRST_FIXC"] = "1"
        # Programmatic dependent launch is disabled on H200 NVL, where its
        # scheduling overhead can exceed the overlap benefit. GH200 retains
        # PDL. This changes scheduling, not kernel arithmetic or launch order.
        if "GH200" not in device_name(gpu):
            env["LOCKS_PDL"] = "0"
        # The score kernel publishes per-head page maxima. Fused GQA combine
        # and selection consume these maxima and reset the buffer, avoiding a
        # second maximum-reduction scan. The publish/consume handshake must
        # remain paired across graph replays. Enabled only through 64K.
        if ctx <= 65536:
            env["LOCKS_HMAX"] = "1"
            # For HMAX shapes, SELECT-V2 combines GQA scores while building a
            # 13-bit histogram, resolves the boundary bin with warp ballots, and
            # uses full radix refinement for heavy ties. Exact-b tie handling and
            # ascending page order match the standard selector. The supported
            # range is 64 <= P_PAD <= 8192.
            env["LOCKS_SEL_V2"] = "1"
        if arm == "locks-mem":
            env["LOCKS_TIER_SIDE"] = "1"      # see the SIDE note above
            # Under the planned offload schedule, per-layer classification appends
            # to a mailbox. Victim assignment and installation run once per step
            # on the transfer stream. Pin the setting explicitly for reproducible
            # benchmark configurations.
            env["LOCKS_K5_V7"] = "1"
            # Batched K7: the K7 protocol
            # extended to n_req > 1 -- _k5c thin classify per layer (grid
            # already carries the request dim), victim assignment ONCE per
            # step for ALL sequences in _k5_assign on the K5Service
            # transfer stream; _k5b leaves the batch critical path (it was
            # 915.4 ms/step = 97.2% of busy at mem@bs32/32K, phase-1
            # profile: per-(request,kv) serial CLOCK probes against the
            # attended-set S/b=1 pool).  Includes the assign recency-window
            # fix (window = L at batch: the K8 absorb is n_req==1-gated,
            # so the clock ticks per layer there).  bs=1 dispatch is
            # bit-inert (gate keeps n_req==1 as its own disjunct).
            # Kill: LOCKS_K5_V7B=0 (the phase-1 legacy batch ctl).
            env["LOCKS_K5_V7B"] = "1"
            # Fuse graph-head eviction, promotion, and clock updates. Residency
            # classification is integrated into decode, reducing launches and
            # side-stream dependencies before the PDL-enabled attention chain.
            env["LOCKS_K5_HEADV"] = "1"
            env["LOCKS_MEM_K8"] = "1"
            env["LOCKS_MEM_PDL"] = "1"
            # The staging prologue combines lifecycle updates and flush copies.
            # The collect scan runs only when a page completes.
            env["LOCKS_STAGING_CUDA"] = "1"
            # Start offload service after graph replay through the compute_logits
            # hook, overlapping it with the LM head. Defer the completion wait to
            # the next graph entry and copy only valid mailbox entries.
            env["LOCKS_K5_EARLY"] = "1"
            env["LOCKS_MAIL_DIET"] = "1"
            # At batch size 1, the decode kernel's tail-page CTA performs the KV
            # write. The write-hook handshake excludes incompatible capture passes.
            env["LOCKS_MEM_K8D"] = "1"
        if ctx >= 512 * 1024:   # landed long-context kernel set, exactly as deployed
            # Fold per-head maxima in registers for the long-context score path.
            env |= {"RKI4_MMA_AOS": "1", "RKI4_MMA_PFR": "1",
                    "RKI4_MMA_FLAT": "1", "LOCKS_FLAT": "1",
                    "LOCKS_PMAX_FOLD": "1", "LOCKS_PMAX_FOLDR": "1"}
        if tp == 1 and ctx >= 1024 * 1024:  # FINFIX: ladder-green at 1M only
            env["LOCKS_SEL_FINFIX"] = "1"
        return "FLASH_ATTN", 0, env, util
    raise SystemExit(f"unknown arm '{arm}'")


def inner_sh(env: dict, gpu: str) -> str:
    """The container env block (vLLM-0.24 /tmp stack over the NGC venv)."""
    cache = f"/tmp/kvcomp_cache24_g{gpu.replace(',', '_')}"
    exports = "\n  ".join(f"export {k}={shlex.quote(str(v))}" for k, v in env.items())
    # vLLM discovers general plugins via dist-info on sys.path; materialize the
    # locks entry point (idempotent; same bytes as registry.LOCKS_MATERIALIZE)
    # or VLLM_PLUGINS=locks silently loads nothing on a fresh stack.
    if env.get("VLLM_PLUGINS") == "locks":
        di = f"{STACK}/locks-0.1.dist-info"
        exports += f'''
  mkdir -p {di}
  printf 'Metadata-Version: 2.1\\nName: locks\\nVersion: 0.1\\n' > {di}/METADATA
  printf '[vllm.general_plugins]\\nlocks = locks.backend.register:register\\n' > {di}/entry_points.txt
  : > {di}/RECORD'''
    return f'''
  export HOME=/tmp/kvcomp_home
  mkdir -p /tmp/kvcomp_home {cache}/triton {cache}/vllm
  if [ ! -f {STUB}/flash_attn/__init__.py ]; then
    mkdir -p {STUB}/flash_attn
    printf '__version__ = "0.0.0"\\n' > {STUB}/flash_attn/__init__.py
  fi
  {exports}
  export LD_LIBRARY_PATH=$(ls -d {STACK}/nvidia/*/lib 2>/dev/null | tr "\\n" ":")${{LD_LIBRARY_PATH:-}}
  export XDG_CACHE_HOME={cache} VLLM_CACHE_ROOT={cache}/vllm
  export TRITON_CACHE_DIR={cache}/triton TRITON_LIBCUDA_PATH=/.singularity.d/libs
  export HF_HOME={ROOT}/hf_cache HF_HUB_OFFLINE=1
  export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_LOGGING_LEVEL=WARNING
  export TOKENIZERS_PARALLELISM=false FLASHINFER_DISABLE_VERSION_CHECK=1
  export PYTHONPATH={STUB}:{STACK}:{ROOT}/src:{ROOT}/benchmarks/efficiency
  exec "$@"
'''


def run_in_container(argv: list, env: dict, gpu: str, log_path: str,
                     timeout: int, pin: str | None = None,
                     bare: bool = False) -> int:
    """Spawn one measurement process; stdout+stderr -> log_path.

    Default: through scripts/container_exec.sh + the /tmp vLLM stack (the
    cluster). bare=True: direct exec in the caller's env (GH200-class venv
    boxes with no container; caller sources the stack env.sh first). In bare
    mode the locks entry-point dist-info is materialized into a PYTHONPATH
    prefix dir so VLLM_PLUGINS=locks resolves inside the venv."""
    if bare:
        child = {**os.environ, **{k: str(v) for k, v in env.items()},
                 "CUDA_VISIBLE_DEVICES": gpu}
        if env.get("VLLM_PLUGINS") == "locks":
            eps = os.path.expanduser("~/.cache/kvcomp/eps")
            di = os.path.join(eps, "locks-0.1.dist-info")
            os.makedirs(di, exist_ok=True)
            open(os.path.join(di, "METADATA"), "w").write(
                "Metadata-Version: 2.1\nName: locks\nVersion: 0.1\n")
            open(os.path.join(di, "entry_points.txt"), "w").write(
                "[vllm.general_plugins]\nlocks = locks.backend.register:register\n")
            open(os.path.join(di, "RECORD"), "w").close()
            child["PYTHONPATH"] = eps + ":" + child.get("PYTHONPATH", "")
        cmd = (["taskset", "-c", pin] if pin else []) + argv
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w") as lf:
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=lf,
                                 stderr=subprocess.STDOUT, env=child,
                                 start_new_session=True)
            try:
                return p.wait(timeout)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(p.pid, signal.SIGKILL)
                p.wait()
                return -9
    cmd = ["scripts/container_exec.sh", "bash", "-lc", inner_sh(env, gpu), "_"] + argv
    if pin:
        cmd = ["taskset", "-c", pin] + cmd
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w") as lf:
        # start_new_session: on timeout the WHOLE tree (singularity->bash->
        # python engine) must die, or the orphan holds the GPU and silently
        # contends with the next cell's numbers.
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT,
                             env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu},
                             start_new_session=True)
        try:
            return p.wait(timeout)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            return -9


# Flags whose activation the engine ANNOUNCES: if the cell's env asked for the
# feature, its line must appear in the log or the cell did not run the config
# it claims. Keyed on the cell's OWN env, so an A/B control leg that disables a
# flag is judged against what IT requested, not against the deployed default.
_FLAG_SENTINEL = {
    "LOCKS_QFIRST_CO": "QFIRST_CO ACTIVE",
    "LOCKS_QFIRST_FIXC": "FIXC ACTIVE",
    "LOCKS_HMAX": "HMAX handshake ACTIVE",
    "LOCKS_SEL_V2": "SELECT-V2 ACTIVE",
}


def sentinel_ok(arm: str, log_path: str, env: dict | None = None) -> bool:
    """True iff the log proves the cell ran the configuration it claims.

    HARDENED 2026-07-22 (the fallbackless round's own headline finding): the
    old test accepted a cell on "[locks] ACTIVE" alone, which register.py
    prints when vLLM merely asks for the attention backend CLASS. It proves
    NOTHING about which decode path ran, so a cell that silently degraded, or
    that took a capability dispatch into a different implementation, was
    published as if it were the deployed config. Now: no degradation marker
    may appear, and every announced feature the cell's env REQUESTED must
    have announced itself. Failing cells are quarantined (.NOSENTINEL) and
    never plotted, which is the whole point of the gate."""
    if not arm.startswith("locks"):
        return True
    with open(log_path, errors="replace") as f:
        txt = f.read()
    if "[locks] ACTIVE" not in txt:
        return False
    # A degradation marker anywhere invalidates the cell outright.
    for bad in ("FALLBACK", "[locks] register: no LOCKS_CONFIG"):
        if bad in txt:
            return False
    for flag, line in (_FLAG_SENTINEL.items() if env else ()):
        if str(env.get(flag, "0")) == "1" and line not in txt:
            return False
    return True


def cell_timeout(ctx: int) -> int:
    return 5400 if ctx >= 512 * 1024 else 2400


def build_prompts(tok, prompt_len: int, batch: int, seed: int):
    """`batch` distinct natural-text token-id sequences of exactly prompt_len."""
    rng = random.Random(seed * 7919 + 13)
    unit = tok(TEXT, add_special_tokens=False).input_ids
    need = prompt_len + 4096
    blob = (unit * (need // len(unit) + 2))[:need]
    out = [blob[o:o + prompt_len] for o in
           (rng.randrange(0, 4096) for _ in range(batch))]
    assert all(len(x) == prompt_len for x in out)
    return out


def model_max_len(model: str) -> int:
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model, trust_remote_code=True)
    # chatglm exposes seq_length, not max_position_embeddings
    return int(getattr(cfg, "max_position_embeddings", None)
               or getattr(cfg, "seq_length", None) or 131072)


# ================================================================ telemetry
# NVML sampler (clocks are not lockable on this cluster: stability must be
# demonstrated per timed window, not assumed).

THROTTLE_BITS = {
    0x01: "gpu_idle", 0x02: "applications_clocks_setting", 0x04: "sw_power_cap",
    0x08: "hw_slowdown", 0x10: "sync_boost", 0x20: "sw_thermal_slowdown",
    0x40: "hw_thermal_slowdown", 0x80: "hw_power_brake_slowdown",
}
BAD_THROTTLE = 0x08 | 0x20 | 0x40 | 0x80    # real slowdowns -> drop the window
POWER_CAP_BIT = 0x04                        # normal boost governor -> record only


@dataclass
class _Sample:
    t: float; sm: int; temp: int; power: float; throttle: int


class GpuMonitor:
    def __init__(self, period_s: float = 0.05):
        self.period_s = period_s
        self.samples: list[_Sample] = []
        self._stop = threading.Event()

    def start(self):
        import pynvml
        pynvml.nvmlInit()
        self._P = pynvml
        want = None
        with contextlib.suppress(Exception):
            import torch
            want = str(torch.cuda.get_device_properties(0).uuid)
        h = None
        for i in range(pynvml.nvmlDeviceGetCount()):
            hi = pynvml.nvmlDeviceGetHandleByIndex(i)
            u = pynvml.nvmlDeviceGetUUID(hi)
            u = u.decode() if isinstance(u, bytes) else u
            if want and want in u:
                h, self.uuid = hi, u
                break
        if h is None:   # CUDA_VISIBLE_DEVICES remap fallback
            cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
            h = pynvml.nvmlDeviceGetHandleByIndex(int(cvd) if cvd.isdigit() else 0)
            u = pynvml.nvmlDeviceGetUUID(h)
            self.uuid = u.decode() if isinstance(u, bytes) else u
        self.h = h
        self._reasons = (getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None)
                         or pynvml.nvmlDeviceGetCurrentClocksThrottleReasons)

        def loop():
            while not self._stop.is_set():
                with contextlib.suppress(Exception):
                    self.samples.append(_Sample(
                        t=time.perf_counter(),
                        sm=pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM),
                        temp=pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU),
                        power=pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0,
                        throttle=self._reasons(h)))
                self._stop.wait(self.period_s)

        threading.Thread(target=loop, daemon=True).start()
        return self

    def stop(self):
        self._stop.set()

    def static_info(self) -> dict:
        p, h = self._P, self.h

        def g(fn, *a):
            with contextlib.suppress(Exception):
                return getattr(p, fn)(h, *a)

        name = g("nvmlDeviceGetName")
        plim = g("nvmlDeviceGetEnforcedPowerManagementLimit") or 0
        return dict(
            uuid=self.uuid,
            name=name.decode() if isinstance(name, bytes) else name,
            max_sm_mhz=g("nvmlDeviceGetMaxClockInfo", p.NVML_CLOCK_SM),
            power_limit_w=plim / 1000.0,
            driver=(lambda v: v.decode() if isinstance(v, bytes) else v)(
                p.nvmlSystemGetDriverVersion()),
            clocks_locked=False)

    def window(self, t0: float, t1: float) -> dict:
        s = [x for x in self.samples if t0 <= x.t <= t1]
        if not s:
            return dict(n=0)
        sm = [x.sm for x in s]
        thr = 0
        for x in s:
            thr |= x.throttle
        cv = (st.pstdev(sm) / st.mean(sm)) if st.mean(sm) else 0.0
        return dict(
            n=len(s), sm_mhz_med=st.median(sm), sm_mhz_min=min(sm),
            sm_mhz_cv=round(cv, 5), temp_c_max=max(x.temp for x in s),
            power_w_med=round(st.median([x.power for x in s]), 1),
            throttle_reasons=[v for k, v in THROTTLE_BITS.items() if thr & k],
            throttled_bad=bool(thr & BAD_THROTTLE),
            power_capped=bool(thr & POWER_CAP_BIT),
            clock_unstable=bool(cv > 0.02))

    def wait_steady(self, workload, min_iters=4, max_iters=10, tol=0.02, need=4):
        """Run workload() until SM clock is flat: GPUs idle at P8 and the first
        timed windows would otherwise ride the clock ramp."""
        seen, flat = [], 0
        for i in range(max_iters):
            t0 = time.perf_counter(); workload(); t1 = time.perf_counter()
            seen.append(self.window(t0, t1).get("sm_mhz_med", 0))
            if i + 1 >= min_iters and len(seen) >= 2 and seen[-2]:
                flat = flat + 1 if abs(seen[-1] - seen[-2]) / seen[-2] <= tol else 0
                if flat >= need:
                    break
        return dict(warmup_iters=len(seen), warmup_sm_mhz=seen, steady=flat >= need)


# ================================================================ stats
def summarize(xs, pcts=(50, 90, 95, 99)):
    if not xs:
        return {}
    s = sorted(xs); n = len(s)
    d = dict(n=n, mean=st.mean(s), sd=(st.pstdev(s) if n > 1 else 0.0),
             min=s[0], max=s[-1], median=st.median(s))
    for p in pcts:
        d[f"p{p}"] = s[min(n - 1, max(0, round(p / 100 * (n - 1))))]
    d["cv"] = (d["sd"] / d["mean"]) if d["mean"] else 0.0
    return d


def ms(d):
    return {k: (round(v * 1e3, 4) if isinstance(v, float) and k not in ("n", "cv")
                else (round(v, 4) if isinstance(v, float) else v))
            for k, v in d.items()}


# ================================================================ inner
def inner_main(a):
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")  # before vllm import
    import torch
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind
    from transformers import AutoTokenizer

    batches = [int(x) for x in a.bs.split(",")]
    Bmax = max(batches)
    mon = GpuMonitor().start()
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)

    # max_tokens must never be reached (a finished request leaves the batch
    # mid-window). Request 0 decodes during the other requests' prefill chunks:
    # bound prefill steps by ceil(Bmax*ctx/mnbt)+Bmax; +160 covers the warm ramp.
    mnbt = 8192   # pinned so prefill chunking (and TTFT) is comparable across ctx
    est_prefill = -(-Bmax * a.ctx // mnbt) + Bmax
    n_out = a.reps * a.steps + est_prefill + 160
    max_len = min(a.ctx + n_out + 8, model_max_len(a.model))
    ctx_eff = max_len - n_out - 8
    if ctx_eff != a.ctx:
        print(f"[e2e] ctx {a.ctx} -> {ctx_eff} (model max hit)", flush=True)

    t0 = time.perf_counter()
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, enforce_eager=False,
              disable_custom_all_reduce=(a.tp > 1), trust_remote_code=True,
              max_model_len=max_len, max_num_seqs=Bmax,
              max_num_batched_tokens=min(mnbt, max_len), block_size=16,
              gpu_memory_utilization=a.gpu_util, enable_prefix_caching=False,
              disable_log_stats=True, seed=0, attention_backend=a.backend,
              attention_config=({"flash_attn_version": a.fa_version}
                                if a.fa_version else None))
    load_s = time.perf_counter() - t0
    engine = llm.llm_engine

    # ---- backend proof: what actually ran, not what we asked for
    proof = {"requested": a.backend}
    with contextlib.suppress(Exception):
        from vllm.v1.attention.backends.fa_utils import get_flash_attn_version
        proof["fa_version"] = get_flash_attn_version(head_size=128)
    for path in ("attention_config.backend", "attention_config.flash_attn_version",
                 "cache_config.block_size", "cache_config.num_gpu_blocks",
                 "cache_config.kv_cache_size_tokens",
                 "cache_config.kv_cache_max_concurrency",
                 "compilation_config.cudagraph_mode",
                 "scheduler_config.max_num_batched_tokens"):
        obj = engine.vllm_config
        with contextlib.suppress(Exception):
            for p in path.split("."):
                obj = getattr(obj, p)
            proof[path] = str(obj)
    kv_tokens = None
    with contextlib.suppress(Exception):
        kv_tokens = int(proof["cache_config.kv_cache_size_tokens"])
    if not kv_tokens:
        with contextlib.suppress(Exception):
            kv_tokens = (int(proof["cache_config.num_gpu_blocks"]) * 16)
    proof["kv_capacity_tokens"] = kv_tokens

    sp = SamplingParams(temperature=0.0, max_tokens=n_out, ignore_eos=True,
                        detokenize=False, output_kind=RequestOutputKind.DELTA)
    static = mon.static_info()

    def drain_abort(rids):
        engine.abort_request(rids)
        while engine.has_unfinished_requests():
            engine.step()

    def prefill(rids, prompts, params):
        """Submit and step until every request produced its first token.
        Returns (per-request TTFT list, wall)."""
        t_sub = time.perf_counter()
        for rid, ids in zip(rids, prompts):
            engine.add_request(rid, TokensPrompt(prompt_token_ids=ids), params)
        first = {}
        while len(first) < len(rids):
            outs = engine.step()
            t1 = time.perf_counter()
            for o in outs:
                if len(o.outputs[0].token_ids) and o.request_id not in first:
                    first[o.request_id] = t1
        return [first[r] - t_sub for r in rids], time.perf_counter() - t_sub

    os.makedirs(a.out_dir, exist_ok=True)
    for B in batches:
        cell = os.path.join(a.out_dir, f"ctx{a.ctx}_bs{B}.json")
        need = B * (ctx_eff + n_out)
        _m = 1.0 if a.arm == "locks-mem" else 0.98  # mem pool is demand-planned (+1%+64)
        if kv_tokens and need > kv_tokens * _m:
            json.dump(dict(skipped="kv_capacity", need_tokens=need,
                           kv_capacity_tokens=kv_tokens),
                      open(cell + ".SKIP", "w"))
            print(f"[e2e] SKIP b={B}: need {need} tok > kv cap {kv_tokens}", flush=True)
            continue

        # ---- warm: ONE prefill (JIT prefill path, autotune), then clock-ramp
        # decode on the live batch until the SM clock is steady. No re-prefill.
        warm = build_prompts(tok, ctx_eff, B, 999)
        wrids = [f"w{j}" for j in range(B)]
        prefill(wrids, warm, sp)
        wstat = mon.wait_steady(lambda: [engine.step() for _ in range(8)])
        drain_abort(wrids)
        torch.cuda.reset_peak_memory_stats()

        # ---- measure: prefill (TTFT), then reps x steps decode windows
        # TTFT SAMPLE COUNT (fixed 2026-07-22). Until now this was ONE prefill
        # per cell, so every ttft_ms in every result carried n=1, sd=0. That is
        # fine for the DECODE metric (re-prefilling adds nothing to ITL and
        # costs minutes at long ctx) but it means TTFT had no dispersion and no
        # bracket, and a cross-arm TTFT delta could not be told apart from
        # clock-ramp drift: the measured warmup traces show dense arms starting
        # at 1395..1590 MHz and ramping while a second-run arm starts pinned at
        # 1770..1785. A 7% TTFT claim on n=1 is not admissible.
        # --ttft-reps N (default 1) repeats the measurement prefill N times,
        # aborting between them, and keeps every sample. Default 1 keeps every
        # existing cell and every in-flight run BIT-IDENTICAL in behaviour;
        # only an explicit N>1 costs extra prefills. Cost is N x prefill_s, so
        # use N>=3 at short ctx freely and budget it deliberately at >=512K
        # (a 1M prefill is about 12 minutes).
        prompts = build_prompts(tok, ctx_eff, B, a.seed)
        ttft_extra = []
        for k in range(max(0, int(getattr(a, "ttft_reps", 1)) - 1)):
            xrids = [f"t{k}_{j}" for j in range(B)]
            xt, _ = prefill(xrids, prompts, sp)
            ttft_extra += xt
            drain_abort(xrids)
            torch.cuda.reset_peak_memory_stats()
        rids = [f"m{j}" for j in range(B)]
        t_cell0 = time.perf_counter()
        ttft, prefill_s = prefill(rids, prompts, sp)
        # the decode windows below run on THIS batch; the extra samples are
        # TTFT-only and are reported alongside, never mixed into prefill_s.
        ttft = ttft + ttft_extra
        # MEMORY SPLIT (2026-07-19): peak_alloc_gib mixes the PREFILL transient
        # (locks-mem's K+V prefill lease, dense's prefill activations) with the
        # decode-time resident set. A serving memory claim is about the latter,
        # so record both halves. peak_alloc_gib below is the max of the two,
        # i.e. BIT-IDENTICAL to the pre-split single-peak reading.
        peak_pf_a = torch.cuda.max_memory_allocated()
        peak_pf_r = torch.cuda.max_memory_reserved()
        alloc_post_pf = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        windows = []
        for r in range(a.reps):
            step_dt, step_tok = [], []
            tw0 = time.perf_counter()
            for _ in range(a.steps):
                s0 = time.perf_counter()
                outs = engine.step()
                s1 = time.perf_counter()
                step_dt.append(s1 - s0)
                step_tok.append(sum(len(o.outputs[0].token_ids) for o in outs))
            tel = mon.window(tw0, time.perf_counter())
            windows.append(dict(itl_s=step_dt, lockstep_ok=all(t == B for t in step_tok),
                                step_tok_min=min(step_tok), telemetry=tel))
        peak_dec_a = torch.cuda.max_memory_allocated()
        peak_dec_r = torch.cuda.max_memory_reserved()
        alloc_dec_end = torch.cuda.memory_allocated()
        drain_abort(rids)
        cell_s = time.perf_counter() - t_cell0

        clean = [w for w in windows if w["lockstep_ok"]
                 and w["telemetry"].get("n", 0) > 0
                 and not w["telemetry"].get("throttled_bad", False)]
        if not clean:
            # NEVER publish dirty windows: refuse the cell, keep forensics
            json.dump(dict(refused="no_clean_windows", arm=a.arm, ctx_req=a.ctx,
                           batch=B,
                           bad_lockstep=sum(1 for w in windows if not w["lockstep_ok"]),
                           telemetry=[w["telemetry"] for w in windows]),
                      open(cell + ".DIRTY", "w"), indent=1, default=str)
            print(f"[e2e] REFUSED ctx{ctx_eff} b{B}: 0/{a.reps} clean windows "
                  f"(see {cell}.DIRTY)", flush=True)
            continue
        use = clean
        itl = [x for w in use for x in w["itl_s"]]
        mean_step = st.mean(itl)
        row = dict(
            schema="efficiency/e2e/2",
            arm=a.arm, model=a.model, backend=a.backend, tp=a.tp,
            ctx_req=a.ctx, ctx=ctx_eff, batch=B, n_out=n_out,
            steps_per_window=a.steps, windows=a.reps, windows_clean=len(clean),
            bad_lockstep=sum(1 for w in windows if not w["lockstep_ok"]),
            bad_throttle=sum(1 for w in windows if w["telemetry"].get("throttled_bad")),
            step_tok_min=min(w["step_tok_min"] for w in windows),
            ttft_ms=ms(summarize(ttft)), itl_ms=ms(summarize(itl)),
            tpot_ms=round(mean_step * 1e3, 4),
            decode_tput_tok_s=round(B / mean_step, 2),
            prefill_s=round(prefill_s, 2),
            prefill_tput_tok_s=round(B * ctx_eff / prefill_s, 1),
            peak_alloc_gib=round(max(peak_pf_a, peak_dec_a) / 2**30, 3),
            peak_reserved_gib=round(max(peak_pf_r, peak_dec_r) / 2**30, 3),
            peak_alloc_prefill_gib=round(peak_pf_a / 2**30, 3),
            peak_alloc_decode_gib=round(peak_dec_a / 2**30, 3),
            alloc_post_prefill_gib=round(alloc_post_pf / 2**30, 3),
            alloc_decode_end_gib=round(alloc_dec_end / 2**30, 3),
            engine_load_s=round(load_s, 1), cell_s=round(cell_s, 1),
            gpu_util=a.gpu_util, seed=a.seed, warm=wstat,
            backend_proof=proof, gpu=static, host=os.uname().nodename,
            t_wall_utc=time.time(),
            telemetry=[w["telemetry"] for w in windows],
            raw=dict(ttft_s=ttft, itl_s=itl),
        )
        if a.tp > 1:
            row["tp_scope_note"] = ("telemetry and peak memory cover the "
                                    "driver GPU/process only")
        json.dump(row, open(cell, "w"), indent=1, default=str)
        print(f"[e2e] {a.arm} tp{a.tp} ctx{ctx_eff} b{B}: "
              f"ITL p50 {row['itl_ms']['median']}ms mean {row['itl_ms']['mean']}ms "
              f"| TTFT {row['ttft_ms'].get('median')}ms | {row['decode_tput_tok_s']} tok/s "
              f"| clean {len(clean)}/{a.reps} | load {row['engine_load_s']}s "
              f"cell {row['cell_s']}s", flush=True)
    mon.stop()
    print("E2E_INNER_OK", flush=True)


# ================================================================ outer
MANIFEST = """# results/e2e -- end-to-end decode latency cells

One JSON per cell:  results/e2e/tp<TP>/<arm>/ctx<CTX>_bs<BS>.json
  arm: dense-fa3 | dense-fi | locks | locks-r4 | locks-r2   (locks = rank 8)

Producer: benchmarks/efficiency/e2e.py (schema efficiency/e2e/2; window reps).
Profiles: benchmarks/efficiency/profiler.py -> results/nsys/.

Every JSON is self-describing: backend_proof (the engine's actual attention
class -- the only proof of which kernel ran), gpu (device/clocks/power limit),
host, seeds, window cleanliness. Hardware identity lives INSIDE the JSON,
never in the path. Cells from different hosts/sessions must never be compared
as an A/B (matched pairs: same GPU, same session, arms sequential).
LOCKS cells exist only if the plugin announced itself ("[locks] ACTIVE");
quarantined cells carry .NOSENTINEL and must not be plotted.
Headline metrics: itl_ms (the TPOT instrument), ttft_ms, windows_clean.
"""


def outer_main(a):
    ctxs = parse_ctx(a.ctx)
    ad = arm_dir(a.arm, a.rank)
    outroot = os.path.join(ROOT, a.out)
    os.makedirs(outroot, exist_ok=True)
    mpath = os.path.join(outroot, "MANIFEST.md")
    if not os.path.exists(mpath):
        open(mpath, "w").write(MANIFEST)

    done = []
    nbs = len(a.bs.split(","))
    for C in ctxs:
        cdir = os.path.join(outroot, f"tp{a.tp}", ad)
        cells = {B: os.path.join(cdir, f"ctx{C}_bs{B}.json")
                 for B in (int(x) for x in a.bs.split(","))}
        if all(os.path.exists(p) or os.path.exists(p + ".SKIP")
               for p in cells.values()):
            print(f"[skip] {ad} tp{a.tp} ctx{C} (cells/markers exist)")
            continue
        before = {B: (os.path.getmtime(p) if os.path.exists(p) else None)
                  for B, p in cells.items()}
        be, fav, env, util = arm_setup(a.arm, C, a.rank, a.tp, f"e2e_tp{a.tp}", a.gpu,
                                       a.budget_tokens)
        if a.gpu_util:            # explicit override, for utilization A/Bs only
            util = a.gpu_util
        env |= dict(kv.split("=", 1) for kv in a.env)
        argv = ["python", "benchmarks/efficiency/e2e.py", "--inner",
                "--arm", a.arm, "--model", a.model, "--backend", be,
                "--fa-version", str(fav), "--ctx", str(C), "--bs", a.bs,
                "--tp", str(a.tp), "--steps", str(a.steps), "--reps", str(a.reps),
                "--ttft-reps", str(getattr(a, "ttft_reps", 1)),
                "--gpu-util", str(util), "--seed", str(a.seed), "--out-dir", cdir]
        log = os.path.join(outroot, "logs", f"{ad}_tp{a.tp}_ctx{C}.log")
        print(f"=== e2e {ad} tp{a.tp} ctx{C} ===", flush=True)
        rc = run_in_container(argv, env, a.gpu, log, cell_timeout(C) * nbs,
                              a.pin, bare=a.bare)
        # only cells THIS run wrote are judged (or quarantined) by THIS run
        fresh = {B: p for B, p in cells.items()
                 if os.path.exists(p) and os.path.getmtime(p) != before[B]}
        ltxt = open(log, errors="replace").read()
        ok = rc == 0 and sentinel_ok(a.arm, log, env) and "E2E_INNER_OK" in ltxt
        if not ok:
            for p in fresh.values():
                os.rename(p, p + (".NOSENTINEL" if rc == 0 else ".FAILED"))
            print(f"  FAIL rc={rc} sentinel={sentinel_ok(a.arm, log, env)} -- see {log}",
                  flush=True)
            print("".join(ltxt.splitlines(keepends=True)[-5:]), flush=True)
            continue
        for B, p in fresh.items():
            try:
                r = json.load(open(p))
                done.append((C, B, r["itl_ms"]["mean"]))
                print(f"  ctx{C} bs{B}: ITL mean {r['itl_ms']['mean']}ms "
                      f"p50 {r['itl_ms']['median']}ms", flush=True)
            except (json.JSONDecodeError, KeyError) as e:
                print(f"  unreadable cell {p}: {e}", flush=True)
    if done:
        print(f"\n[e2e] {ad} tp{a.tp} ladder (ITL mean ms): "
              + "  ".join(f"{C//1024}K/b{B}={v}" for C, B, v in done), flush=True)
    print(f"E2E_{ad.upper()}_DONE")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["dense-fa3", "dense-fi", "locks", "locks-mem"])
    ap.add_argument("--gpu", default="0", help="GPU index (or comma list for TP)")
    ap.add_argument("--ctx", default=LADDER_DEFAULT)
    ap.add_argument("--bs", default="1", help="comma list; one engine per ctx serves all")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--rank", type=int, default=8, choices=[2, 4, 8])
    ap.add_argument("--reps", type=int, default=3, help="decode windows per cell")
    ap.add_argument("--ttft-reps", type=int, default=1,
                    help="measurement prefills per cell (TTFT samples). Default 1 "
                         "= historical behaviour, bit-identical. N>1 costs N x "
                         "prefill_s and is what makes a TTFT delta admissible.")
    ap.add_argument("--steps", type=int, default=64, help="decode steps per window")
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/e2e")
    ap.add_argument("--pin", default=None, help="taskset core range, e.g. 36-49")
    ap.add_argument("--budget-tokens", type=int, default=2048,
                    help="selection budget per (layer,kv-head) unit; deployed=2048. Non-default cells MUST use a non-canonical --out")
    ap.add_argument("--env", action="append", default=[], metavar="K=V",
                    help="extra env for the engine process (repeatable). For "
                    "A/B arms (kill switches, dump knobs); pair cells should "
                    "also set --out to a pair-specific root, never the "
                    "canonical honeycomb")
    ap.add_argument("--bare", action="store_true",
                    help="no container: run the inner directly in the "
                    "caller's env (GH200 venv boxes; source env.sh first)")
    # inner-only (set by the outer; not for humans)
    ap.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--backend", help=argparse.SUPPRESS)
    ap.add_argument("--fa-version", type=int, default=0, help=argparse.SUPPRESS)
    # outer: unset -> arm_setup decides (the deployed rule). Set -> forces the
    # value, for utilization A/Bs. inner: always receives an explicit value.
    ap.add_argument("--gpu-util", type=float, default=None,
                    help="override the arm's gpu_util (A/B use only)")
    ap.add_argument("--out-dir", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.inner:
        a.ctx = int(a.ctx)
        a.gpu_util = a.gpu_util or 0.90   # outer always passes one; direct runs default
        inner_main(a)
    else:
        if not a.arm:
            ap.error("--arm is required")
        outer_main(a)


if __name__ == "__main__":
    main()
