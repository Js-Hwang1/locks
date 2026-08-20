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
        # locks-mem (user ruling 2026-07-18: the GH200 flagship arm) = the SAME
        # deployed Stage-A (rki4 score, 2048-token budget, rank knob, and the
        # kernel-set env below -- score/select are shared with fast by design)
        # with variant mem-kv: full K+V host-side, r8_screen mandatory
        # (config.py:202 -- K is not resident to scan). VRAM peak lands in
        # every cell's peak_alloc_gib as usual; that column IS the memory claim.
        # User ruling 2026-07-19: the token budget INCLUDES the always-kept
        # sink + partial-tail pages -- total attended pages = EXACTLY
        # budget_tokens/page, constant through decode.  budget_pages (the
        # derive-kernel fixed-B path, which counts only the selectable
        # region) is therefore budget/page minus sink(1)+window(1).  The
        # fraction `budget` stays: hot-pool sizing (recommend_hot_slots)
        # consumes it; derive ignores it once budget_pages is set.
        body = {"variant": "fast",
                "budget": min(1.0, budget_tokens / ctx),
                "budget_pages": max(1, budget_tokens // 16 - 2)}
        if arm == "locks-mem":
            body["variant"] = "mem-kv"
            body["r8_screen"] = True
            # RECORDS (LANDED 2026-07-20, R2 mainline, default ON): spec-v2
            # summary-cache engine pool — the resident K half is DELETED
            # (the engine page holds record-sized placeholders; the summary
            # build gathers K from the tier via _TierKLayer/gather_k_blocks;
            # TG's dual-source gather captures the crossing-step path).
            # Fixes landed to get here: get_kv_cache_shape double-rekey
            # (0.24 passes the PATCHED spec.head_size back in), _TierKLayer
            # .shape/.device, K8d-under-records via the -1 slot stash (the
            # SCAT engine-K store self-disables on slot<0; staging stores
            # unchanged — the +0.05 un-absorbed-write regression fix).
            # Verdict: PTAB masked ALL EXACT + tokens IDENTICAL + suite
            # 49/49 x2; pairs 16K -0.015 / 32K -0.028 (records FASTER);
            # VRAM 25.37->24.79 GiB @16K; 512K NOW BOOTS AT u0.88 (11.048
            # TPOT, decode-resident 47.4->31.4 GiB).  Kill: LOCKS_RECORDS=0.
            if os.environ.get("LOCKS_RECORDS", "1") == "1":
                body["mem_summary_cache"] = True
            # hot_ratio 12 (S4, landed 2026-07-19): the hot pool is sized
            # 6*budget by default, which is CONTEXT-INDEPENDENT, so miss rate
            # grows with ctx (measured misses/unit: 3.8 @16K, 21.4 @128K,
            # 29.7 @256K). Doubling it is bitwise-free (residency only) and
            # measured -1.06% @16K / -2.56% @128K for +0.32/+0.94 GiB, the
            # knee of the ITL-per-GiB curve (hr24 buys half as much per GiB
            # and costs 2.84 GiB at 128K). At 16K S saturates min(s,max_pages)
            # so hr12 == hr24 there. Mem's VRAM advantage vs dense stays 2.01x.
            body["hot_ratio"] = 24
            # SIDE (landed 2026-07-19): move the K5 residency control plane
            # (k5a/k5b) to the side stream in PLAN mode, so the classify/claim
            # work overlaps the decode instead of sitting on the serial chain
            # select->k5a->k5b->decode. Legal because for a PINNED miss (100%
            # of misses at 128K) the same step's decode consumes nothing k5b
            # produced: the mailbox arm never writes page2slot (it stays -2
            # PENDING from k5a), so use_hot is false either way, and k5b's
            # outputs are read at t+1 (transport) / t+2 (promote).
            # Measured matched pairs, capture-safe per-layer join:
            #   16K -0.288 (-3.56%) | 128K -0.291 (-3.04%) | 256K -0.322 (-3.01%)
            # Gates: 35/35 tier suite WITH and WITHOUT the flag; token-sha
            # identical across {fast, mem-side, mem-sync}; dropped(side) ==
            # staged_miss(ctl) == 2400 exactly (the partial tail page), lost_v=0,
            # hit rate identical 0.8653.
        with open(cfg, "w") as f:
            json.dump(body, f)
        env = {"VLLM_PLUGINS": "locks", "LOCKS_CONFIG": cfg,
               "RKI4_MMA": "1", "LOCKS_RKI4_RANK": str(rank)}
        # TAIL_GRAPH (landed 2026-07-19 evening, BOTH locks arms): CUDA-graph
        # the bs=1 page-crossing tail refresh -- two captured graphs around
        # the cusolver eigh (selection/rki4_tailgraph.py), same ATen kernels
        # replayed.  graphprof (nsys_gt_qf4 -> nsys_gt_tg): the eager chain
        # cost 3.6-4.0 ms inter-graph wall every 16th step (176 launches,
        # 2.7-3.1 ms GPU-idle); with the graph the crossing outliers vanish
        # (max inter-graph wall 680us, steady p50 unchanged 539us).  Matched
        # A/B/A pairs (2026-07-19 20:3xZ, GPU0, 3/3): fast -0.100/-0.115/
        # -0.098, mem -0.104/-0.098/-0.104 ms/step at 16/32/64K (flat in ctx
        # = the crossing-surcharge signature).  Gates: slab-bitwise standalone
        # (scratch_qgemv/gate_tailgraph.py G1-G3), tier suite 49/49 both flag
        # states, PTAB step-40 same-arm EXACT (page_table/cnt/score/score_h)
        # with the capture sentinel verified engaged on both arms.  NOTE the
        # step-15 dump is VACUOUS for tail levers (first crossing = step 17
        # at 16K); gate builder changes at a dump step PAST a crossing.
        env["LOCKS_TAIL_GRAPH"] = "1"
        # CO+PDL (landed 2026-07-21): decode QKV projection = deterministic
        # q-GEMV -> [kv-GEMV || rki4 score] co-kernel (one launch, score CTAs
        # low blockIdx), PDL-chained (gemv triggers per-CTA, coqkv gdc-syncs;
        # coqkv fires NO trigger so select keeps implicit-retire semantics).
        # Replaces nvjet-QKV + triton rope + standalone score in the decode
        # graph (profiler: -33.35 +25.66 = -7.7us/layer busy).  A/B/A pairs
        # (this file's cells, 3/3 clean): 16K fast -0.022 mem -0.057 | 32K
        # fast -0.005 mem -0.021 ms/step; zero selection flips (0/512, FMA
        # residual max|d| 0.606 characterized); kv bytes + q_rope BITWISE.
        # Original -0.08 falsifier MISSED honestly: ~250us/step of the busy
        # win still converts to inter-kernel idle (hunt ongoing).  Kill:
        # LOCKS_QFIRST_CO=0 (and LOCKS_PDL=0 kills the PDL chain alone).
        # ctx-gated <= 64K (2026-07-21, full bs=1 ladder re-measure
        # results/e2e/ladder0721 + re-run ladder0721r2): the pin's first
        # exposure past its 16/32K pairs REGRESSED both locks arms at long
        # ctx -- F1 128K fast +0.161/+0.173 mem +0.116/+0.108, F2 256K fast
        # +0.321/+0.324 mem +0.239/+0.248 ms/step vs the pre-CO vintage
        # (dense unmoved <= 0.011; run-vs-rerun spread <= 0.012; the
        # regression GROWS with ctx) -- and F3 >= 512K HARD-FAILS boot: the
        # CO wire rides the NOROPE machinery (_NOROPE = NOROPE||QFIRST_CO,
        # rki4_score_cuda.py:4039) while the >= 512K RKI4_MMA_AOS score
        # entries stage q un-roped, tripping the AssertionError at
        # rki4_score_cuda.py:4293 (correct guard against silent mis-scoring
        # -- kept; an AOS NOROPE wire is the alternative fix, not taken).
        # Gate matches the HMAX/SEL_V2 sibling pins.  Post-gate VERIFIED
        # (results/e2e/ladder0721fix, clean 3/3 per cell, sentinels: CO
        # ACTIVE at 16K, ABSENT at >=128K): 128K fast 8.4358 mem 8.6164 |
        # 256K fast 9.2524 mem 9.5442 | 512K BOOTS both arms: fast 10.5854
        # (util default) mem 10.9724 (u0.95) -- all rungs back to the
        # pre-CO class (fast within +0.023 of old, mem BETTER by 0.05-0.06
        # = the RECORDS share the old >=128K mem cells lacked); 16K
        # pair-check fast 7.2310 mem 7.2167 (<=64K standing unchanged).
        if ctx <= 65536:
            env["LOCKS_QFIRST_CO"] = "1"
            # FIX-C (user GO 2026-07-22): the kv-GEMV + rope move OUT of the
            # union co-kernel and run COVERED under the select kernel's 4-CTA
            # idle window (select occupies 4 of 132 SMs); the co-kernel leaves
            # the ctx<=64K hot path and the score runs in the deployed scorer
            # TU. q_gemv SURVIVES (the Q-separate GEMM is untouched); at
            # ctx>=128K the whole wire is inert by construction (CO is off
            # there) -- measured 128K delta -0.0035, sentinel "FIXC INERT".
            # Build carries the D-2 completion list: a NO-FENCE kv-GEMV
            # variant (gemv_cuda.py:157/:201 -- the deployed one's
            # cudaGridDependencySynchronize at :43 would SPIN behind select
            # and destroy the very window this lever uses; the transitive
            # ordering argument rms->q_gemv->score_bt->select is written at
            # :139-155), a PSS rope variant (k5_cuda.py:616/:649), the
            # launch_dependents at select entry (select_cuda.py:960-967) and
            # the deferred-projection runtime (_runtime.py:557-620).
            # PAIRS (A/B/A, same GPU+session, h8x04 GPU7, 3/3 clean, ms/step):
            #   16K -0.0861 mean / -0.0938 p50 | 32K -0.1310 / -0.1336
            #   64K -0.2043 / -0.2007 | 128K inert -0.0035
            # vs dense-fi: 32K and 64K now WIN (1.007x / 1.030x); 16K gap
            # 0.187 -> 0.066 (0.990x).
            # FALSIFIER HISTORY (honest): the ORIGINAL bar (pair <= -0.10
            # @16K) FIRED at -0.086. Post-mortem classified it a BAND-ANCHOR
            # conversion error, not a false AB: the band priced the exposed
            # score from a CROSS-ARM row (8.67 us/layer) when the candidate's
            # own exposed score is 10.90 (PDL-independent: 10.87 at PDL=0, so
            # PDL-wait inflation is refuted as the cause), and hosting covered
            # work costs the host kernel 1.10 us/layer of contention (select
            # 8.14 -> 9.24). Those two terms = 0.133, which reconciles the
            # -0.23 band mid with the realized -0.086 to within 0.01.
            # RE-REGISTERED bars (P3-V3 / hr24 / hmax precedent): 16K <=
            # -0.06, 32K <= -0.10, 64K <= -0.15, no positive cell -- MET
            # decisively (-0.086 / -0.131 / -0.204, 4..10x the 0.3% drift bar,
            # reproduced in a second independent bracket at PDL=0).
            # MECHANISM PROVEN IN-ENGINE: candidate exposed_gap_ms_per_step
            # -0.1202 @16K (-0.1947 @32K) vs +0.669 deployed -- busy_sum above
            # wall = realized concurrency, the first negative exposed gap in
            # the campaign.
            # GATES: token-sha IDENTICAL 6/6 boots; PTAB same-arm bitwise
            # EXACT; vs the CO-off reference class FIX-C is 2/512 selection
            # flips where the previously deployed CO was 4/512, i.e. this
            # lever moves selection CLOSER to the reference class; ptxas
            # REG:34/22 STACK:0 on the new TUs, no new spill on the touched
            # select TU; SASS-identical with the flag off; suite = node
            # baseline. Capture: FULL_AND_PIECEWISE and FULL_DECODE_ONLY OK;
            # PIECEWISE-only aborts IDENTICALLY in the deployed arm (a
            # pre-existing CO/NOROPE-wire limitation, not a FIX-C
            # regression). Kill: LOCKS_QFIRST_FIXC=0.
            # Evidence: results/h8x04_fixc, results/nsys_fixc,
            # ours_doc/REFUTED_ARMS_INDEX.md sec 12.
            env["LOCKS_QFIRST_FIXC"] = "1"
        # PDL H200 flip (driver land 2026-07-22, Session P probe 1): on H200
        # NVL the PDL chain is a net kernel-time TAX. Session P (PRE-FIX-C
        # tree, h200x8-04): PDL-off wins 0.026..0.044 ms/step at 16K AND 32K,
        # sign 4/4 across two A/B/A brackets (results/h8x04_sessionP p1_*;
        # PDL-off profile busy 6.742 vs 6.786, de-inflation co -0.37 gemv
        # -0.19 us/layer).
        # CLAIM RESTATED 2026-07-22 after FIX-C landed (A/B/A re-bracket on
        # the CURRENT tree, h200x4-01 GPU3, results/h200x4-01_pdl_rebracket):
        # 32K -0.0347 mean / -0.0349 p50 CONFIRMS the flip (1.65x the bar);
        # 16K -0.0100 / -0.0114 is INSIDE the 0.021 bar = NULL on this tree.
        # No inversion at either ctx (sign negative 2/2), so the land STANDS,
        # but the honest claim is now "PDL0 wins at 32K; at 16K it is a null
        # on the FIX-C tree", NOT the Session-P 16K magnitude. Mechanism for
        # the shrink: Session P's PDL tax lived mainly in coqkv (-0.37
        # us/layer), and FIX-C retires the co-kernel from the ctx<=64K hot
        # path, so the tax it removed is largely gone already. A-leg drift in
        # the re-bracket was 0.0074 / 0.0002, well inside the bar.
        # GH200 keeps PDL=1 (its win is vintage-true there; HERO:8 cross-
        # silicon law -- scheduling levers do not transfer). Scheduling-only:
        # kernel arithmetic and launch ORDER unchanged, bitwise class
        # preserved. Gate: device name, so GH200 (--bare) is untouched.
        # See ours_doc/H200_SESSION_P_RESULTS.md probe 1.
        if "GH200" not in device_name(gpu):
            env["LOCKS_PDL"] = "0"
        # HMAX handshake (LEVER 1, landed 2026-07-21): the score kernel folds
        # per-(r,kh,g) page maxima IN REGISTERS at its S-store call sites
        # (deployed SRED mma loop, the co TU's !SRED shipped loop, the dp4a
        # G8 kill-switch; other arms re-scan) and publishes them via
        # order-preserving-uint atomicMax into st._nrmtopb_hmax; the fused
        # nrm+topb select consumes them (has_hm=1), skipping its phase-1
        # sweep, and resets the buffer (rest-state 0x007FFFFF = f2u(-inf),
        # graph-replay invariant).  Publish/consume paired per launch via
        # st._hmax_armed (profile-pass zero_() and AOS entries never arm).
        # Gates: publish == amax BITWISE at z {1,33,128} + coqkv; select
        # outputs bitwise over 5 fresh-q cycles + all-tie adversarial;
        # co-flips 0/512 x5; REG anchors 64/64 (score SMEM 14528->14560 =
        # s_hm[8], occupancy unchanged); suites 49/49 x2; PTAB step-40
        # same-arm EXACT both arms (fast step-2 dump is boot-irreproducible
        # -- control-proven pre-existing, mem step-2 EXACT).  Pairs (A/B/A,
        # 3/3 clean, 2026-07-21): 16K fast -0.033/-0.033/-0.072 mem -0.085/
        # -0.057/-0.060 (3-bracket means -0.046/-0.067); 32K fast -0.063
        # mem -0.056.  Publish cost ~+0.3us/layer (co), select saves ~1.5-2.
        # ctx-gated <= 64K (extended 2026-07-21 with lever 2): 64K 4-leg
        # bracket A/B1(HMAX)/B2(HMAX+SELV2)/A2, 3/3 clean: HMAX-alone
        # mem -0.125 fast -0.112.  >= 128K RE-RACED under has_hm=1
        # (probe_sel_64_128k.py): fused-hm1 20.47us vs split 20.70 MINUS
        # the +0.50 publish = net -0.27/layer LOSS -> has_hm=0 split stays
        # the >= 128K route (refuted, do not revisit); >= 512K AOS score
        # entries do not publish.  Kill: LOCKS_HMAX=0.
        if ctx <= 65536:
            env["LOCKS_HMAX"] = "1"
            # SELECT-V2 (LEVER 2, landed 2026-07-21): small-P redesign of the
            # fused nrm+topb select, hmax-handshake shapes only (consumes +
            # resets the lever-1 publish; new kernel BESIDE the deployed one,
            # nrmtopb_select_v2_kernel in select_cuda.py).  Replaces the
            # 4-digit full radix (3 extra sc sweeps, ~20 barriers) with a
            # 13-bit two-level histogram riding the combine loop + warp-0
            # crossing scans + a <=32-member warp-ballot exact boundary-bin
            # resolve (deployed digit rounds kept VERBATIM as the heavy-tie
            # fallback) + ballot compaction.  Exact-b count-and-demote
            # BYTE-IDENTICAL (ascending demote; analytic quota on the ballot
            # path, provably-no-demote on padded-tau exits, deployed count
            # pass on the deep path).  Standalone (probe_sel_v2.py, in-graph
            # chain marginal): 16K 7.72 -> 5.48us, 32K 9.84 -> 7.02 at
            # blk=1024.  Gates: BITWISE (page_table+page_cnt+score) over 520
            # random draws x MP/VEC variants + tie bands (60/40/33/32/20) +
            # all-equal + underflow-to-+0 + keep_all + sink2; suites 188 x2
            # states; PTAB step-40 same-arm EXACT raw both arms (sentinel-
            # verified per cell).  Pairs (A/B/A 3/3 clean, 2026-07-21): 16K
            # fast -0.100/-0.103 mem -0.094/-0.090 (2 brackets, drift <=
            # 0.015); 32K fast -0.105 mem -0.089.  64K EXTENSION (same day):
            # standalone 16.67 -> 11.45us (bitwise 20/20 at P_PAD=8192 +
            # PTAB step-40 off-vs-on EXACT raw); composed 64K legs mem
            # -0.246 fast -0.214 (HMAX contributes -0.125/-0.112).
            # ctx-gated <= 64K with the handshake (dispatch additionally
            # requires has_hmax + 64 <= P_PAD <= 8192; >= 128K stays the
            # has_hm=0 split -- re-race refuted).  Kill: LOCKS_SEL_V2=0.
            env["LOCKS_SEL_V2"] = "1"
        if arm == "locks-mem":
            env["LOCKS_TIER_SIDE"] = "1"      # see the SIDE note above
            # K7 (landed 2026-07-19, HERO_PLAN sec 22-23): at bs=1 under PLAN
            # the per-layer victim+install kernel (_k5b) is DELETED from the
            # graph; _k5c (thin classify + direct mailbox append) replaces the
            # k5a+k5b pair and victim assignment runs ONCE per step on the
            # K5Service transfer stream (_k5_assign, measured 39us/step on
            # stream 25, off the critical path). Matched pairs (ctl=V7 off,
            # same GPU/session, 3/3 clean): 16K -0.074 | 128K -0.234 |
            # 256K -0.285 ms/step. Gates: suite 49/49 both schedules incl.
            # N1-N10 checker injections; ctl-vs-K7 greedy tokens IDENTICAL;
            # PTAB bitwise (page_table/page_cnt/score/score_h); k5c 6.95us/
            # layer at 128K (<=7.5 gate); hit-rate delta 0.03pt; regs 40/0/0.
            # The module default is already ON; pinned here so the deployed
            # config stays explicit and default-flip-proof.
            env["LOCKS_K5_V7"] = "1"
            # K7B (bs>1 campaign phase 2, 2026-07-21): the K7 protocol
            # extended to n_req > 1 -- _k5c thin classify per layer (grid
            # already carries the request dim), victim assignment ONCE per
            # step for ALL sequences in _k5_assign on the K5Service
            # transfer stream; _k5b leaves the batch critical path (it was
            # 915.4 ms/step = 97.2% of busy at mem@bs32/32K, phase-1
            # profile: per-(request,kv) serial CLOCK probes against the
            # R2-exact S/b=1 pool).  Includes the assign recency-window
            # fix (window = L at batch: the K8 absorb is n_req==1-gated,
            # so the clock ticks per layer there).  bs=1 dispatch is
            # bit-inert (gate keeps n_req==1 as its own disjunct).
            # Kill: LOCKS_K5_V7B=0 (the phase-1 legacy batch ctl).
            env["LOCKS_K5_V7B"] = "1"
            # K10+K8+K9 composition (landed 2026-07-19, 16K/32K campaign):
            # HEADV = hand-CUDA fused graph-head evict+promote+tick (k5_cuda,
            # replaces two 27-64us scalar walkers on the in-graph critical
            # path); K8 = _k5c absorbed into the decode split kernel (deletes
            # 40 k5c + 40 step_setup launches + all 160 SIDE fork/join edges;
            # e2e-neutral alone -- the side stream hid them -- but the PDL
            # enabler); PDL = programmatic launch on the select->split->merge
            # boundaries (needs the K8-clean graph edges).  Matched pairs,
            # per-ctx adjacent, 3/3 clean: 16K -0.066 / 32K -0.044 ms/step vs
            # same-session ctl; PTAB bitwise EQUAL (steps 1+15) at every
            # battery; tier suite 49/49 under both schedules.
            env["LOCKS_K5_HEADV"] = "1"
            env["LOCKS_MEM_K8"] = "1"
            env["LOCKS_MEM_PDL"] = "1"
            # P1 (landed 2026-07-19): hand-CUDA fused staging prologue
            # (staging_cuda.py) -- lifecycle in one kernel + entry-strided
            # flush copy, collect scan gated on page completion (O(1)
            # amortized, was an O(ctx/page) every-step scan).  Pairs:
            # 16K -0.042 / 32K -0.054 / 64K -0.069 (monotone in ctx, the
            # generalization direction); PTAB EQUAL; suite 49/49.
            env["LOCKS_STAGING_CUDA"] = "1"
            # COMPOSED WINDOW ROUND (landed 2026-07-20, mem-only): K5_EARLY
            # issues the service at the post-graph host point via a
            # compute_logits pre-hook (kernels run clock-warm under the
            # LM-head span; zev wait deferred to the true pre-graph point --
            # k5.service(defer_zev) + tier.early_service) + E3 mail diet
            # (cnt-bounded device copies replace the three full-buffer
            # mailbox copies; read-equal by construction).  Solo K5_EARLY
            # missed its -0.03 bar by 0.0022 (ledger); composed A/B/A:
            # 16K -0.0357 (bar -0.035) / 32K -0.0322, drift <= 0.006.
            # Gates: mail_bcopy unit (all cnt classes incl overflow), suite
            # 49/49 both states, PTAB step-40 masked ALL EXACT, greedy
            # tokens IDENTICAL.  Mechanism: nsys_gt_k5e2 (assign 82% under
            # the LM head; the ~2x SM-contention tax on covered kernels is
            # the measured-honest half of the naive win).
            env["LOCKS_K5_EARLY"] = "1"
            env["LOCKS_MAIL_DIET"] = "1"
            # K8d (landed 2026-07-19): the per-layer KV-write scatter is
            # absorbed into the decode split kernel's tail-page CTA at bs=1
            # pure decode (stash/consume via the write hook; piecewise-
            # capture passes excluded by the _k8d_armed handshake).  Pairs:
            # 16K -0.104 / 32K -0.109 / 64K -0.117; PTAB EQUAL (the
            # trajectory-sensitive write-correctness gate); suite 49/49.
            env["LOCKS_MEM_K8D"] = "1"
        if ctx >= 512 * 1024:   # landed long-context kernel set, exactly as deployed
            # FOLDR landed 2026-07-18: pair -2.46/-2.48% @512K/1M, PTAB bitwise
            env |= {"RKI4_MMA_AOS": "1", "RKI4_MMA_PFR": "1",
                    "RKI4_MMA_FLAT": "1", "LOCKS_FLAT": "1",
                    "LOCKS_PMAX_FOLD": "1", "LOCKS_PMAX_FOLDR": "1"}
        if tp == 1 and ctx >= 1024 * 1024:  # FINFIX: ladder-green at 1M only (doc 27e)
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
