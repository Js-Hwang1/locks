"""Stage A production kernel (v1, vLLM 0.24): exact page-mass scan + selection.

Implements `select_pages` from vllm/kernels/INTERFACE.md — the full exact-scan
v1 of the decode-time page selector, mode = topp + kvunion (fixed-b fallback).
Three Triton kernels, zero host syncs, all launch shapes static:

  1. `_page_mass_kernel` — KV-HEAD-GROUPED scoring. Grid
     (n_kv, cdiv(n_pages, PT)); each program loads a (kv-head, page) K tile
     ONCE from the paged cache and scores ALL G query heads of the GQA group
     against it with tl.dot (the /G traffic fix over sparse_attn.py, whose
     per-QUERY-head programs re-read K G times), software-pipelined over PT
     pages. Emits per-(kv, g, page) logsumexp masses fp32, with seq_len
     masking of the last partial page.
  2. `_rank_threshold_kernel` — per-(kv, g) selection on the mass rows.
     Grid (n_kv*G); in-register tl.sort + tl.cumsum implement
       - nucleus (mode=1): smallest page set whose coverage — including the
         always-attended sinks + recent-window mass — reaches topp_p
         (semantics identical to the `topp` branch of
         vllm/integration/dynkv_plugin.py);
       - fixed (mode=0): top-b, b = ceil(budget_b * n_selectable) (the
         `kvunion` branch of dynkv_plugin.py);
     realized as a value threshold tau = the k*-th largest entry (equivalent
     to the reference's sorted-prefix scatter for distinct values; float ties
     are measure-zero). Also emits the per-row page probabilities.
     [INTERFACE.md allows this step as torch ops; the fused kernels replace
      ~24 small CUDA kernels (~91 us) with 2 launches (~31 us).]
  3. `_union_pack_kernel` — per KV head: UNION across the G heads (D2
     resolution: per-KV-head union tables, all heads attend the union), adds
     sinks pages [0, n_sink_pages) + the last win_pages pages, computes the
     realized coverage per query head (certificate/telemetry), and packs the
     table by in-kernel cumsum compaction: page_table (n_kv, cap) int32
     ascending logical page indices with -1 pads (pad fill and compaction
     scatter write disjoint ranges — no intra-CTA ordering hazard),
     page_cnt (n_kv,) int32.

Cache layouts handled at the wrapper level:
  vLLM 0.24: (num_blocks, 2, page, n_kv, d)
  vLLM 0.11: (2, num_blocks, page, n_kv, d)
disambiguated by shape[0] == 2 (num_blocks is always >> 2). Addressing is
stride-based, so NHD/HND both work as long as the last dim is contiguous.
"""
from __future__ import annotations

import math
import os

import torch
import triton
import triton.language as tl

try:                                            # site copy: vllm.kernels.*
    from . import selection_state as _selstate
except ImportError:                             # imported as a flat module
    try:
        import selection_state as _selstate
    except ImportError:                         # stale site copy: no screen
        _selstate = None

try:                                            # hand-CUDA int4 rescore
    from . import i4cuda as _i4cuda
except ImportError:
    try:
        import i4cuda as _i4cuda
    except ImportError:                         # stale site copy
        _i4cuda = None


def _env(*names: str, default: str = "") -> str:
    """First non-empty of the given env vars. The KVCOMP_DYN_* names are
    canonical; the KVCOMP_* aliases survive bench_serve's per-config
    KVCOMP_DYN_* env scrub (integration stays untouched)."""
    for n in names:
        v = os.environ.get(n)
        if v:
            return v
    return default


# Stage-A screen (v2 batched path only). Default OFF: the full-scan path is
# byte-identical to the pre-screen kernels when SCREEN is unset.
SCREEN = _env("KVCOMP_DYN_SCREEN", "KVCOMP_SCREEN") not in ("", "0")
SCREEN_MULT = int(_env("KVCOMP_DYN_MULT", "KVCOMP_MULT", default="4"))
SCREEN_KBITS = int(_env("KVCOMP_DYN_KBITS", "KVCOMP_KBITS", default="4"))
# CERTIFIED envelope-pruned fixed-b selection (v2 batched, mode 0 only):
# screen -> exact bf16 rescore of the top-(mult*b) shortlist -> per-head
# certificate (b-th exact mass > best excluded bound) -> full-rescan
# fallback for uncertified (req, kv) groups. Selection PROVABLY equals the
# full scan on every input; the certificate is deterministic (admissible
# envelope bounds). ~0.5x the Stage-A time when the certificate rate is
# high. Takes precedence over SCREEN for mode 0.
CERT = _env("KVCOMP_DYN_CERT", "KVCOMP_CERT") not in ("", "0")
# CONSERVED-TOTAL reallocation (mode 0 + KVCOMP_DYN_BUDGET_ABS only):
# instead of a rigid b = ABS pages per (kv, query-head) row, spend the SAME
# total (ABS * n_kv * G picks per request per layer) by global greedy on
# per-head page probabilities — one shared threshold tau per request =
# the K_total-th largest prob across all rows jointly (App-A optimality:
# probs are per-head mass fractions, so greedy-by-prob maximizes summed
# coverage under a total-picks budget). Heads trade freely: sharp heads
# spend 1-2 pages, diffuse heads absorb the slack.
ABS_TRANSFER = _env("KVCOMP_DYN_ABS_TRANSFER",
                    "KVCOMP_ABS_TRANSFER") not in ("", "0")
BUDGET_ABS_ENV = int(_env("KVCOMP_DYN_BUDGET_ABS",
                          "KVCOMP_BUDGET_ABS", default="0"))
# SWAPPABLE GQA COMBINE (LSE-ANCHOR, scratch_lse_anchor). The batched Stage-A
# scan (_page_mass_kernel_b) is the EXPENSIVE, VERIFIED-EXACT part: it produces
# the true per-(kv, g, page) logsumexp masses S_g(p) = full q.K page log-mass
# (== FullKV attention page mass, gate: scratch_lse_anchor/verify_exact.py).
# The COMBINE is a cheap final step that folds the G per-head masses into ONE
# shared page score, broadcast to all G rows so the downstream per-head top-b
# picks a SINGLE shared set (the GQA union of identical rows == the set =>
# EXACTLY b selected, NO ~1.9x union overflow). Swap the combine by adding a
# branch to _combine_broadcast + a TABLE name here; the exact-mass scan never
# changes. Combines implemented: "nrm" (soft consensus, clsen; the current
# production candidate) and "groupmax" (max_g, reference). The settled GQA
# consensus (a minimax/weighted variant may win) plugs in as one function.
# Gated on TABLE in _COMBINE_TABLES (mode-0 fixed-b path). Backward compatible:
# any other TABLE -> byte-identical to the original union path.
_COMBINE_TABLES = ("nrm", "groupmax")
COMBINE = _env("KVCOMP_DYN_TABLE", default="")
COMBINE = COMBINE if COMBINE in _COMBINE_TABLES else ""

# PRODUCTION QUAD SIGNAL (scratch_amass_quad_anchor, signal-gap vs exact-LSE).
# When KVCOMP_DYN_SCORE=quad, the batched Stage-A per-(kv,g,page) masses are
# OVERWRITTEN (after the exact _page_mass_kernel_b scan) with the Gaussian-MGF
# quadratic page score, TERM-BY-TERM identical to dynkv_plugin.py's quad path
# (task #38 verified == amass-backend quad). Everything downstream (the nrm/
# groupmax _combine_broadcast, the abs top-b, the batched sparse decode) is
# UNCHANGED, so quad(+nrm) at a fixed abs budget is directly subtractable from
# the exact-LSE(+nrm) anchor at the same budget => the SIGNAL GAP.
#   pmass_quad(k,g,p) = q.mu_kp*scale
#                       + (scale^2/(2*page)) * sum_{r<rp} sigma2_kpr * (V_kpr.q_g)^2
# where (mu, V_r, sigma2 = ||c_r||^2) are the top-rank principal summary of the
# page's centered keys (int8 fake-quant iff KVCOMP_DYN_R8_INT8=1). The summary
# is query-INDEPENDENT and built ONCE per finalized (complete) page, cached per
# (layer, request); selectable pages [n_sink, n_sel_hi) are always complete
# (win_pages>=1), so the last partial/window page never needs a summary. Runs
# only OUTSIDE cuda graphs (torch eigh) => the quad sweep uses enforce_eager.
SCORE_MODE = _env("KVCOMP_DYN_SCORE", default="lse")
QUAD_RP = int(_env("KVCOMP_DYN_QUAD_RP", default="2"))
QUAD_R8_RANK = int(_env("KVCOMP_DYN_R8", "KVCOMP_R8", default="0"))
QUAD_INT8 = _env("KVCOMP_DYN_R8_INT8", "KVCOMP_R8_INT8") == "1"
QUAD_RANK = max(QUAD_RP, QUAD_R8_RANK)
_QUAD_CACHE: dict = {}     # (layer_key, sink_block) -> {n_built, mu, Vk, c}
_QUAD_ANNOUNCED = False

# PRODUCTION CLSE SIGNAL (clsen = CLSE + nrm; project-clse-signal). The HEADLINE
# AMASS reasoning signal: quad drops the per-key coords c and MISSES peaky
# single-key page mass (AIME@5% -22.5); CLSE keeps a rank-r' int4 per-key coord
# block + a residual-energy scalar and scores pages with the r'-projected
# logsumexp + isotropic residual, recovering that mass (AIME@5% -5.0). We REUSE
# the SIGNAL agent's VALIDATED reference verbatim (scratch_signal/amass_snap:
# QuadState + quad_build_refresh(coords="lse") + clse_score(combine="nrm"), gate
# scratch_signal/test_clse.py == torch_ref) so the score is byte-identical to
# the validated CLSE. The amass clse_score writes st.score_h = per-head CLSE
# S[g,p]; we copy that into the backend's per-head st.masses and let the SAME
# nrm _combine_broadcast + abs top-b + sparse decode run as the exact-LSE anchor
# => CLSE(+nrm) is directly subtractable from the exact-LSE(+nrm) ceiling.
# Production config: rank r'=2, V int4, coords int4 token-grain, combine nrm.
CLSE_V_BITS = int(_env("KVCOMP_DYN_CLSE_V_BITS", default="4"))
CLSE_C_BITS = int(_env("KVCOMP_DYN_CLSE_C_BITS", default="4"))
CLSE_C_GRAIN = _env("KVCOMP_DYN_CLSE_C_GRAIN", default="token")
_CLSE_STATE: dict = {}     # layer_key -> amass QuadState (one L=1 slab / layer)
_CLSE_MOD = None           # lazily-imported amass.selection module
_CLSE_ANNOUNCED = False


def _clse_import():
    """Lazily import the VALIDATED amass_snap CLSE reference (QuadState +
    quad_build_refresh + clse_score). Path from $KVCOMP_ROOT/scratch_signal."""
    global _CLSE_MOD
    if _CLSE_MOD is not None:
        return _CLSE_MOD
    import sys
    root = os.environ.get("KVCOMP_ROOT", "")
    snap = os.path.join(root, "scratch_signal", "amass_snap")
    if snap not in sys.path:
        sys.path.insert(0, snap)
    from amass.selection import (QuadState, clse_score,  # noqa: E402
                                 quad_build_refresh)
    _CLSE_MOD = (QuadState, quad_build_refresh, clse_score)
    return _CLSE_MOD


def clse_cache_clear() -> None:
    """No-op kept for API symmetry with quad_cache_clear: the amass QuadState
    self-invalidates by physical-block content tag (a recycled KV block's key
    bytes change -> tag mismatch -> rebuild), so no prefill-wave clear needed."""
    pass


def _clse_overwrite_masses(q: torch.Tensor, kv_cache: torch.Tensor,
                           block_table: torch.Tensor, seq_lens: torch.Tensor,
                           st: "BatchedDecodeState", n_req: int, scale: float,
                           layer_key) -> None:
    """Write st.masses[:n_req] (n_kv,G,MP per req) with the PRODUCTION CLSE
    per-head page score via the validated amass_snap kernels. One L=1 QuadState
    per layer (physical-block keyed, tag-invalidated, int4-packed ~2 GB total)."""
    QuadState, quad_build_refresh, clse_score = _clse_import()
    K, _ = _kv_views(kv_cache)
    NB, page, n_kv, d = K.shape
    G = st.G
    MP = st.max_pages
    dev = st.masses.device
    qst = _CLSE_STATE.get(layer_key)
    if qst is None:
        qst = QuadState(
            dev, num_layers=1, num_blocks=NB, n_kv=n_kv, G=G, head_dim=d,
            page=page, max_reqs=st.max_reqs, max_pages=MP,
            rank=QUAD_RP, budget=float(st.budget_b),
            sink_pages=1, window_pages=1,
            v_bits=CLSE_V_BITS, coords="lse", c_bits=CLSE_C_BITS,
            c_grain=CLSE_C_GRAIN, combine="nrm")
        _CLSE_STATE[layer_key] = qst
        global _CLSE_ANNOUNCED
        if not _CLSE_ANNOUNCED:
            _CLSE_ANNOUNCED = True
            print(f"[select_pages] CLSE signal ACTIVE (rank={QUAD_RP} "
                  f"v_bits={CLSE_V_BITS} c_bits={CLSE_C_BITS} "
                  f"c_grain={CLSE_C_GRAIN} combine=nrm NB={NB} page={page} "
                  f"n_kv={n_kv} G={G} d={d})", flush=True)
    bt = block_table[:n_req]
    sl = seq_lens[:n_req]
    # (1) build/refresh the CLSE page summaries for newly-finalized pages
    #     (tag-gated: steady state rebuilds only the just-finalized page).
    quad_build_refresh(qst, 0, K, bt, sl, n_req)
    # (2) the score region = the backend's selectable bound (abs-budget derived)
    qst.n_sel_hi[:n_req] = st.n_sel_hi[:n_req]
    # (3) validated CLSE score -> qst.score_h (per-head S[g,p]) over [0,n_sel_hi)
    clse_score(qst, 0, q, bt, sl, n_req, scale)
    # (4) copy per-head CLSE into st.masses; mask non-selectable pages to -inf
    #     (window/pad are force-kept downstream so their score is irrelevant).
    pages = torch.arange(MP, device=dev)
    sel = pages[None, :] < st.n_sel_hi[:n_req, None]          # (n_req, MP)
    ninf = torch.full((), float("-inf"), device=dev, dtype=st.masses.dtype)
    st.masses[:n_req] = torch.where(
        sel[:, None, None, :], qst.score_h[:n_req].to(st.masses.dtype), ninf)


def quad_cache_clear() -> None:
    """Drop all cached page summaries (call on every prefill/new-request wave,
    mirroring dynkv_plugin.py's _R8_CACHE.clear() — a recycled KV block must
    never reuse a freed request's summary)."""
    _QUAD_CACHE.clear()


def _q8(x: torch.Tensor) -> torch.Tensor:
    """Per-row symmetric int8 fake-quant over the last dim (== dynkv_plugin)."""
    s = (x.abs().amax(-1, keepdim=True) / 127.0).clamp_min(1e-8)
    return (x / s).round().clamp(-127, 127) * s


def _quad_overwrite_masses(q: torch.Tensor, kv_cache: torch.Tensor,
                           block_table: torch.Tensor, seq_lens: torch.Tensor,
                           st: "BatchedDecodeState", n_req: int, scale: float,
                           layer_key) -> None:
    """Overwrite st.masses[:n_req] (n_kv,G,MP per req) with the quad page score.

    Mirrors dynkv_plugin.py lines 206-250 term-by-term for the COMPLETE pages
    that make up the selectable+sink region; the last (partial/window) page is
    always force-kept, so its score is left -inf. Summaries built incrementally
    (each finalized page once) and cached per (layer, request-sink-block)."""
    K, _ = _kv_views(kv_cache)
    _, page, n_kv, d = K.shape
    G = st.G
    rank = QUAD_RANK
    rp = QUAD_RP
    dev = st.masses.device
    global _QUAD_ANNOUNCED
    if not _QUAD_ANNOUNCED:
        _QUAD_ANNOUNCED = True
        print(f"[select_pages] QUAD signal ACTIVE (rank={rank} rp={rp} "
              f"int8={QUAD_INT8} page={page} n_kv={n_kv} G={G} d={d})",
              flush=True)
    for r in range(n_req):
        sl = int(seq_lens[r].item())
        if sl <= 0:
            continue
        n_pages = (sl + page - 1) // page
        build_to = n_pages - 1                     # complete pages only
        st.masses[r].fill_(float("-inf"))
        if build_to <= 0:
            continue                               # too short: keep_all downstream
        sink_blk = int(block_table[r, 0].item())
        key = (layer_key, sink_blk)
        ent = _QUAD_CACHE.get(key)
        if ent is None or ent["n_built"] > build_to:
            ent = {"n_built": 0, "mu": None, "Vk": None, "c": None}
            _QUAD_CACHE[key] = ent
        if ent["n_built"] < build_to:              # build the newly-finalized pages
            lo, hi = ent["n_built"], build_to
            bt = block_table[r, lo:hi].long()
            Kp = K[bt].permute(2, 0, 1, 3).float()  # (n_kv, m, page, d), complete
            mu = Kp.mean(2)                          # validf all-ones => plain mean
            dc = Kp - mu[:, :, None, :]              # (n_kv, m, page, d)
            Gm = torch.matmul(dc, dc.transpose(-1, -2))       # (n_kv, m, page, page)
            S2, U = torch.linalg.eigh(Gm)            # ascending
            S8 = S2[..., -rank:].clamp_min(1e-10).sqrt()      # (n_kv, m, rank)
            U8 = U[..., -rank:]
            c = U8 * S8[..., None, :]                # (n_kv, m, page, rank)
            Vk = torch.matmul(dc.transpose(-1, -2), U8) / S8[..., None, :]
            if QUAD_INT8:
                mu, Vk, c = _q8(mu), _q8(Vk), _q8(c)
            if ent["mu"] is None:
                ent["mu"], ent["Vk"], ent["c"] = mu, Vk, c
            else:
                ent["mu"] = torch.cat([ent["mu"], mu], dim=1)
                ent["Vk"] = torch.cat([ent["Vk"], Vk], dim=1)
                ent["c"] = torch.cat([ent["c"], c], dim=1)
            ent["n_built"] = build_to
        mu, Vk, c = ent["mu"], ent["Vk"], ent["c"]  # (n_kv, build_to, ...)
        qf = q[r].view(n_kv, G, d).float()
        qt = torch.einsum("kpdr,kgd->kpgr", Vk, qf)          # (n_kv, P, G, rank)
        qmu = torch.einsum("kpd,kgd->kpg", mu, qf) * scale   # (n_kv, P, G)
        rpe = min(rp, qt.shape[-1])
        sig2 = (c[..., :rpe] ** 2).sum(2)                    # (n_kv, P, rp)
        quad = (sig2[:, :, None, :] * qt[..., :rpe] ** 2).sum(-1) \
            * (scale ** 2 / (2.0 * page))                    # (n_kv, P, G)
        pmass = (qmu + quad).permute(0, 2, 1)                # (n_kv, G, P)
        st.masses[r, :, :, :build_to] = pmass


def _kv_views(kv_cache: torch.Tensor):
    """Return (K, V) views (num_blocks, page, n_kv, d) for either layout.

    K-only caches (KVCOMP_DYN_DRAM=2: shape (nb, 1, page, n_kv, d), the V
    half lives off-engine) return V=None — Stage A only reads K; Stage-B
    consumers must go through the DRAM-tier path in that mode."""
    if kv_cache.shape[0] == 2:                     # 0.11: (2, nb, page, kv, d)
        return kv_cache[0], kv_cache[1]
    if kv_cache.shape[1] == 1:                     # DRAM=2: K-only engine cache
        return kv_cache.select(1, 0), None
    return kv_cache.select(1, 0), kv_cache.select(1, 1)   # 0.24: (nb, 2, ...)


# --------------------------------------------------------------------------- #
# Kernel 1: per-(kv, g, page) exact logsumexp masses, KV-head-grouped          #
# --------------------------------------------------------------------------- #
@triton.jit
def _page_mass_kernel(q_ptr, k_ptr, bt_ptr, mass_ptr,
                      sm_scale, seq_len, n_pages,
                      stride_qh, stride_kb, stride_kt, stride_kh,
                      G: tl.constexpr, G_PAD: tl.constexpr,
                      PAGE: tl.constexpr, D: tl.constexpr,
                      PT: tl.constexpr):
    kh = tl.program_id(0)
    tb = tl.program_id(1)
    offs_g = tl.arange(0, G_PAD)
    offs_d = tl.arange(0, D)
    offs_t = tl.arange(0, PAGE)
    gmask = offs_g < G

    # (G_PAD, D) query tile for this KV group; pad rows load 0 (never stored).
    q = tl.load(q_ptr + (kh * G + offs_g)[:, None] * stride_qh + offs_d[None, :],
                mask=gmask[:, None], other=0.0)

    # One K page read serves all G query heads; pipeline over PT pages.
    for i in tl.range(0, PT, num_stages=2):
        p = tb * PT + i
        pmask = p < n_pages
        blk = tl.load(bt_ptr + p, mask=pmask, other=0).to(tl.int64)
        tok = p * PAGE + offs_t
        tmask = (tok < seq_len) & pmask
        k = tl.load(k_ptr + blk * stride_kb + kh * stride_kh
                    + offs_t[:, None] * stride_kt + offs_d[None, :],
                    mask=tmask[:, None], other=0.0)              # (PAGE, D)
        s = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale    # (G_PAD, PAGE)
        s = tl.where(tmask[None, :], s, float("-inf"))
        m = tl.max(s, axis=1)
        lse = m + tl.log(tl.sum(tl.exp(s - m[:, None]), axis=1))
        tl.store(mass_ptr + (kh * G + offs_g) * n_pages + p, lse,
                 mask=gmask & pmask)


def page_masses(q: torch.Tensor, kv_cache: torch.Tensor,
                block_table: torch.Tensor, n_pages: int, seq_len: int,
                scale: float) -> torch.Tensor:
    """Exact per-page log-masses (n_kv, G, n_pages) fp32 via one K scan."""
    K, _ = _kv_views(kv_cache)
    _, page, n_kv, d = K.shape
    H = q.shape[0]
    G = H // n_kv
    assert q.stride(-1) == 1 and K.stride(-1) == 1
    masses = torch.empty(n_kv, G, n_pages, device=q.device, dtype=torch.float32)
    PT = 4
    _page_mass_kernel[(n_kv, triton.cdiv(n_pages, PT))](
        q, K, block_table, masses, scale, seq_len, n_pages,
        q.stride(0), K.stride(0), K.stride(1), K.stride(2),
        G=G, G_PAD=max(16, triton.next_power_of_2(G)), PAGE=page, D=d,
        PT=PT, num_warps=2)
    return masses


# --------------------------------------------------------------------------- #
# Kernel 2: per-(kv, g) nucleus / top-b via in-register sort + cumsum          #
# [measured note (H200, P_PAD 1024-2048): a 33-step float-bit bisection       #
#  threshold (exact same sets incl. ties) was tried here and LOST to          #
#  tl.sort at every warp count (11.3 vs 8.4 us) — the serial cross-warp       #
#  reductions cost more than the sort; do not re-attempt without a           #
#  single-reduction formulation.]                                             #
# --------------------------------------------------------------------------- #
@triton.jit
def _rank_threshold_kernel(mass_ptr, probs_ptr, keepg_ptr,
                           n_pages, n_sink, n_sel_hi, b, topp_p,
                           MODE: tl.constexpr, P_PAD: tl.constexpr,
                           S_PAD: tl.constexpr):
    r = tl.program_id(0)                       # row = kh * G + g
    offs_p = tl.arange(0, P_PAD)
    pmask = offs_p < n_pages
    mass = tl.load(mass_ptr + r * n_pages + offs_p, mask=pmask,
                   other=float("-inf"))
    m = tl.max(mass, axis=0)
    e = tl.exp(mass - m)                       # pads -inf -> 0
    z = tl.sum(e, axis=0)
    probs = e / z                              # page-mass softmax over ALL pages
    tl.store(probs_ptr + r * n_pages + offs_p, probs, mask=pmask)

    # The sort runs over the SELECTABLE slice [n_sink, n_sel_hi) only:
    # S_PAD = next_pow2(P - win - sink) is often HALF of P_PAD (the pow2
    # sort-width cliff: n_pages just past 1024 doubles a full-row sort).
    # The slice reload hits L1; slice probs recompute bitwise-equal values.
    offs_s = tl.arange(0, S_PAD)
    smask = offs_s < (n_sel_hi - n_sink)
    sv = tl.load(mass_ptr + r * n_pages + n_sink + offs_s, mask=smask,
                 other=float("-inf"))
    selmask = (offs_p >= n_sink) & (offs_p < n_sel_hi)
    if MODE == 0:                              # fixed top-b on masses
        srt = tl.sort(sv, descending=True)
        keepvec = offs_s < b
        tau = tl.min(tl.where(keepvec, srt, float("inf")), axis=0)
        keep = selmask & (mass >= tau)
    else:                                      # nucleus on probabilities
        pv = tl.where(smask, tl.exp(sv - m) / z, 0.0)
        srt = tl.sort(pv, descending=True)
        # need = (topp_p - always_mass).clamp_min(0), always = 1 - sum(selp)
        need = tl.maximum(tl.sum(pv, axis=0) + (topp_p - 1.0), 0.0)
        before = tl.cumsum(srt, axis=0) - srt  # coverage before this page
        keepvec = before < need
        tau = tl.min(tl.where(keepvec, srt, float("inf")), axis=0)
        keep = selmask & (probs >= tau)
    tl.store(keepg_ptr + r * n_pages + offs_p, keep.to(tl.int8), mask=pmask)


# --------------------------------------------------------------------------- #
# Kernel 3: GQA-group union + sinks/window + coverage + cumsum table packing   #
# --------------------------------------------------------------------------- #
@triton.jit
def _union_pack_kernel(keepg_ptr, probs_ptr, tab_ptr, cnt_ptr, cov_ptr,
                       n_pages, cap, stride_tab, n_sink, n_sel_hi,
                       G: tl.constexpr, GP: tl.constexpr, P_PAD: tl.constexpr):
    kh = tl.program_id(0)
    offs_p = tl.arange(0, P_PAD)
    offs_g = tl.arange(0, GP)
    pmask = offs_p < n_pages
    gmask = offs_g < G
    rows = (kh * G + offs_g)[:, None] * n_pages + offs_p[None, :]
    lmask = gmask[:, None] & pmask[None, :]

    kg = tl.load(keepg_ptr + rows, mask=lmask, other=0)
    uni = tl.max(kg, axis=0) > 0               # union across the GQA group
    always = (offs_p < n_sink) | (offs_p >= n_sel_hi)  # sinks + window
    keep = (uni | always) & pmask

    probs = tl.load(probs_ptr + rows, mask=lmask, other=0.0)
    cov = tl.sum(tl.where(keep[None, :], probs, 0.0), axis=1)
    tl.store(cov_ptr + kh * G + offs_g, cov, mask=gmask)

    ki = keep.to(tl.int32)
    pos = tl.cumsum(ki, axis=0)                # 1-based rank at kept pages
    cnt = tl.sum(ki, axis=0)
    tl.store(cnt_ptr + kh, cnt)
    for c0 in range(0, cap, P_PAD):            # -1 pads: [cnt, cap) only —
        offs_c = c0 + offs_p                   # disjoint from the compaction
        tl.store(tab_ptr + kh * stride_tab + offs_c,           # scatter below
                 tl.full([P_PAD], -1, tl.int32),
                 mask=(offs_c >= cnt) & (offs_c < cap))
    tl.store(tab_ptr + kh * stride_tab + (pos - 1), offs_p.to(tl.int32),
             mask=keep)


def select_from_masses(masses: torch.Tensor, mode: int, budget_b: float,
                       topp_p: float, n_sink_pages: int, win_pages: int,
                       cap: int | None = None):
    """Nucleus/top-b per (kv, g) -> union across the GQA group -> packed table.

    Two fixed-shape Triton launches; no .item(), no host sync, no
    data-dependent shapes (CUDA-graph-capturable). Returns
    (page_table (n_kv, cap) int32, page_cnt (n_kv,) int32,
    coverage (n_kv, G) fp32).
    """
    n_kv, G, P = masses.shape
    cap = P if cap is None else cap
    assert cap >= P and masses.is_contiguous()
    dev = masses.device
    n_sel_hi = P - win_pages                   # selectable: [n_sink, n_sel_hi)
    S = n_sel_hi - n_sink_pages

    page_table = torch.empty(n_kv, cap, device=dev, dtype=torch.int32)
    page_cnt = torch.empty(n_kv, device=dev, dtype=torch.int32)
    if S <= 0:                                 # short context: attend ALL pages
        page_table.fill_(-1)
        page_table[:, :P] = torch.arange(P, device=dev, dtype=torch.int32)
        page_cnt.fill_(P)
        coverage = torch.ones(n_kv, G, device=dev, dtype=torch.float32)
        return page_table, page_cnt, coverage

    b = min(max(1, math.ceil(budget_b * S)), S)
    P_PAD = triton.next_power_of_2(P)
    S_PAD = triton.next_power_of_2(max(S, 2))
    probs = torch.empty(n_kv, G, P, device=dev, dtype=torch.float32)
    keepg = torch.empty(n_kv, G, P, device=dev, dtype=torch.int8)
    _rank_threshold_kernel[(n_kv * G,)](
        masses, probs, keepg, P, n_sink_pages, n_sel_hi, b, topp_p,
        MODE=mode, P_PAD=P_PAD, S_PAD=S_PAD,
        num_warps=16)

    coverage = torch.empty(n_kv, G, device=dev, dtype=torch.float32)
    _union_pack_kernel[(n_kv,)](
        keepg, probs, page_table, page_cnt, coverage, P, cap,
        page_table.stride(0), n_sink_pages, n_sel_hi,
        G=G, GP=triton.next_power_of_2(G), P_PAD=P_PAD, num_warps=8)
    return page_table, page_cnt, coverage


def select_pages(q: torch.Tensor, kv_cache: torch.Tensor,
                 block_table: torch.Tensor, n_pages: int, seq_len: int,
                 scale: float, mode: int, budget_b: float = 0.10,
                 topp_p: float = 0.95, n_sink_pages: int = 1,
                 win_pages: int = 16, cap: int | None = None):
    """Stage A of INTERFACE.md. q (H, d) bf16; block_table (max_pages,) int32.

    mode: 0 fixed-b | 1 topp. Returns
      page_table (n_kv, cap) int32 — selected page INDICES into block_table,
                                     ascending, -1 pad (cap defaults to n_pages)
      page_cnt   (n_kv,)     int32 — valid entries per KV head
      coverage   (n_kv, G)   fp32  — realized mass coverage per query head
    """
    masses = page_masses(q, kv_cache, block_table, n_pages, seq_len, scale)
    return select_from_masses(masses, mode, budget_b, topp_p,
                              n_sink_pages, win_pages, cap)


# =========================================================================== #
# v2: BATCHED multi-request path (one launch per stage for the whole decode   #
# batch; fixed max shapes + zero host syncs + zero allocations -> safe inside #
# FULL CUDA graphs). Per-request dynamic values (seq_len, n_pages, b) are     #
# read from device buffers inside the kernels; short-context requests         #
# (n_selectable <= 1, the v1 backend's "dense is fine" guard) degrade to      #
# attend-ALL-pages in-kernel, which is exact.                                 #
# =========================================================================== #
class BatchedDecodeState:
    """Persistent buffers for the batched decode pipeline.

    Allocated ONCE (metadata-builder init) from engine maxima so every tensor
    address is stable across steps — a hard requirement for CUDA-graph
    capture. Shapes: R = max_num_seqs, MP = ceil(max_model_len / page).
    """

    def __init__(self, device, max_reqs: int, n_kv: int, G: int,
                 head_dim: int, max_pages: int, budget_b: float,
                 split: int = 64):
        R, MP, D = max_reqs, max_pages, head_dim
        self.max_reqs, self.n_kv, self.G, self.D = R, n_kv, G, D
        self.max_pages, self.split = MP, split
        f32, i32 = torch.float32, torch.int32
        # Stage A
        self.masses = torch.empty(R, n_kv, G, MP, device=device, dtype=f32)
        self.probs = torch.empty(R, n_kv, G, MP, device=device, dtype=f32)
        self.keepg = torch.empty(R, n_kv, G, MP, device=device,
                                 dtype=torch.int8)
        self.page_table = torch.empty(R, n_kv, MP, device=device, dtype=i32)
        self.page_cnt = torch.empty(R, n_kv, device=device, dtype=i32)
        self.coverage = torch.empty(R, n_kv, G, device=device, dtype=f32)
        # per-request derived params (refreshed once per STEP by
        # derive_page_params from the builder, not per layer)
        self.n_pages = torch.zeros(R, device=device, dtype=i32)
        self.n_sel_hi = torch.zeros(R, device=device, dtype=i32)
        self.b_fix = torch.ones(R, device=device, dtype=i32)
        # host copy of win_pages (set by derive_page_params): bounds the
        # always-page rescore grid (sinks + window + partial page)
        self.win_pages = max_pages
        # fp64 budget via a 1-elem tensor: Triton scalar float args are fp32,
        # and ceil(budget*S) must match the host float64 math.ceil (v1 parity)
        self.budget64 = torch.tensor([budget_b], device=device,
                                     dtype=torch.float64)
        self.budget_b = budget_b               # host copy (grid bounds)
        # Stage B split-K partials
        self.m_part = torch.empty(R, n_kv, split, G, device=device, dtype=f32)
        self.l_part = torch.empty(R, n_kv, split, G, device=device, dtype=f32)
        self.acc_part = torch.empty(R, n_kv, split, G, D, device=device,
                                    dtype=f32)
        # Stage A1/A1.5 screen scratch (KVCOMP_DYN_SCREEN=1 path): group-max
        # envelope upper bounds, shortlist flags (telemetry), and the
        # compacted rescore list (entry = 2*page + is_always_page) + counts.
        # ~9 B/page/kv-head — always allocated so one state can A/B screen
        # vs full-scan in-process.
        self.ub = torch.empty(R, n_kv, MP, device=device, dtype=f32)
        self.shortmask = torch.empty(R, n_kv, MP, device=device,
                                     dtype=torch.int8)
        self.shortidx = torch.empty(R, n_kv, MP, device=device, dtype=i32)
        self.shortcnt = torch.zeros(R, n_kv, device=device, dtype=i32)
        self.alwcnt = torch.zeros(R, n_kv, device=device, dtype=i32)
        # cert path (KVCOMP_DYN_CERT=1): max EXCLUDED bound per (req, kv),
        # LSE of the excluded bounds (coverage certificate denominator),
        # per-(req, kv*G+g) set-exactness verdicts (1 = the truncated
        # top-b is provably the global top-b) and the SOUND coverage
        # lower bound per head (mass captured by [always | selected]).
        self.ubout = torch.full((R, n_kv), float("-inf"), device=device,
                                dtype=f32)
        self.exlse = torch.full((R, n_kv), float("-inf"), device=device,
                                dtype=f32)
        self.cert = torch.ones(R, n_kv * G, device=device, dtype=torch.int8)
        self.covlb = torch.zeros(R, n_kv * G, device=device, dtype=f32)


@triton.jit
def _derive_params_kernel(sl_ptr, budget_ptr, npg_ptr, nsh_ptr, b_ptr,
                          n_reqs, abs_pages,
                          PAGE: tl.constexpr, WIN: tl.constexpr,
                          SINK: tl.constexpr, R_PAD: tl.constexpr):
    offs = tl.arange(0, R_PAD)
    mask = offs < n_reqs
    sl = tl.load(sl_ptr + offs, mask=mask, other=0)
    npg = (sl + (PAGE - 1)) // PAGE
    nsh = npg - WIN
    s = nsh - SINK
    budget = tl.load(budget_ptr)                      # fp64
    bf = tl.math.ceil(s.to(tl.float64) * budget)
    b = tl.minimum(tl.maximum(bf.to(tl.int32), 1), s)  # min(max(1,ceil), S)
    if abs_pages > 0:                       # ABSOLUTE per-head page budget
        b = tl.minimum(abs_pages, s)        # (ThinKV-style token budget /
    tl.store(npg_ptr + offs, npg, mask=mask)  # page; overrides the fraction)
    tl.store(nsh_ptr + offs, nsh, mask=mask)
    tl.store(b_ptr + offs, b, mask=mask)


def derive_page_params(seq_lens: torch.Tensor, st: BatchedDecodeState,
                       page: int, win_pages: int, n_sink_pages: int,
                       abs_pages: int = 0) -> None:
    """Refresh per-request (n_pages, n_sel_hi, b) once per decode step.

    Called from the metadata builder (OUTSIDE any captured graph); the
    captured kernels read the persistent buffers this fills. abs_pages > 0
    switches to an ABSOLUTE per-head budget b = min(abs_pages, S) —
    ThinKV-style fixed token ownership (pages = tokens/page), independent
    of context length.
    """
    n_req = seq_lens.shape[0]
    assert n_req <= st.max_reqs
    st.win_pages = win_pages
    _derive_params_kernel[(1,)](
        seq_lens, st.budget64, st.n_pages, st.n_sel_hi, st.b_fix, n_req,
        abs_pages,
        PAGE=page, WIN=win_pages, SINK=n_sink_pages,
        R_PAD=triton.next_power_of_2(max(st.max_reqs, 2)), num_warps=1)


@triton.jit
def _page_mass_kernel_b(q_ptr, k_ptr, bt_ptr, npg_ptr, sl_ptr, mass_ptr,
                        sm_scale,
                        stride_qt, stride_qh,
                        stride_kb, stride_kt, stride_kh,
                        stride_btr, stride_mr, stride_mh, stride_mg,
                        G: tl.constexpr, G_PAD: tl.constexpr,
                        PAGE: tl.constexpr, D: tl.constexpr,
                        PT: tl.constexpr):
    r = tl.program_id(0)
    kh = tl.program_id(1)
    tb = tl.program_id(2)
    n_pages = tl.load(npg_ptr + r)
    if tb * PT >= n_pages:                       # padded / short request tile
        return
    seq_len = tl.load(sl_ptr + r)
    offs_g = tl.arange(0, G_PAD)
    offs_d = tl.arange(0, D)
    offs_t = tl.arange(0, PAGE)
    gmask = offs_g < G

    q = tl.load(q_ptr + r * stride_qt
                + (kh * G + offs_g)[:, None] * stride_qh + offs_d[None, :],
                mask=gmask[:, None], other=0.0)
    mbase = mass_ptr + r * stride_mr + kh * stride_mh

    for i in tl.range(0, PT, num_stages=2):
        p = tb * PT + i
        pmask = p < n_pages
        blk = tl.load(bt_ptr + r * stride_btr + p, mask=pmask, other=0
                      ).to(tl.int64)
        tok = p * PAGE + offs_t
        tmask = (tok < seq_len) & pmask
        k = tl.load(k_ptr + blk * stride_kb + kh * stride_kh
                    + offs_t[:, None] * stride_kt + offs_d[None, :],
                    mask=tmask[:, None], other=0.0)              # (PAGE, D)
        s = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale    # (G_PAD, PAGE)
        s = tl.where(tmask[None, :], s, float("-inf"))
        m = tl.max(s, axis=1)
        lse = m + tl.log(tl.sum(tl.exp(s - m[:, None]), axis=1))
        tl.store(mbase + offs_g * stride_mg + p, lse, mask=gmask & pmask)


@triton.jit
def _softmax_probsel_kernel_b(mass_ptr, probs_ptr, psel_ptr,
                              npg_ptr, nsh_ptr, n_sink, stride_r, mp,
                              P_PAD: tl.constexpr):
    """Per-(kv, g) page softmax + a SELECTABLE-masked copy (0 outside
    [n_sink, n_sel_hi) and beyond n_pages) — the transfer mode's topk
    input. Padded request rows are zeroed so a stale row can never leak
    into another step's threshold."""
    r = tl.program_id(0)
    row = tl.program_id(1)
    base = r * stride_r + row * mp
    offs_p = tl.arange(0, P_PAD)
    n_pages = tl.load(npg_ptr + r)
    if n_pages == 0:
        zmask = offs_p < mp
        tl.store(psel_ptr + base + offs_p, tl.zeros([P_PAD], tl.float32),
                 mask=zmask)
        return
    n_sel_hi = tl.load(nsh_ptr + r)
    pmask = offs_p < n_pages
    mass = tl.load(mass_ptr + base + offs_p, mask=pmask, other=float("-inf"))
    m = tl.max(mass, axis=0)
    e = tl.exp(mass - m)
    probs = e / tl.sum(e, axis=0)
    tl.store(probs_ptr + base + offs_p, probs, mask=pmask)
    selmask = (offs_p >= n_sink) & (offs_p < n_sel_hi) & pmask
    tl.store(psel_ptr + base + offs_p, tl.where(selmask, probs, 0.0),
             mask=offs_p < mp)


@triton.jit
def _keep_by_tau_kernel_b(psel_ptr, keepg_ptr, tau_ptr, npg_ptr,
                          stride_r, mp, P_PAD: tl.constexpr):
    """Transfer-mode keep: probs >= tau_r (ties kept, same convention as
    the sorted-prefix rules). psel is already selectable-masked with
    ZEROS outside, so require > 0 as well (tau can be 0 when the total
    budget covers everything selectable)."""
    r = tl.program_id(0)
    row = tl.program_id(1)
    n_pages = tl.load(npg_ptr + r)
    if n_pages == 0:
        return
    tau = tl.load(tau_ptr + r)
    base = r * stride_r + row * mp
    offs_p = tl.arange(0, P_PAD)
    pmask = offs_p < n_pages
    p = tl.load(psel_ptr + base + offs_p, mask=pmask, other=0.0)
    keep = (p > 0) & (p >= tau)
    tl.store(keepg_ptr + base + offs_p, keep.to(tl.int8), mask=pmask)


@triton.jit
def _rank_threshold_kernel_b(mass_ptr, probs_ptr, keepg_ptr,
                             npg_ptr, nsh_ptr, b_ptr, cert_ptr, uout_ptr,
                             exlse_ptr, covlb_ptr,
                             topp_p, n_sink, lnb, stride_r, mp,
                             stride_certr, stride_uor,
                             MODE: tl.constexpr, P_PAD: tl.constexpr,
                             S_PAD: tl.constexpr, G: tl.constexpr,
                             CERT: tl.constexpr, GUARD: tl.constexpr,
                             COV: tl.constexpr, USE_EXLSE: tl.constexpr):
    r = tl.program_id(0)
    row = tl.program_id(1)                     # kh * G + g
    n_pages = tl.load(npg_ptr + r)
    if n_pages == 0:                           # padded request row
        return
    if GUARD:
        # cert-path re-rank: skip (kh) groups whose EVERY head certified
        # (the fallback rescan recomputes whole (r, kh) mass groups)
        kh0 = (row // G) * G
        cmin = tl.load(cert_ptr + r * stride_certr + kh0)
        for gg in tl.static_range(1, G):
            cmin = tl.minimum(
                cmin, tl.load(cert_ptr + r * stride_certr + kh0 + gg))
        if cmin > 0:
            return
    n_sel_hi = tl.load(nsh_ptr + r)
    b = tl.load(b_ptr + r)
    base = r * stride_r + row * mp
    offs_p = tl.arange(0, P_PAD)
    pmask = offs_p < n_pages
    mass = tl.load(mass_ptr + base + offs_p, mask=pmask, other=float("-inf"))
    m = tl.max(mass, axis=0)
    e = tl.exp(mass - m)                       # pads -inf -> 0
    z = tl.sum(e, axis=0)
    probs = e / z                              # page-mass softmax, valid pages
    tl.store(probs_ptr + base + offs_p, probs, mask=pmask)

    # sort over the SELECTABLE slice only (see _rank_threshold_kernel)
    offs_s = tl.arange(0, S_PAD)
    smask = offs_s < (n_sel_hi - n_sink)
    sv = tl.load(mass_ptr + base + n_sink + offs_s, mask=smask,
                 other=float("-inf"))
    selmask = (offs_p >= n_sink) & (offs_p < n_sel_hi)
    if MODE == 0:                              # fixed top-b on masses
        srt = tl.sort(sv, descending=True)
        keepvec = offs_s < b
        tau = tl.min(tl.where(keepvec, srt, float("inf")), axis=0)
        keep = selmask & (mass >= tau)
        if CERT:
            # deterministic exactness certificate: the b-th best EXACT
            # rescored mass strictly beats the best unrescored envelope
            # bound => the truncated top-b IS the global top-b (ties at tau
            # provably live inside the shortlist: mass = tau > U_out >= ub
            # >= mass is a contradiction for any excluded page).
            # ub bounds the max LOGIT; an excluded page's LSE mass is at
            # most that + ln(page tokens): lnb restores admissibility.
            uout = tl.load(uout_ptr + r * stride_uor + row // G)
            tl.store(cert_ptr + r * stride_certr + row,
                     (tau > uout + lnb).to(tl.int8))
    else:                                      # nucleus on probabilities
        pv = tl.where(smask, tl.exp(sv - m) / z, 0.0)
        srt = tl.sort(pv, descending=True)
        need = tl.maximum(tl.sum(pv, axis=0) + (topp_p - 1.0), 0.0)
        before = tl.cumsum(srt, axis=0) - srt
        keepvec = before < need
        tau = tl.min(tl.where(keepvec, srt, float("inf")), axis=0)
        keep = selmask & (probs >= tau)
    tl.store(keepg_ptr + base + offs_p, keep.to(tl.int8), mask=pmask)
    if COV:
        # SOUND coverage lower bound for this head: exact mass of
        # [always | kept] vs exact mass of rescored-not-kept + the
        # excluded-bounds LSE (cert pass: masses outside the shortlist are
        # -inf and exlse carries their upper bound; guarded re-rank after a
        # fallback rescan: the row is fully exact -> USE_EXLSE=False gives
        # the EXACT coverage). cov = sigma(sel_lse - rest_lse).
        alwm = ((offs_p < n_sink) | (offs_p >= n_sel_hi)) & pmask
        keptm = keep | alwm
        kv_ = tl.where(keptm, mass, float("-inf"))
        km = tl.max(kv_, axis=0)
        ksm = tl.where(km == float("-inf"), 0.0, km)
        ksum = tl.sum(tl.where(keptm, tl.exp(mass - ksm), 0.0), axis=0)
        sel_lse = tl.where(ksum > 0, ksm + tl.log(ksum), float("-inf"))
        restm = pmask & (keptm == 0) & (mass > float("-inf"))
        rv = tl.where(restm, mass, float("-inf"))
        rm = tl.max(rv, axis=0)
        if USE_EXLSE:
            ex = tl.load(exlse_ptr + r * stride_uor + row // G)
            rm = tl.maximum(rm, ex)
        rsm = tl.where(rm == float("-inf"), 0.0, rm)
        rsum = tl.sum(tl.where(restm, tl.exp(mass - rsm), 0.0), axis=0)
        if USE_EXLSE:
            rsum += tl.where(ex > float("-inf"), tl.exp(ex - rsm), 0.0)
        rest_lse = tl.where(rsum > 0, rsm + tl.log(rsum), float("-inf"))
        # sigmoid of (sel - rest); rest empty -> coverage 1
        cov = tl.where(rest_lse == float("-inf"), 1.0,
                       1.0 / (1.0 + tl.exp(rest_lse - sel_lse)))
        tl.store(covlb_ptr + r * stride_certr + row, cov)


@triton.jit
def _union_pack_kernel_b(keepg_ptr, probs_ptr, tab_ptr, cnt_ptr, cov_ptr,
                         npg_ptr, nsh_ptr, n_sink, mp,
                         stride_kr, stride_tabr, stride_tabh,
                         stride_cntr, stride_covr,
                         G: tl.constexpr, GP: tl.constexpr,
                         P_PAD: tl.constexpr):
    r = tl.program_id(0)
    kh = tl.program_id(1)
    n_pages = tl.load(npg_ptr + r)
    n_sel_hi = tl.load(nsh_ptr + r)
    # v1 backend guard parity: n_selectable <= 1 -> attend ALL pages (exact)
    keep_all = (n_sel_hi - n_sink) <= 1
    offs_p = tl.arange(0, P_PAD)
    offs_g = tl.arange(0, GP)
    pmask = offs_p < n_pages
    gmask = offs_g < G
    rows = (r * stride_kr + (kh * G + offs_g)[:, None] * mp + offs_p[None, :])
    lmask = gmask[:, None] & pmask[None, :]

    kg = tl.load(keepg_ptr + rows, mask=lmask, other=0)
    uni = tl.max(kg, axis=0) > 0               # union across the GQA group
    always = (offs_p < n_sink) | (offs_p >= n_sel_hi)  # sinks + window
    keep = (uni | always | keep_all) & pmask

    probs = tl.load(probs_ptr + rows, mask=lmask, other=0.0)
    cov = tl.sum(tl.where(keep[None, :], probs, 0.0), axis=1)
    tl.store(cov_ptr + r * stride_covr + kh * G + offs_g, cov, mask=gmask)

    ki = keep.to(tl.int32)
    pos = tl.cumsum(ki, axis=0)                # 1-based rank at kept pages
    cnt = tl.sum(ki, axis=0)
    tl.store(cnt_ptr + r * stride_cntr + kh, cnt)
    tabbase = tab_ptr + r * stride_tabr + kh * stride_tabh
    for c0 in range(0, mp, P_PAD):             # -1 pads: [cnt, mp) only
        offs_c = c0 + offs_p
        tl.store(tabbase + offs_c, tl.full([P_PAD], -1, tl.int32),
                 mask=(offs_c >= cnt) & (offs_c < mp))
    tl.store(tabbase + (pos - 1), offs_p.to(tl.int32), mask=keep)


def _combine_broadcast(st: BatchedDecodeState, n_req: int,
                       combine: str) -> None:
    """SWAPPABLE GQA combine on the EXACT per-head page masses st.masses.

    st.masses[:n_req] : (n_req, n_kv, G, MP) exact per-head page log-masses
    S_g(p) (-inf for pages >= n_pages). Reduces the G rows to ONE shared page
    score and writes it back to every row, so the downstream per-head top-b
    selects a SINGLE shared set (exactly b; the GQA union of identical rows is
    that set). All ops are fixed-shape given the graph-constant n_req ->
    CUDA-graph capturable. This is the ONLY step that changes when the settled
    GQA consensus lands; the exact-mass scan is untouched.

    combine:
      "nrm"      soft consensus (clsen; current production candidate)
                   score(p) = sum_g exp( S_g(p) - max_{p'<n_sel_hi} S_g(p') )
                 each head's per-page mass normalized by its own page-max,
                 exp, summed over the group (per-head max over [0, n_sel_hi):
                 sinks + selectable, recency window excluded), matching
                 scratch_signal/ladder.py `nrmclse`.
      "groupmax" hard max_g S_g(p) (reference; starves 3/4 heads).
    """
    m = st.masses[:n_req]                                 # (R,n_kv,G,MP)
    MP = st.max_pages
    dev = m.device
    pages = torch.arange(MP, device=dev)
    valid = (pages[None, :] < st.n_pages[:n_req, None])   # [0, n_pages)
    if combine == "groupmax":
        score = m.amax(dim=2, keepdim=True)               # (R,n_kv,1,MP)
    elif combine == "nrm":
        selr = (pages[None, :] < st.n_sel_hi[:n_req, None])   # [0, n_sel_hi)
        ninf = float("-inf")
        msel = torch.where(selr[:, None, None, :], m, torch.full_like(m, ninf))
        phmax = msel.amax(dim=-1, keepdim=True)           # (R,n_kv,G,1)
        phmax = torch.where(torch.isinf(phmax), torch.zeros_like(phmax), phmax)
        e = torch.exp(m - phmax)
        e = torch.where(valid[:, None, None, :], e, torch.zeros_like(e))
        score = e.sum(dim=2, keepdim=True)                # (R,n_kv,1,MP)
    else:
        raise ValueError(f"unknown combine {combine!r}")
    st.masses[:n_req] = score.expand(-1, -1, st.G, -1)


def select_pages_batched(q: torch.Tensor, kv_cache: torch.Tensor,
                         block_table: torch.Tensor, seq_lens: torch.Tensor,
                         st: BatchedDecodeState, n_req: int, scale: float,
                         mode: int, topp_p: float, n_sink_pages: int,
                         screen: bool | None = None, mult: int | None = None,
                         kbits: int | None = None,
                         cert: bool | None = None,
                         transfer: bool | None = None,
                         layer_key=None) -> None:
    """Batched Stage A: 3 fixed-shape launches for the WHOLE decode batch.

    q (T, H, d) bf16 (rows [0, n_req) are the decode queries), block_table
    (n_req, max_blocks) int32, seq_lens (n_req,) int32 — both straight from
    FlashAttentionMetadata. derive_page_params must have refreshed
    st.{n_pages, n_sel_hi, b_fix} for this step. Results land in
    st.page_table / st.page_cnt / st.coverage rows [0, n_req).
    No allocation, no host sync, launch shapes depend only on engine maxima
    and n_req (graph-constant per captured batch size).

    screen/mult/kbits default to the KVCOMP_DYN_SCREEN / _MULT / _KBITS env
    (tests override per call). screen=False (default env) leaves this
    full-scan path byte-identical to the pre-screen implementation.
    """
    if ((ABS_TRANSFER if transfer is None else transfer) and mode == 0
            and BUDGET_ABS_ENV > 0):
        return _select_pages_batched_transfer(
            q, kv_cache, block_table, seq_lens, st, n_req, scale,
            n_sink_pages, BUDGET_ABS_ENV)
    if (CERT if cert is None else cert) and mode == 0:
        return _select_pages_batched_cert(
            q, kv_cache, block_table, seq_lens, st, n_req, scale,
            topp_p, n_sink_pages,
            mult if mult is not None else SCREEN_MULT)
    if (SCREEN if screen is None else screen):
        return _select_pages_batched_screen(
            q, kv_cache, block_table, seq_lens, st, n_req, scale, mode,
            topp_p, n_sink_pages,
            mult if mult is not None else SCREEN_MULT,
            kbits if kbits is not None else SCREEN_KBITS)
    K, _ = _kv_views(kv_cache)
    _, page, n_kv, d = K.shape
    G = st.G
    MP = st.max_pages
    PT = 4
    _page_mass_kernel_b[(n_req, n_kv, triton.cdiv(MP, PT))](
        q, K, block_table, st.n_pages, seq_lens, st.masses, scale,
        q.stride(0), q.stride(1),
        K.stride(0), K.stride(1), K.stride(2),
        block_table.stride(0),
        st.masses.stride(0), st.masses.stride(1), st.masses.stride(2),
        G=G, G_PAD=max(16, triton.next_power_of_2(G)), PAGE=page, D=d,
        PT=PT, num_warps=2)

    if SCORE_MODE == "quad" and mode == 0:
        # OLD QUAD signal (secondary reference): replace the exact-LSE per-head
        # page masses with the Gaussian-MGF quad score (== dynkv_plugin.py).
        # Everything below (COMBINE, abs top-b, sparse decode) is unchanged.
        _quad_overwrite_masses(q, kv_cache, block_table, seq_lens, st, n_req,
                               scale, layer_key)
    elif SCORE_MODE == "clse" and mode == 0:
        # PRODUCTION (headline) CLSE signal: per-head CLSE page score from the
        # validated amass_snap kernels -> st.masses. COMBINE/top-b/decode below
        # are the exact-LSE anchor's, unchanged.
        _clse_overwrite_masses(q, kv_cache, block_table, seq_lens, st, n_req,
                               scale, layer_key)

    if COMBINE and mode == 0:
        # LSE-anchor swappable GQA combine: fold the G per-head EXACT page
        # masses into one shared score (broadcast to all rows) so the fixed-b
        # per-head top-b below selects a SINGLE shared set (exactly b pages).
        _combine_broadcast(st, n_req, COMBINE)

    P_PAD = triton.next_power_of_2(MP)
    S_PAD = triton.next_power_of_2(max(MP - st.win_pages - n_sink_pages, 2))
    _rank_threshold_kernel_b[(n_req, n_kv * G)](
        st.masses, st.probs, st.keepg, st.n_pages, st.n_sel_hi, st.b_fix,
        st.cert, st.ubout, st.exlse, st.covlb, topp_p,
        n_sink_pages, 0.0,
        st.masses.stride(0), MP,
        st.cert.stride(0), st.ubout.stride(0),
        MODE=mode, P_PAD=P_PAD, S_PAD=S_PAD, G=G, CERT=False, GUARD=False,
        COV=False, USE_EXLSE=False, num_warps=16)

    _union_pack_kernel_b[(n_req, n_kv)](
        st.keepg, st.probs, st.page_table, st.page_cnt, st.coverage,
        st.n_pages, st.n_sel_hi, n_sink_pages, MP,
        st.keepg.stride(0), st.page_table.stride(0), st.page_table.stride(1),
        st.page_cnt.stride(0), st.coverage.stride(0),
        G=G, GP=triton.next_power_of_2(G), P_PAD=P_PAD, num_warps=4)


# =========================================================================== #
# v2 SCREEN path (KVCOMP_DYN_SCREEN=1): Stage A over selection-state          #
# metadata (selection_state.py) instead of a full bf16 K scan.               #
#                                                                             #
#   A0 refresh   — selection_state.refresh: (re)build env/int4 for pages     #
#                  finalized since the last step (content-tag invalidation). #
#   A1 screen    — per-(req, kv, page) envelope upper bound                  #
#                  ub = max_g sum_c max(q_gc*lo_c, q_gc*hi_c) * sm_scale     #
#                  over the SELECTABLE region only (finalized, non-sink,     #
#                  non-window pages). 2*d bf16/page/kv-head vs page*d for    #
#                  the full scan: a 16x byte cut at page=32.                 #
#   A1.5 shortlist — per (req, kv): top-(mult*b) pages by ub (value          #
#                  threshold via in-register sort, same trick as             #
#                  _rank_threshold_kernel_b). b = st.b_fix (budget-derived,  #
#                  per request, device-side).                                #
#   A2 rescore   — exact per-(kv, g) page log-masses for                     #
#                  [sinks | shortlist | window] only; sinks + window from    #
#                  bf16 (exact, handles the partial last page), shortlist    #
#                  from int4 keys (KBITS=4) or bf16 (KBITS=16 — bitwise the  #
#                  full-scan mass math). Non-shortlisted pages get -inf      #
#                  masses -> probability 0: nucleus/top-b/union semantics    #
#                  are the full-scan ones on the TRUNCATED distribution.     #
#   A3/A4        — _rank_threshold_kernel_b + _union_pack_kernel_b UNCHANGED.#
#                                                                             #
# All launches are fixed-shape, allocation-free (after the first eager call  #
# which allocates the per-layer side tensors — vLLM warms up eagerly before  #
# any capture) and host-sync-free -> FULL-CUDA-graph safe.                   #
# =========================================================================== #
@triton.jit
def _env_screen_kernel_b(q_ptr, env_ptr, bt_ptr, npg_ptr, nsh_ptr, sl_ptr,
                         ub_ptr, mass_ptr, sm_scale, n_sink,
                         stride_qt, stride_qh, stride_btr,
                         stride_eb, stride_eh, stride_ur, stride_uh,
                         stride_mr, stride_mh, stride_mg,
                         G: tl.constexpr, D2: tl.constexpr,
                         PAGE: tl.constexpr, PTV: tl.constexpr):
    """Vectorized over PTV pages: group-max envelope upper bounds for the
    selectable finalized region (-inf elsewhere), AND seeds st.masses with
    -inf for every valid page (the rescore kernel then only writes the pages
    it actually rescores — no skip-stores, no separate fill launch)."""
    r = tl.program_id(0)
    kh = tl.program_id(1)
    tb = tl.program_id(2)
    n_pages = tl.load(npg_ptr + r)
    if tb * PTV >= n_pages:                      # padded / short request tile
        return
    n_sel_hi = tl.load(nsh_ptr + r)
    seq_len = tl.load(sl_ptr + r)
    offs_p = tb * PTV + tl.arange(0, PTV)
    offs_c = tl.arange(0, D2)
    pmask = offs_p < n_pages
    # selectable AND finalized (env only exists for finalized pages;
    # finalized is implied for window >= 1 page but guard anyway)
    sel = (offs_p >= n_sink) & (offs_p < n_sel_hi) \
        & ((offs_p + 1) * PAGE <= seq_len)
    blks = tl.load(bt_ptr + r * stride_btr + offs_p, mask=pmask,
                   other=0).to(tl.int64)
    ebase = env_ptr + blks[:, None] * stride_eb + kh * stride_eh
    lm = sel[:, None] & (offs_c[None, :] >= 0)
    loA = tl.load(ebase + offs_c[None, :], mask=lm,
                  other=0.0).to(tl.float32)                      # (PTV, D2)
    loB = tl.load(ebase + D2 + offs_c[None, :], mask=lm,
                  other=0.0).to(tl.float32)
    hiA = tl.load(ebase + 2 * D2 + offs_c[None, :], mask=lm,
                  other=0.0).to(tl.float32)
    hiB = tl.load(ebase + 3 * D2 + offs_c[None, :], mask=lm,
                  other=0.0).to(tl.float32)

    qbase = q_ptr + r * stride_qt
    acc = tl.full([PTV], float("-inf"), tl.float32)
    neg = tl.full([PTV], float("-inf"), tl.float32)
    for g in tl.static_range(G):                 # per-head bound, group max
        qA = tl.load(qbase + (kh * G + g) * stride_qh
                     + offs_c).to(tl.float32)                    # (D2,)
        qB = tl.load(qbase + (kh * G + g) * stride_qh + D2
                     + offs_c).to(tl.float32)
        s = tl.sum(tl.maximum(qA[None, :] * loA, qA[None, :] * hiA), axis=1) \
            + tl.sum(tl.maximum(qB[None, :] * loB, qB[None, :] * hiB), axis=1)
        acc = tl.maximum(acc, s)
    ub = tl.where(sel, acc * sm_scale, float("-inf"))
    tl.store(ub_ptr + r * stride_ur + kh * stride_uh + offs_p, ub,
             mask=pmask)
    mbase = mass_ptr + r * stride_mr + kh * stride_mh
    for g in tl.static_range(G):                 # -inf seed for this tile
        tl.store(mbase + g * stride_mg + offs_p, neg, mask=pmask)


@triton.jit
def _i4scan_bound_kernel_b(q_ptr, env_ptr, kq_ptr, bt_ptr, npg_ptr, nsh_ptr,
                           sl_ptr, ub_ptr, mass_ptr, sm_scale, n_sink,
                           stride_qt, stride_qh, stride_btr,
                           stride_eb, stride_eh, stride_qqb, stride_qqh,
                           stride_ur, stride_uh,
                           stride_mr, stride_mh, stride_mg,
                           G: tl.constexpr, G_PAD: tl.constexpr,
                           PAGE: tl.constexpr, D2: tl.constexpr,
                           PT: tl.constexpr):
    """int4-interval MASS bound over all selectable finalized pages (the
    cert-v2 screen; replaces the box envelope screen whose bound was
    measured 16-31 nats loose = never fires on real keys).

    Per page p and head g: s~_g = LSE of the int4-dequant logits (bitwise
    the KBITS=4 rescore math) and the deterministic dequant radius
    eps_g = 0.5 * sm_scale * sum_c |q_gc| * Delta_c  (|q.k - q.k^| <=
    sum_c |q_c| Delta_c / 2 since the env grid rounds each channel to
    Delta_c/2; x1.01 covers the kernel's fp16 grid rounding vs the fp32
    ideal). Then s~_g + eps_g >= true page log-mass — a mass-level bound
    with NO ln(page) LSE slack. Writes st.ub[p] = max_g(s~_g + eps_g)
    (group-max, admissible for every head) and seeds st.masses with -inf
    (the exact bf16 rescore then fills [always | shortlist])."""
    r = tl.program_id(0)
    kh = tl.program_id(1)
    tb = tl.program_id(2)
    n_pages = tl.load(npg_ptr + r)
    if tb * PT >= n_pages:                       # padded / short request tile
        return
    n_sel_hi = tl.load(nsh_ptr + r)
    seq_len = tl.load(sl_ptr + r)
    offs_g = tl.arange(0, G_PAD)
    offs_c = tl.arange(0, D2)
    gmask = offs_g < G
    qbase = q_ptr + r * stride_qt + (kh * G + offs_g)[:, None] * stride_qh
    qA = tl.load(qbase + offs_c[None, :], mask=gmask[:, None],
                 other=0.0).to(tl.float16)                   # (G_PAD, D2)
    qB = tl.load(qbase + (offs_c[None, :] + D2), mask=gmask[:, None],
                 other=0.0).to(tl.float16)
    qAa = tl.abs(qA.to(tl.float32))
    qBa = tl.abs(qB.to(tl.float32))
    ubase = ub_ptr + r * stride_ur + kh * stride_uh
    mbase = mass_ptr + r * stride_mr + kh * stride_mh
    # -inf mass seed for this tile (vectorized; the exact bf16 rescore
    # then fills [always | shortlist])
    offs_pp = tb * PT + tl.arange(0, PT)
    ppm = offs_pp < n_pages
    negv = tl.full([PT], float("-inf"), tl.float32)
    for g in tl.static_range(0, G_PAD):
        if g < G:
            tl.store(mbase + g * stride_mg + offs_pp, negv, mask=ppm)

    for i in tl.range(0, PT, num_stages=3):
        p = tb * PT + i
        pmask = p < n_pages
        sel = (p >= n_sink) & (p < n_sel_hi) & ((p + 1) * PAGE <= seq_len) \
            & pmask
        blk = tl.load(bt_ptr + r * stride_btr + p, mask=pmask,
                      other=0).to(tl.int64)
        # env grid (same values _page_lse_int4 dequants against)
        ebase = env_ptr + blk * stride_eb + kh * stride_eh
        loA = tl.load(ebase + offs_c).to(tl.float32)
        loB = tl.load(ebase + D2 + offs_c).to(tl.float32)
        hiA = tl.load(ebase + 2 * D2 + offs_c).to(tl.float32)
        hiB = tl.load(ebase + 3 * D2 + offs_c).to(tl.float32)
        sA = ((hiA - loA) * (1.0 / 15.0)).to(tl.float16)
        sB = ((hiB - loB) * (1.0 / 15.0)).to(tl.float16)
        zA = loA.to(tl.float16)
        zB = loB.to(tl.float16)
        bts = tl.load(kq_ptr + blk * stride_qqb + kh * stride_qqh
                      + tl.arange(0, PAGE)[:, None] * D2 + offs_c[None, :]
                      ).to(tl.uint16)
        fA = ((bts & 15) | 0x6400).to(tl.float16, bitcast=True) - 1024.0
        fB = ((bts >> 4) | 0x6400).to(tl.float16, bitcast=True) - 1024.0
        kA = fA * sA[None, :] + zA[None, :]
        kB = fB * sB[None, :] + zB[None, :]
        st_ = (tl.dot(qA, tl.trans(kA)).to(tl.float32)
               + tl.dot(qB, tl.trans(kB)).to(tl.float32)) * sm_scale
        m = tl.max(st_, axis=1)
        lse = m + tl.log(tl.sum(tl.exp(st_ - m[:, None]), axis=1))
        eps = 0.5 * sm_scale * 1.01 * (
            tl.sum(qAa * sA.to(tl.float32)[None, :], axis=1)
            + tl.sum(qBa * sB.to(tl.float32)[None, :], axis=1))
        ubp = tl.max(tl.where(gmask, lse + eps, float("-inf")), axis=0)
        tl.store(ubase + p, tl.where(sel, ubp, float("-inf")), mask=pmask)


@triton.jit
def _shortlist_kernel_b(ub_ptr, sm_ptr, sidx_ptr, acnt_ptr, scnt_ptr,
                        uout_ptr, exlse_ptr, npg_ptr, nsh_ptr, b_ptr,
                        n_sink, mult,
                        stride_ur, stride_uh, stride_sr, stride_sh,
                        stride_ir, stride_ih, stride_cr, stride_uor,
                        P_PAD: tl.constexpr, S_PAD: tl.constexpr):
    """Top-(mult*b) by envelope bound + compaction: emits the rescore list
    segmented [always-pages | shortlisted-pages] (each ascending page order
    via cumsum) + both counts, the shortlist telemetry mask, and U_out =
    the largest envelope bound among EXCLUDED pages (-inf when nothing is
    excluded) — the certificate reference for the cert path.
    """
    r = tl.program_id(0)
    kh = tl.program_id(1)
    n_pages = tl.load(npg_ptr + r)
    if n_pages == 0:                             # padded request row
        tl.store(acnt_ptr + r * stride_cr + kh, 0)
        tl.store(scnt_ptr + r * stride_cr + kh, 0)
        tl.store(uout_ptr + r * stride_uor + kh, float("-inf"))
        tl.store(exlse_ptr + r * stride_uor + kh, float("-inf"))
        return
    n_sel_hi = tl.load(nsh_ptr + r)
    b = tl.load(b_ptr + r)
    kshort = tl.minimum(mult * b, n_sel_hi - n_sink)
    offs_p = tl.arange(0, P_PAD)
    pmask = offs_p < n_pages
    ub = tl.load(ub_ptr + r * stride_ur + kh * stride_uh + offs_p,
                 mask=pmask, other=float("-inf"))
    # sort over the SELECTABLE slice [n_sink, n_sel_hi) only (ub = -inf
    # outside it by construction; S_PAD is often half of P_PAD)
    offs_s = tl.arange(0, S_PAD)
    smask = offs_s < (n_sel_hi - n_sink)
    ubs = tl.load(ub_ptr + r * stride_ur + kh * stride_uh + n_sink + offs_s,
                  mask=smask, other=float("-inf"))
    srt = tl.sort(ubs, descending=True)
    keepvec = offs_s < kshort
    tau = tl.min(tl.where(keepvec, srt, float("inf")), axis=0)
    # U_out = first excluded sorted bound (= srt[kshort]; -inf when the
    # shortlist covers everything selectable)
    uout = tl.max(tl.where(offs_s == kshort, srt, float("-inf")), axis=0)
    tl.store(uout_ptr + r * stride_uor + kh, uout)
    # excluded-tail LSE over the sorted bounds: the coverage certificate's
    # denominator term (mass-level for the int4-interval cert; computed
    # unconditionally, consumed only by the cert path's rank launches)
    exv = tl.where((offs_s >= kshort) & smask, srt, float("-inf"))
    exm = tl.max(exv, axis=0)
    exs = tl.where(exm == float("-inf"), 0.0, exm)
    ext = tl.sum(tl.where(exv > float("-inf"), tl.exp(exv - exs), 0.0),
                 axis=0)
    tl.store(exlse_ptr + r * stride_uor + kh,
             tl.where(ext > 0, exs + tl.log(ext), float("-inf")))
    # ub = -inf marks non-selectable pages (screen kernel); tau can be -inf
    # when kshort >= S, so exclude them explicitly (-inf >= -inf is True).
    short = (ub >= tau) & (ub > float("-inf"))
    tl.store(sm_ptr + r * stride_sr + kh * stride_sh + offs_p,
             short.to(tl.int8), mask=pmask)

    # compacted rescore list, segmented [always | shortlisted] (always =
    # sinks + window, incl. the partial last page -> bf16-exact rescore;
    # shortlisted pages are finalized selectable -> int4/bf16 per KBITS).
    # The two sets are disjoint: short ⊆ selectable, alw ∩ selectable = ∅.
    alw = ((offs_p < n_sink) | (offs_p >= n_sel_hi)) & pmask
    na = tl.sum(alw.to(tl.int32), axis=0)
    ibase = sidx_ptr + r * stride_ir + kh * stride_ih
    pos_a = tl.cumsum(alw.to(tl.int32), axis=0)
    tl.store(ibase + (pos_a - 1), offs_p, mask=alw)
    pos_s = na + tl.cumsum(short.to(tl.int32), axis=0)
    tl.store(ibase + (pos_s - 1), offs_p, mask=short)
    tl.store(acnt_ptr + r * stride_cr + kh, na)
    tl.store(scnt_ptr + r * stride_cr + kh,
             tl.sum(short.to(tl.int32), axis=0))


@triton.jit
def _page_lse_bf16(q, k_ptr, blk, kh, p, seq_len, sm_scale,
                   stride_kb, stride_kt, stride_kh,
                   PAGE: tl.constexpr, D: tl.constexpr):
    """Exact bf16 page log-masses — bitwise the _page_mass_kernel_b math."""
    offs_t = tl.arange(0, PAGE)
    offs_d = tl.arange(0, D)
    tok = p * PAGE + offs_t
    tmask = tok < seq_len
    k = tl.load(k_ptr + blk * stride_kb + kh * stride_kh
                + offs_t[:, None] * stride_kt + offs_d[None, :],
                mask=tmask[:, None], other=0.0)              # (PAGE, D)
    s = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale    # (G_PAD, PAGE)
    s = tl.where(tmask[None, :], s, float("-inf"))
    m = tl.max(s, axis=1)
    return m + tl.log(tl.sum(tl.exp(s - m[:, None]), axis=1))


@triton.jit
def _page_lse_int4(qA, qB, env_ptr, kq_ptr, blk, kh, sm_scale,
                   stride_eb, stride_eh, stride_qb, stride_qh,
                   PAGE: tl.constexpr, D2: tl.constexpr):
    """Page log-masses from int4 keys, dequantized against env (zp = lo,
    scale = (hi-lo)/15 re-derived from the stored bf16 lo/hi — the exact
    quantization grid selection_state used at build time).

    k-side dequant in fp16 via the mantissa-OR trick — no int->float
    conversion instructions: a nibble n in [0,16) satisfies
    fp16(0x6400 | n) == 1024 + n exactly (ulp = 1 at 2^10), so
    k-hat = (bitcast(n | 0x6400) - 1024) * scale + lo with full-rate
    AND/SHR/OR + fp16 SUB/FMA only. fp16 (10-bit mantissa) keeps k-hat
    within one fp16 ulp of the fp32 quant grid — screen-grade numerics.
    qA/qB are the fp16 query halves (G_PAD, D2)."""
    offs_t = tl.arange(0, PAGE)
    offs_c = tl.arange(0, D2)
    ebase = env_ptr + blk * stride_eb + kh * stride_eh
    loA = tl.load(ebase + offs_c).to(tl.float32)
    loB = tl.load(ebase + D2 + offs_c).to(tl.float32)
    hiA = tl.load(ebase + 2 * D2 + offs_c).to(tl.float32)
    hiB = tl.load(ebase + 3 * D2 + offs_c).to(tl.float32)
    sA = ((hiA - loA) * (1.0 / 15.0)).to(tl.float16)
    sB = ((hiB - loB) * (1.0 / 15.0)).to(tl.float16)
    zA = loA.to(tl.float16)
    zB = loB.to(tl.float16)
    bts = tl.load(kq_ptr + blk * stride_qb + kh * stride_qh
                  + offs_t[:, None] * D2 + offs_c[None, :]).to(tl.uint16)
    fA = ((bts & 15) | 0x6400).to(tl.float16, bitcast=True) - 1024.0
    fB = ((bts >> 4) | 0x6400).to(tl.float16, bitcast=True) - 1024.0
    kA = fA * sA[None, :] + zA[None, :]                      # (PAGE, D2)
    kB = fB * sB[None, :] + zB[None, :]
    s = (tl.dot(qA, tl.trans(kA)).to(tl.float32)
         + tl.dot(qB, tl.trans(kB)).to(tl.float32)) * sm_scale
    m = tl.max(s, axis=1)                        # finalized page: all valid
    return m + tl.log(tl.sum(tl.exp(s - m[:, None]), axis=1))


@triton.jit
def _cert_fallback_mass_kernel_b(q_ptr, k_ptr, bt_ptr, cert_ptr,
                                 npg_ptr, sl_ptr, mass_ptr, sm_scale,
                                 stride_qt, stride_qh,
                                 stride_kb, stride_kt, stride_kh,
                                 stride_btr, stride_certr,
                                 stride_mr, stride_mh, stride_mg,
                                 G: tl.constexpr, G_PAD: tl.constexpr,
                                 PAGE: tl.constexpr, D: tl.constexpr,
                                 PT: tl.constexpr):
    """Cert-path fallback: FULL exact rescan of every (req, kv) group with
    at least one uncertified head — restores the full-scan masses for that
    group so the guarded re-rank reproduces the full-scan selection
    exactly. With cert-rate ~1 every program exits on the flag read."""
    r = tl.program_id(0)
    kh = tl.program_id(1)
    tb = tl.program_id(2)
    cmin = tl.load(cert_ptr + r * stride_certr + kh * G)
    for gg in tl.static_range(1, G):
        cmin = tl.minimum(cmin,
                          tl.load(cert_ptr + r * stride_certr + kh * G + gg))
    if cmin > 0:                                 # all heads certified
        return
    n_pages = tl.load(npg_ptr + r)
    if tb * PT >= n_pages:                       # padded / short request tile
        return
    seq_len = tl.load(sl_ptr + r)
    offs_g = tl.arange(0, G_PAD)
    offs_d = tl.arange(0, D)
    gmask = offs_g < G
    q = tl.load(q_ptr + r * stride_qt
                + (kh * G + offs_g)[:, None] * stride_qh + offs_d[None, :],
                mask=gmask[:, None], other=0.0)
    mbase = mass_ptr + r * stride_mr + kh * stride_mh
    for i in tl.range(0, PT, num_stages=2):
        pp = tb * PT + i
        pmask = pp < n_pages
        blk = tl.load(bt_ptr + r * stride_btr + pp, mask=pmask, other=0
                      ).to(tl.int64)
        lse = _page_lse_bf16(q, k_ptr, blk, kh, pp, seq_len, sm_scale,
                             stride_kb, stride_kt, stride_kh, PAGE=PAGE, D=D)
        tl.store(mbase + offs_g * stride_mg + pp, lse, mask=gmask & pmask)


@triton.jit
def _rescore_bf16_kernel_b(q_ptr, k_ptr, bt_ptr, sidx_ptr, acnt_ptr,
                           scnt_ptr, sl_ptr, mass_ptr, sm_scale,
                           stride_qt, stride_qh,
                           stride_kb, stride_kt, stride_kh,
                           stride_btr, stride_ir, stride_ih, stride_cr,
                           stride_mr, stride_mh, stride_mg,
                           G: tl.constexpr, G_PAD: tl.constexpr,
                           PAGE: tl.constexpr, D: tl.constexpr,
                           PT: tl.constexpr, ALL: tl.constexpr):
    """Exact bf16 page log-masses (bitwise the full-scan math, incl. the
    partial-page seq_len mask) over the compacted list: entries [0, alwcnt)
    (ALL=False: sinks + window only, the KBITS=4 companion) or
    [0, alwcnt + shortcnt) (ALL=True: the KBITS=16 whole rescore)."""
    r = tl.program_id(0)
    kh = tl.program_id(1)
    tb = tl.program_id(2)
    cnt = tl.load(acnt_ptr + r * stride_cr + kh)  # 0 for padded request rows
    if ALL:
        cnt += tl.load(scnt_ptr + r * stride_cr + kh)
    if tb * PT >= cnt:
        return
    seq_len = tl.load(sl_ptr + r)
    offs_g = tl.arange(0, G_PAD)
    offs_d = tl.arange(0, D)
    gmask = offs_g < G
    q = tl.load(q_ptr + r * stride_qt
                + (kh * G + offs_g)[:, None] * stride_qh + offs_d[None, :],
                mask=gmask[:, None], other=0.0)              # (G_PAD, D) bf16
    mbase = mass_ptr + r * stride_mr + kh * stride_mh
    ibase = sidx_ptr + r * stride_ir + kh * stride_ih

    for i in tl.range(0, PT, num_stages=2):
        j = tb * PT + i
        jmask = j < cnt
        p = tl.load(ibase + j, mask=jmask, other=0)
        blk = tl.load(bt_ptr + r * stride_btr + p, mask=jmask,
                      other=0).to(tl.int64)
        lse = _page_lse_bf16(q, k_ptr, blk, kh, p, seq_len, sm_scale,
                             stride_kb, stride_kt, stride_kh, PAGE=PAGE, D=D)
        tl.store(mbase + offs_g * stride_mg + p, lse, mask=gmask & jmask)


@triton.jit
def _rescore_int4_kernel_b(q_ptr, env_ptr, kq_ptr, bt_ptr, sidx_ptr,
                           acnt_ptr, scnt_ptr, mass_ptr, sm_scale,
                           stride_qt, stride_qh,
                           stride_eb, stride_eh, stride_qqb, stride_qqh,
                           stride_btr, stride_ir, stride_ih, stride_cr,
                           stride_mr, stride_mh, stride_mg,
                           G: tl.constexpr, G_PAD: tl.constexpr,
                           PAGE: tl.constexpr, D2: tl.constexpr,
                           PT: tl.constexpr, NS: tl.constexpr):
    """int4 page log-masses over compacted entries [alwcnt, alwcnt+shortcnt)
    — branch-free (masked tail), software-pipelined. Shortlisted pages are
    finalized, so no seq_len masking is needed."""
    r = tl.program_id(0)
    kh = tl.program_id(1)
    tb = tl.program_id(2)
    ns = tl.load(scnt_ptr + r * stride_cr + kh)   # 0 for padded request rows
    if tb * PT >= ns:
        return
    na = tl.load(acnt_ptr + r * stride_cr + kh)
    offs_g = tl.arange(0, G_PAD)
    offs_c = tl.arange(0, D2)
    gmask = offs_g < G
    qbase = q_ptr + r * stride_qt + (kh * G + offs_g)[:, None] * stride_qh
    qA = tl.load(qbase + offs_c[None, :], mask=gmask[:, None],
                 other=0.0).to(tl.float16)                   # (G_PAD, D2)
    qB = tl.load(qbase + (offs_c[None, :] + D2), mask=gmask[:, None],
                 other=0.0).to(tl.float16)
    mbase = mass_ptr + r * stride_mr + kh * stride_mh
    ibase = sidx_ptr + r * stride_ir + kh * stride_ih + na

    for i in tl.range(0, PT, num_stages=NS):
        j = tb * PT + i
        jmask = j < ns
        p = tl.load(ibase + j, mask=jmask, other=0)
        blk = tl.load(bt_ptr + r * stride_btr + p, mask=jmask,
                      other=0).to(tl.int64)
        lse = _page_lse_int4(qA, qB, env_ptr, kq_ptr, blk, kh, sm_scale,
                             stride_eb, stride_eh, stride_qqb, stride_qqh,
                             PAGE=PAGE, D2=D2)
        tl.store(mbase + offs_g * stride_mg + p, lse, mask=gmask & jmask)


_SCREEN_DEAD = False     # OOM / missing module -> announced full-scan fallback


def _select_pages_batched_screen(q, kv_cache, block_table, seq_lens, st,
                                 n_req, scale, mode, topp_p, n_sink_pages,
                                 mult, kbits):
    """Screened batched Stage A: 6 fixed-shape launches (refresh, screen,
    shortlist, rescore, rank, union). Same outputs/contract as the full-scan
    select_pages_batched; selection is over the envelope-shortlisted subset.
    """
    global _SCREEN_DEAD
    assert kbits in (4, 16), kbits
    K, _ = _kv_views(kv_cache)
    _, page, n_kv, d = K.shape
    meta = None
    if _selstate is not None and not _SCREEN_DEAD:
        meta = _selstate.get_meta(K, need_kq=(kbits == 4))
    if meta is None:
        if not _SCREEN_DEAD:
            _SCREEN_DEAD = True
            print("[select_pages] screen state unavailable -> full-scan path",
                  flush=True)
        return select_pages_batched(q, kv_cache, block_table, seq_lens, st,
                                    n_req, scale, mode, topp_p, n_sink_pages,
                                    screen=False)
    _selstate.refresh(meta, K, block_table, seq_lens, n_req)

    G = st.G
    MP = st.max_pages
    PT = 4
    PTV = 16
    G_PAD = max(16, triton.next_power_of_2(G))
    _env_screen_kernel_b[(n_req, n_kv, triton.cdiv(MP, PTV))](
        q, meta.env, block_table, st.n_pages, st.n_sel_hi, seq_lens,
        st.ub, st.masses, scale, n_sink_pages,
        q.stride(0), q.stride(1), block_table.stride(0),
        meta.env.stride(0), meta.env.stride(1),
        st.ub.stride(0), st.ub.stride(1),
        st.masses.stride(0), st.masses.stride(1), st.masses.stride(2),
        G=G, D2=d // 2, PAGE=page, PTV=PTV, num_warps=4)

    P_PAD = triton.next_power_of_2(MP)
    S_PAD = triton.next_power_of_2(max(MP - st.win_pages - n_sink_pages, 2))
    _shortlist_kernel_b[(n_req, n_kv)](
        st.ub, st.shortmask, st.shortidx, st.alwcnt, st.shortcnt, st.ubout,
        st.exlse, st.n_pages, st.n_sel_hi, st.b_fix, n_sink_pages, mult,
        st.ub.stride(0), st.ub.stride(1),
        st.shortmask.stride(0), st.shortmask.stride(1),
        st.shortidx.stride(0), st.shortidx.stride(1), st.shortcnt.stride(0),
        st.ubout.stride(0), P_PAD=P_PAD, S_PAD=S_PAD, num_warps=8)

    # A2: bf16-exact rescore of [sinks | window] (+ shortlist when KBITS=16).
    # ALL=False touches only the alwcnt <= sinks + window (+ partial page)
    # head of the list: bound the grid by that host constant instead of MP
    # (the MP-sized grid was ~98% immediately-exiting programs).
    n_alw_max = min(MP, n_sink_pages + st.win_pages + 1)
    _rescore_bf16_kernel_b[(n_req, n_kv,
                            triton.cdiv(MP if kbits == 16 else n_alw_max,
                                        PT))](
        q, K, block_table, st.shortidx, st.alwcnt, st.shortcnt, seq_lens,
        st.masses, scale,
        q.stride(0), q.stride(1),
        K.stride(0), K.stride(1), K.stride(2),
        block_table.stride(0),
        st.shortidx.stride(0), st.shortidx.stride(1), st.shortcnt.stride(0),
        st.masses.stride(0), st.masses.stride(1), st.masses.stride(2),
        G=G, G_PAD=G_PAD, PAGE=page, D=d, PT=PT, ALL=(kbits == 16),
        num_warps=2)
    if kbits == 4:                               # int4 rescore of shortlist
        # hand-CUDA path first (one warp per page; HANDOFF_V2 §3 item 5):
        # the Triton kernel is issue-rate-bound at ~480 page-visits/us;
        # the CUDA mapping reaches the byte roofline. Triton fallback when
        # the extension is off (KVCOMP_DYN_I4CUDA=0) or failed to build.
        if not (_i4cuda is not None
                and _i4cuda.rescore(q, meta, block_table, st, n_req, n_kv,
                                    d, scale)):
            # W=1/NS=3 swept best: the (16, d/2) tile makes extra warps
            # pure partitioning overhead (87 -> 53 us at bs4/32K/mult8)
            _rescore_int4_kernel_b[(n_req, n_kv, triton.cdiv(MP, PT))](
                q, meta.env, meta.kq, block_table, st.shortidx,
                st.alwcnt, st.shortcnt, st.masses, scale,
                q.stride(0), q.stride(1),
                meta.env.stride(0), meta.env.stride(1),
                meta.kq.stride(0), meta.kq.stride(1),
                block_table.stride(0),
                st.shortidx.stride(0), st.shortidx.stride(1),
                st.shortcnt.stride(0),
                st.masses.stride(0), st.masses.stride(1),
                st.masses.stride(2),
                G=G, G_PAD=G_PAD, PAGE=page, D2=d // 2, PT=PT, NS=3,
                num_warps=1)

    # A3/A4: nucleus/top-b + union/pack — UNCHANGED full-scan kernels.
    _rank_threshold_kernel_b[(n_req, n_kv * G)](
        st.masses, st.probs, st.keepg, st.n_pages, st.n_sel_hi, st.b_fix,
        st.cert, st.ubout, st.exlse, st.covlb, topp_p,
        n_sink_pages, 0.0,
        st.masses.stride(0), MP,
        st.cert.stride(0), st.ubout.stride(0),
        MODE=mode, P_PAD=P_PAD, S_PAD=S_PAD, G=G, CERT=False, GUARD=False,
        COV=False, USE_EXLSE=False, num_warps=16)

    _union_pack_kernel_b[(n_req, n_kv)](
        st.keepg, st.probs, st.page_table, st.page_cnt, st.coverage,
        st.n_pages, st.n_sel_hi, n_sink_pages, MP,
        st.keepg.stride(0), st.page_table.stride(0), st.page_table.stride(1),
        st.page_cnt.stride(0), st.coverage.stride(0),
        G=G, GP=triton.next_power_of_2(G), P_PAD=P_PAD, num_warps=4)


# =========================================================================== #
# CERTIFIED int4-interval-pruned fixed-b selection (KVCOMP_DYN_CERT=1,       #
# mode 0) — cert-v2.                                                          #
#                                                                             #
# Lossless BY CONSTRUCTION: the per-head deterministic certificate            #
#   tau_g (b-th best EXACT rescored mass) > U_out                             #
# where U_out = best excluded int4-interval MASS bound                        #
#   ub(p) = max_g [ LSE(int4-dequant logits of p) + eps_g(p) ],               #
#   eps_g(p) = 0.5 * scale * 1.01 * sum_c |q_gc| Delta_c(p)                   #
# (each channel of the env grid rounds by <= Delta_c/2, so ub(p) >= true     #
# page log-mass — a mass-level bound, no ln(page) LSE slack). Any excluded   #
# p: mass <= ub <= U_out < tau, and tau-ties provably live in the            #
# shortlist. The box-envelope bound this replaced was MEASURED 16-31 nats    #
# loose on real keys (never fires); the int4 interval is 1.15-2.4 nats and   #
# fires at 0.3-0.9/head (set / coverage) — CERT_BOUNDS_RESEARCH.md §6-7.     #
# Also emits st.covlb: a SOUND per-head coverage lower bound                  #
#   cov_g = sigma( LSE(exact kept ∪ always) − LSE(exact rescored-not-kept    #
#   ∪ excluded-bounds) ) — the coverage certificate (fires 0.61-0.80/head    #
# at p=.90 on real keys; the adaptive grow-until-certified mode's signal).   #
# Every (req, kv) group with ANY uncertified head is fully rescanned and     #
# re-ranked — so the produced sets equal the full scan's on EVERY input,     #
# certificate rate only moves the LATENCY. All launches fixed-shape,         #
# sync-free, FULL-cudagraph-safe. This is the production realization of the  #
# paper's exactness certificate (Lemma/Prop in paper/sec23_dynkv.tex).       #
# =========================================================================== #
_CERT_DEAD = False


def _select_pages_batched_cert(q, kv_cache, block_table, seq_lens, st,
                               n_req, scale, topp_p, n_sink_pages, mult):
    """Certified fixed-b Stage A: 7 fixed-shape launches (refresh, screen,
    shortlist+U_out, exact rescore, rank+cert, predicated fallback rescan,
    guarded re-rank) + union. Sets identical to the full scan, always."""
    global _CERT_DEAD
    K, _ = _kv_views(kv_cache)
    _, page, n_kv, d = K.shape
    meta = None
    if _selstate is not None and not _CERT_DEAD:
        meta = _selstate.get_meta(K, need_kq=True)
    if meta is None:
        if not _CERT_DEAD:
            _CERT_DEAD = True
            print("[select_pages] cert state unavailable -> full-scan path",
                  flush=True)
        return select_pages_batched(q, kv_cache, block_table, seq_lens, st,
                                    n_req, scale, 0, topp_p, n_sink_pages,
                                    screen=False, cert=False)
    _selstate.refresh(meta, K, block_table, seq_lens, n_req)

    G = st.G
    MP = st.max_pages
    PT = 4
    G_PAD = max(16, triton.next_power_of_2(G))
    P_PAD = triton.next_power_of_2(MP)
    S_max = max(MP - st.win_pages - n_sink_pages, 2)
    S_PAD = triton.next_power_of_2(S_max)

    # A1 (cert-v2): int4-interval MASS bounds for all selectable pages
    # (+ -inf mass seed). Replaces the box envelope screen: measured on
    # real Qwen3-4B keys the box bound is 16-31 nats loose (certificate
    # NEVER fires) while the int4 interval is 1.15-2.4 nats; rotation was
    # measured a no-op — see ours_doc/CERT_BOUNDS_RESEARCH.md §6/§7.
    _i4scan_bound_kernel_b[(n_req, n_kv, triton.cdiv(MP, PT))](
        q, meta.env, meta.kq, block_table, st.n_pages, st.n_sel_hi,
        seq_lens, st.ub, st.masses, scale, n_sink_pages,
        q.stride(0), q.stride(1), block_table.stride(0),
        meta.env.stride(0), meta.env.stride(1),
        meta.kq.stride(0), meta.kq.stride(1),
        st.ub.stride(0), st.ub.stride(1),
        st.masses.stride(0), st.masses.stride(1), st.masses.stride(2),
        G=G, G_PAD=G_PAD, PAGE=page, D2=d // 2, PT=PT, num_warps=1)

    # A1.5: top-(mult*b) shortlist by bound + U_out certificate reference
    _shortlist_kernel_b[(n_req, n_kv)](
        st.ub, st.shortmask, st.shortidx, st.alwcnt, st.shortcnt, st.ubout,
        st.exlse, st.n_pages, st.n_sel_hi, st.b_fix, n_sink_pages, mult,
        st.ub.stride(0), st.ub.stride(1),
        st.shortmask.stride(0), st.shortmask.stride(1),
        st.shortidx.stride(0), st.shortidx.stride(1), st.shortcnt.stride(0),
        st.ubout.stride(0), P_PAD=P_PAD, S_PAD=S_PAD, num_warps=8)

    # A2: EXACT bf16 rescore of [sinks | window | shortlist] (bitwise the
    # full-scan mass math); grid bounded by the worst-case list length
    n_list_max = min(MP, n_sink_pages + st.win_pages + 1
                     + mult * math.ceil(st.budget_b * S_max))
    _rescore_bf16_kernel_b[(n_req, n_kv, triton.cdiv(n_list_max, PT))](
        q, K, block_table, st.shortidx, st.alwcnt, st.shortcnt, seq_lens,
        st.masses, scale,
        q.stride(0), q.stride(1),
        K.stride(0), K.stride(1), K.stride(2),
        block_table.stride(0),
        st.shortidx.stride(0), st.shortidx.stride(1), st.shortcnt.stride(0),
        st.masses.stride(0), st.masses.stride(1), st.masses.stride(2),
        G=G, G_PAD=G_PAD, PAGE=page, D=d, PT=PT, ALL=True, num_warps=2)

    # A3: rank on the truncated masses + certificate verdicts
    _rank_threshold_kernel_b[(n_req, n_kv * G)](
        st.masses, st.probs, st.keepg, st.n_pages, st.n_sel_hi, st.b_fix,
        st.cert, st.ubout, st.exlse, st.covlb, topp_p,
        n_sink_pages, 0.0,
        st.masses.stride(0), MP,
        st.cert.stride(0), st.ubout.stride(0),
        MODE=0, P_PAD=P_PAD, S_PAD=S_PAD, G=G, CERT=True, GUARD=False,
        COV=True, USE_EXLSE=True, num_warps=16)

    # A3.5: predicated FULL rescan of uncertified (req, kv) groups (exits on
    # the flag read when certified — the common case)
    _cert_fallback_mass_kernel_b[(n_req, n_kv, triton.cdiv(MP, 16))](
        q, K, block_table, st.cert, st.n_pages, seq_lens, st.masses, scale,
        q.stride(0), q.stride(1),
        K.stride(0), K.stride(1), K.stride(2),
        block_table.stride(0), st.cert.stride(0),
        st.masses.stride(0), st.masses.stride(1), st.masses.stride(2),
        G=G, G_PAD=G_PAD, PAGE=page, D=d, PT=16, num_warps=2)

    # A3.75: guarded re-rank of the rescanned groups (certified groups exit)
    _rank_threshold_kernel_b[(n_req, n_kv * G)](
        st.masses, st.probs, st.keepg, st.n_pages, st.n_sel_hi, st.b_fix,
        st.cert, st.ubout, st.exlse, st.covlb, topp_p,
        n_sink_pages, 0.0,
        st.masses.stride(0), MP,
        st.cert.stride(0), st.ubout.stride(0),
        MODE=0, P_PAD=P_PAD, S_PAD=S_PAD, G=G, CERT=False, GUARD=True,
        COV=True, USE_EXLSE=False, num_warps=16)

    # A4: union/pack — unchanged
    _union_pack_kernel_b[(n_req, n_kv)](
        st.keepg, st.probs, st.page_table, st.page_cnt, st.coverage,
        st.n_pages, st.n_sel_hi, n_sink_pages, MP,
        st.keepg.stride(0), st.page_table.stride(0), st.page_table.stride(1),
        st.page_cnt.stride(0), st.coverage.stride(0),
        G=G, GP=triton.next_power_of_2(G), P_PAD=P_PAD, num_warps=4)


# =========================================================================== #
# CONSERVED-TOTAL reallocation (KVCOMP_DYN_ABS_TRANSFER=1 + BUDGET_ABS>0,    #
# mode 0): global greedy over per-head page probabilities at a fixed TOTAL   #
# of K_total = ABS * n_kv * G picks per (request, layer). One torch.topk     #
# (fixed shapes, out= into persistent buffers -> allocation-free, FULL-     #
# cudagraph-safe) yields the shared threshold tau; heads keep probs >= tau. #
# Sinks + window remain always-attended ON TOP (same convention as the      #
# rigid ABS mode, so the two arms are pick-conserved comparable).           #
# =========================================================================== #
def _select_pages_batched_transfer(q, kv_cache, block_table, seq_lens, st,
                                   n_req, scale, n_sink_pages, abs_pages):
    K, _ = _kv_views(kv_cache)
    page, n_kv = K.shape[1], K.shape[2]
    d = K.shape[3]
    G = st.G
    MP = st.max_pages
    k_total = min(abs_pages * n_kv * G, n_kv * G * MP)

    # lazy persistent buffers (first eager call precedes any capture)
    if getattr(st, "probsel", None) is None or st.tk_vals.shape[1] != k_total:
        st.probsel = torch.zeros(st.max_reqs, n_kv, G, MP,
                                 device=st.masses.device, dtype=torch.float32)
        st.tk_vals = torch.empty(st.max_reqs, k_total,
                                 device=st.masses.device, dtype=torch.float32)
        st.tk_idx = torch.empty(st.max_reqs, k_total,
                                device=st.masses.device, dtype=torch.int64)
        st.tau = torch.zeros(st.max_reqs, device=st.masses.device,
                             dtype=torch.float32)

    PT = 4
    _page_mass_kernel_b[(n_req, n_kv, triton.cdiv(MP, PT))](
        q, K, block_table, st.n_pages, seq_lens, st.masses, scale,
        q.stride(0), q.stride(1),
        K.stride(0), K.stride(1), K.stride(2),
        block_table.stride(0),
        st.masses.stride(0), st.masses.stride(1), st.masses.stride(2),
        G=G, G_PAD=max(16, triton.next_power_of_2(G)), PAGE=page, D=d,
        PT=PT, num_warps=2)

    P_PAD = triton.next_power_of_2(MP)
    _softmax_probsel_kernel_b[(n_req, n_kv * G)](
        st.masses, st.probs, st.probsel, st.n_pages, st.n_sel_hi,
        n_sink_pages, st.masses.stride(0), MP, P_PAD=P_PAD, num_warps=8)

    # shared threshold: K_total-th largest selectable prob per request
    flat = st.probsel[:n_req].reshape(n_req, -1)
    torch.topk(flat, k_total, dim=1,
               out=(st.tk_vals[:n_req], st.tk_idx[:n_req]))
    st.tau[:n_req].copy_(st.tk_vals[:n_req, -1])

    _keep_by_tau_kernel_b[(n_req, n_kv * G)](
        st.probsel, st.keepg, st.tau, st.n_pages,
        st.masses.stride(0), MP, P_PAD=P_PAD, num_warps=8)

    _union_pack_kernel_b[(n_req, n_kv)](
        st.keepg, st.probs, st.page_table, st.page_cnt, st.coverage,
        st.n_pages, st.n_sel_hi, n_sink_pages, MP,
        st.keepg.stride(0), st.page_table.stride(0), st.page_table.stride(1),
        st.page_cnt.stride(0), st.coverage.stride(0),
        G=G, GP=triton.next_power_of_2(G), P_PAD=P_PAD, num_warps=4)
