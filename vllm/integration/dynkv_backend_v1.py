"""DynKV v1: a REAL vLLM 0.24 attention backend (replaces the v0 monkeypatch).

Loaded as a vLLM general plugin (entry point `dynkv = dynkv_backend_v1:register`,
materialized into the site dir by run_longbench_vllm.ensure_plugin(backend="v1")).
register() patches CudaPlatform.get_attn_backend_cls so that whenever vLLM
would pick the FlashAttention backend it gets DynKVAttentionBackend instead —
a subclass, so every non-decode path (prefill, mixed batches, cascade,
encoder, profiling run) inherits the stock FA behavior unchanged.

Decode semantics (pure single-token decode steps, max_query_len == 1):
  * REAL-KERNEL path (if vllm.kernels.select_pages / vllm.kernels.sparse_decode
    import — the kernel files are copied into the site's vllm/kernels/ by
    ensure_plugin): per request, per layer
        select_pages(...)  -> per-KV-head page tables (fixed-b or topp+kvunion)
        sparse_paged_decode(...) -> attention over selected pages only
    The parent dense forward is SKIPPED (the 2x decode-compute recovery).
  * EAGER-FALLBACK path (kernels absent/failing, or KVCOMP_DYN_FORCE_EAGER=1):
    v0 dense-then-overwrite semantics, generalized to batch>1: the parent
    dense FA forward runs first, then each request's output row is
    recomputed with per-(KV-head, page) exact selection and overwritten.

v2 (default): FUSED BATCHED decode — one launch per pipeline stage for the
WHOLE decode batch (select_pages_batched: 3 launches; sparse_paged_decode_
batched: 2), all shapes fixed from engine maxima, per-request dynamics
(seq_len, n_pages, b) read from persistent device buffers refreshed once per
step by the metadata builder. The builder declares
AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE, so under the default
FULL_AND_PIECEWISE compilation mode pure-decode batches replay as FULL CUDA
graphs (attention INSIDE the graph, zero python per step); mixed
prefill+decode batches stay PIECEWISE and delegate wholesale to the stock FA
path (max_query_len > 1). Short-context requests (n_selectable <= 1) degrade
in-kernel to attend-ALL-pages (exact), so there is no per-request host logic.

v1 (KVCOMP_DYN_V1_LOOP=1, A/B reference): per-request python loop, 3 host
launches per request per layer, AttentionCGSupport.NEVER -> PIECEWISE only
(attention eager between graph pieces).

Config via env (read at import in every process; set BEFORE engine start):
  KVCOMP_DYN_DISABLE=1        -> plugin inert (FullKV reference line)
  KVCOMP_DYN_BUDGET=0.10      -> fixed per-step page budget (1 - cr)
  KVCOMP_DYN_TOPP=0.95        -> nucleus coverage target (TABLE=topp)
  KVCOMP_DYN_TABLE=qhead      -> qhead|kvunion|kvshared|topp|layershared
                                 (kernel path: topp -> mode 1, else mode 0)
  KVCOMP_DYN_WINDOW_PAGES=4   -> always-attended recent pages
  KVCOMP_DYN_SINK_PAGES=1     -> always-attended leading pages
  KVCOMP_DYN_FORCE_EAGER=1    -> never use the Triton kernels (debug)
  KVCOMP_DYN_V1_LOOP=1        -> v1 per-request loop path (A/B; no full CG)
  KVCOMP_DYN_READS_LOG=N      -> every N decode steps, log the realized
                                 read fraction (page_cnt/n_pages batch
                                 mean; host sync — debug only). Alias
                                 KVCOMP_READS_LOG survives bench_serve's
                                 env scrub.

DRAM tier (P1, VALUES-COLD; vllm/DRAM_TIER.md; kernels in
vllm/kernels/dram_tier.py). v1 semantics: the engine cache is left intact
(V half still allocated in VRAM = mirror mode, so every fallback path is
bitwise-correct); V bits are ALSO kept in a pinned device-mapped host pool,
decode winner V pages are gathered into a VRAM hot buffer by the P0
miss-diff/LRU/gather kernels, and Stage B reads V through the hot buffer.
Realized VRAM savings (dropping the engine V half) is P2; this path measures
the serving mechanics, hit rate and PCIe traffic honestly.
  KVCOMP_DYN_DRAM=1            -> enable (needs the v2 batched kernel path)
  KVCOMP_DYN_DRAM=2            -> P2: K-ONLY ENGINE CACHE (realized VRAM
                                  saving). Attention.get_kv_cache_spec is
                                  patched to head_size_v=0 (num_gpu_blocks
                                  ~doubles at the same utilization), the
                                  engine cache shape becomes (nb, 1, page,
                                  n_kv, d), V is written to a bounded
                                  VRAM staging pool and flushed to the P1
                                  pinned pool at page-finalize; decode V is
                                  served hot-buffer/staged/pinned, prefill
                                  attention becomes gather + one contiguous
                                  FA varlen call (see dram_tier.py P2 and
                                  vllm/DRAM_TIER.md). Incompatible with
                                  FORCE_EAGER / V1_LOOP.
  KVCOMP_DYN_DRAM_VBLOCKS=0    -> P2 staging-pool blocks (0 = auto:
                                  2*max_pages + 4*max_reqs)
  KVCOMP_DYN_DRAM_SLOTS=2048   -> hot-buffer slots per (layer, kv-head)
  KVCOMP_DYN_DRAM_MAX_POOL_GB  -> pinned-pool cap, default 80 (pool rows =
                                  engine num_gpu_blocks: use
                                  num_gpu_blocks_override to bound it)
  KVCOMP_DYN_DRAM_PREMIRROR=0  -> disable the prefill engine->pool mirror
                                  (lazy write-through at first miss remains)
  KVCOMP_DYN_DRAM_LOG_EVERY=N  -> print tier telemetry deltas every N decode
                                  steps (default 2000; 0 = only at exit)
"""
from __future__ import annotations

import atexit
import math
import os
import traceback

import torch

_APPLIED = False
_DISABLE = bool(os.environ.get("KVCOMP_DYN_DISABLE"))

BUDGET = float(os.environ.get("KVCOMP_DYN_BUDGET", "0.10"))
TOPP = float(os.environ.get("KVCOMP_DYN_TOPP", "0.95"))
TABLE = os.environ.get("KVCOMP_DYN_TABLE", "qhead")
WIN_PAGES = int(os.environ.get("KVCOMP_DYN_WINDOW_PAGES", "4"))
# ABSOLUTE per-(layer, KV-head) selected-page budget (ThinKV-style token
# ownership; 0 = off -> fractional KVCOMP_DYN_BUDGET). Alias survives
# bench_serve's env scrub.
BUDGET_ABS = int(os.environ.get("KVCOMP_DYN_BUDGET_ABS")
                 or os.environ.get("KVCOMP_BUDGET_ABS") or "0")
SINK_PAGES = int(os.environ.get("KVCOMP_DYN_SINK_PAGES", "1"))
FORCE_EAGER = bool(os.environ.get("KVCOMP_DYN_FORCE_EAGER"))
V1_LOOP = bool(os.environ.get("KVCOMP_DYN_V1_LOOP"))
# PRODUCTION QUAD signal (scratch_locks_quad_anchor): swap the exact-LSE Stage-A
# masses for the Gaussian-MGF quad score inside select_pages_batched. Torch eigh
# => NOT cuda-graph-safe: the quad sweep MUST run enforce_eager. lse (default)
# leaves the batched path byte-identical to the anchor.
SCORE = os.environ.get("KVCOMP_DYN_SCORE", "lse")
# TANGENT proposer (E19/E20): propose-(SL*b) pages from per-page tangent
# planes of the LSE field at streaming k-means query prototypes; exact
# rescore within the shortlist (pmass outside -> -inf). Eager path only.
TAN_M = int(os.environ.get("KVCOMP_DYN_TANGENT", "0"))
TAN_SL = float(os.environ.get("KVCOMP_DYN_SL", "2.0"))
TAN_REFRESH = int(os.environ.get("KVCOMP_DYN_TREFRESH", "64"))
TAN_INT8 = os.environ.get("KVCOMP_DYN_TAN_INT8", "1") == "1"
TAN_QBUF = int(os.environ.get("KVCOMP_DYN_TAN_QBUF", "512"))
_TAN_CACHE: dict = {}
_TAN_STAT = {"in": 0, "tot": 0}


def _tan_dump() -> None:
    if _TAN_STAT["tot"]:
        print(f"[dynkv_tangent] shortlist containment "
              f"{_TAN_STAT['in']/_TAN_STAT['tot']:.4f} "
              f"over {_TAN_STAT['tot']} units", flush=True)


atexit.register(_tan_dump)


def _tan_kmeans(X, m, iters=6):
    n = X.shape[0]
    if n <= m:
        return X.clone()
    C = X[torch.linspace(0, n - 1, m, device=X.device).long()].clone()
    for _ in range(iters):
        asg = torch.cdist(X, C).argmin(-1)
        for j in range(m):
            sel = asg == j
            if sel.any():
                C[j] = X[sel].mean(0)
    return C

DRAM_LEVEL = int(os.environ.get("KVCOMP_DYN_DRAM") or "0")
DRAM = DRAM_LEVEL > 0
DRAM2 = DRAM_LEVEL >= 2      # P2: K-only engine cache + V-staging pool
DRAM_SLOTS = int(os.environ.get("KVCOMP_DYN_DRAM_SLOTS", "2048"))
DRAM_MAX_POOL_GB = float(os.environ.get("KVCOMP_DYN_DRAM_MAX_POOL_GB", "256"))
DRAM_PREMIRROR = os.environ.get("KVCOMP_DYN_DRAM_PREMIRROR", "1") not in ("0", "")
DRAM_LOG_EVERY = int(os.environ.get("KVCOMP_DYN_DRAM_LOG_EVERY", "2000"))
# P2 V-staging pool blocks (0 = 2*max_pages + 4*max_reqs, DRAM_TIER.md sizing)
DRAM_VBLOCKS = int(os.environ.get("KVCOMP_DYN_DRAM_VBLOCKS", "0"))

_TABLES = ("qhead", "kvunion", "kvshared", "topp", "layershared", "nrm")

from vllm.v1.attention.backend import AttentionCGSupport, AttentionType
from vllm.utils.torch_utils import is_quantized_kv_cache
from vllm.v1.attention.backends.flash_attn import (
    FlashAttentionBackend,
    FlashAttentionImpl,
    FlashAttentionMetadataBuilder,
)

# --- kernel loading (contract: vllm/kernels/INTERFACE.md; may not exist yet
# -> eager fallback). None = not tried; False = unavailable; else a _Kernels.
_KERNELS: object = None


class _Kernels:
    __slots__ = ("select_pages", "sparse_paged_decode", "takes_bt",
                 "select_pages_batched", "sparse_paged_decode_batched",
                 "derive_page_params", "BatchedDecodeState", "dram",
                 "quad_cache_clear")


def _load_kernels():
    global _KERNELS
    if _KERNELS is not None:
        return _KERNELS
    if FORCE_EAGER:
        _KERNELS = False
        print("[dynkv_backend_v1] kernels: eager fallback FORCED "
              "(KVCOMP_DYN_FORCE_EAGER)", flush=True)
        return _KERNELS
    try:
        from vllm.kernels import select_pages as _sp
        from vllm.kernels import sparse_decode as _sd
        import inspect
        k = _Kernels()
        k.select_pages = _sp.select_pages
        k.sparse_paged_decode = _sd.sparse_paged_decode
        k.takes_bt = "block_table" in inspect.signature(
            _sd.sparse_paged_decode).parameters
        # v2 batched entry points (absent in a stale site copy -> v1 loop)
        k.select_pages_batched = getattr(_sp, "select_pages_batched", None)
        k.sparse_paged_decode_batched = getattr(
            _sd, "sparse_paged_decode_batched", None)
        k.derive_page_params = getattr(_sp, "derive_page_params", None)
        k.BatchedDecodeState = getattr(_sp, "BatchedDecodeState", None)
        k.quad_cache_clear = getattr(_sp, "quad_cache_clear", None)
        k.dram = None
        if DRAM:
            try:
                from vllm.kernels import dram_tier as _dt
                k.dram = _dt
            except Exception as e:
                print(f"[dynkv_backend_v1] DRAM tier module unavailable "
                      f"({type(e).__name__}: {e}) -> DRAM=1 ignored",
                      flush=True)
        _KERNELS = k
        print("[dynkv_backend_v1] kernels: REAL "
              "(vllm.kernels.select_pages + vllm.kernels.sparse_decode; "
              f"batched={k.select_pages_batched is not None})", flush=True)
    except Exception as e:  # ModuleNotFoundError, ImportError, triton errors
        _KERNELS = False
        print(f"[dynkv_backend_v1] kernels: eager fallback "
              f"({type(e).__name__}: {e})", flush=True)
    return _KERNELS


def _batched_available() -> bool:
    k = _load_kernels()
    return bool(k) and k.select_pages_batched is not None and not V1_LOOP


def _kill_kernels(exc: Exception) -> None:
    """Permanently fall back to eager after a kernel-path failure."""
    global _KERNELS
    _KERNELS = False
    print("[dynkv_backend_v1] kernel path FAILED -> permanent eager fallback:",
          flush=True)
    traceback.print_exception(type(exc), exc, exc.__traceback__)


def _kill_dram(tier, layer) -> None:
    """Disable the DRAM tier (backend keeps running on the plain v2 path)."""
    if not tier.disabled:
        tier.disabled = True
        print(f"[dynkv_backend_v1] DRAM tier DISABLED: layer "
              f"{getattr(layer, 'layer_name', '?')!r} not in the builder's "
              "layer map", flush=True)


_BATCH_SEEN = set()      # decode batch sizes observed (KVCOMP_DYN_DEBUG=1 log)
_DEBUG = bool(os.environ.get("KVCOMP_DYN_DEBUG"))
_V2_ANNOUNCED = False

# P2: the V-staging tier, reachable from do_kv_cache_update (which gets no
# attention metadata). One engine = one KV-cache group = one builder here;
# the builder asserts that and installs the tier.
_TIER2 = [None]
_FA_VARLEN = [None]


def _fa_varlen():
    if _FA_VARLEN[0] is None:
        from vllm.v1.attention.backends.fa_utils import flash_attn_varlen_func
        _FA_VARLEN[0] = flash_attn_varlen_func
    return _FA_VARLEN[0]
# KVCOMP_DYN_READS_LOG=N: every N decode-step builds, log the realized read
# fraction mean page_cnt / n_pages over the batch (host sync — debug only).
# KVCOMP_READS_LOG alias survives bench_serve's KVCOMP_DYN_* env scrub.
_READS_LOG = int(os.environ.get("KVCOMP_DYN_READS_LOG")
                 or os.environ.get("KVCOMP_READS_LOG") or "0")


class DynKVAttentionImpl(FlashAttentionImpl):
    """FlashAttentionImpl + decode-time dynamic page selection."""

    # ---- P2 (KVCOMP_DYN_DRAM=2): K-only engine cache ----------------------
    # The parent forward/do_kv_cache_update index kv_cache[:, 1] (the V
    # half), which does not exist under DRAM=2 — every path that touches a
    # REAL cache is handled here; the parent is reached only for the cases
    # that never read the cache (profiling: attn_metadata None / empty
    # cache).

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        if not DRAM2:
            return super().do_kv_cache_update(layer, key, value, kv_cache,
                                              slot_mapping)
        if kv_cache.numel() == 0 or self.kv_sharing_target_layer_name is not None:
            return
        tier = _TIER2[0]
        if tier is None:
            raise RuntimeError(
                "KVCOMP_DYN_DRAM=2: kv-cache write before the DynKV builder "
                "created the V-staging tier")
        lidx = tier.layer_idx(getattr(layer, "layer_name", None))
        if lidx is None:
            raise RuntimeError(
                f"KVCOMP_DYN_DRAM=2: layer {getattr(layer, 'layer_name', '?')!r}"
                " not in the tier layer map")
        tier.write_kv(lidx, key, value, kv_cache, slot_mapping)

    def _forward_dram2(self, layer, query, key, value, kv_cache, m, output,
                       output_scale, output_block_scale):
        if m is None or output is None or kv_cache.numel() == 0:
            # profiling / dummy runs: parent zero-fills, never reads the cache
            return super().forward(layer, query, key, value, kv_cache, m,
                                   output, output_scale=output_scale,
                                   output_block_scale=output_block_scale)
        if (m.causal is not True
                or self.attn_type != AttentionType.DECODER
                or self.sliding_window != (-1, -1)
                or self.alibi_slopes is not None
                or self.sinks is not None
                or getattr(self, "dcp_world_size", 1) > 1
                or is_quantized_kv_cache(self.kv_cache_dtype)):
            raise RuntimeError(
                "KVCOMP_DYN_DRAM=2 supports plain causal decoder attention "
                "only (no sliding window / alibi / sinks / dcp / fp8 cache)")
        tier = getattr(m, "dynkv_dram", None)
        if tier is None or tier.disabled:
            raise RuntimeError(
                "KVCOMP_DYN_DRAM=2: DRAM tier missing from attention "
                "metadata (builder init failed?)")
        lidx = tier.layer_idx(getattr(layer, "layer_name", None))
        if lidx is None:
            raise RuntimeError(
                f"KVCOMP_DYN_DRAM=2: layer {getattr(layer, 'layer_name', '?')!r}"
                " not in the tier layer map")
        kern = _load_kernels()
        if not kern or kern.select_pages_batched is None or kern.dram is None:
            raise RuntimeError(
                "KVCOMP_DYN_DRAM=2 requires the v2 batched kernel path "
                "(no eager fallback exists without an engine V half)")

        if m.max_query_len == 1:
            # ---- pure decode: Stage A + tier + Stage B (in-graph) ---------
            dyn = getattr(m, "dynkv", None)
            if dyn is None:
                raise RuntimeError("KVCOMP_DYN_DRAM=2: BatchedDecodeState "
                                   "missing from decode metadata")
            n_req = m.seq_lens.shape[0]
            out3 = (output if output.dim() == 3
                    else output.view(output.shape[0], self.num_heads, -1))
            kern.select_pages_batched(
                query, kv_cache, m.block_table, m.seq_lens, dyn, n_req,
                self.scale, 1 if TABLE == "topp" else 0, TOPP, SINK_PAGES)
            tier.step2(lidx, dyn.page_table, dyn.page_cnt, m.block_table,
                       m.seq_lens, n_req)
            if False and tier.v_ref is not None:  # DISABLED (host sync perturbs)
                tier.vref_pin_dump(lidx)
            kern.dram.sparse_paged_decode_batched_dram2(
                query, kv_cache, m.block_table, m.seq_lens, dyn, n_req,
                self.scale, out3, tier, lidx)
            global _V2_ANNOUNCED
            if not _V2_ANNOUNCED:
                _V2_ANNOUNCED = True
                print(f"[dynkv_backend_v1] v2 batched decode path ACTIVE "
                      f"(n_req={n_req} dram=2)", flush=True)
            return output

        # ---- prefill / mixed batch: gather K (engine) + V (staging pool /
        # pinned pool) into contiguous scratch, one FA varlen call ----------
        pf = getattr(m, "dynkv_p2_prefill", None)
        if pf is None:
            raise RuntimeError("KVCOMP_DYN_DRAM=2: prefill gather metadata "
                               "missing (builder did not run?)")
        total_k, max_pages_b, n_req = pf
        nat = m.num_actual_tokens
        kbuf, vbuf = tier.prefill_gather(lidx, kv_cache, m.block_table,
                                         m.seq_lens, n_req, max_pages_b,
                                         total_k)
        # DEBUG: force prefill V to the TRUE engine V (v_ref) gathered by
        # block_table. Combined with the decode _VFROMREF, ALL V is true; if the
        # gate then PASSES the bug is V-delivery, else it is K/selection.
        if tier.v_ref is not None and (
                os.environ.get("KVCOMP_DYN_DRAM_P2_VFROMREF") not in (None, "", "0")
                or os.environ.get("KVCOMP_DYN_DRAM_P2_VFROMREF_PF")
                not in (None, "", "0")):
            import torch as _t
            for r in range(n_req):
                ka = int(tier.cu_k[r].item()); kb = int(tier.cu_k[r + 1].item())
                kl = kb - ka
                if kl <= 0:
                    continue
                npg = (kl + tier.page - 1) // tier.page
                blks_r = m.block_table[r, :npg].long()
                vref_r = tier.v_ref[lidx, blks_r].reshape(
                    npg * tier.page, tier.n_kv, -1)[:kl]
                vbuf[ka:kb].copy_(vref_r)
        descale_shape = (n_req, self.num_kv_heads)
        _fa_varlen()(
            q=query[:nat],
            k=kbuf,
            v=vbuf,
            out=output[:nat],
            cu_seqlens_q=m.query_start_loc[:n_req + 1],
            max_seqlen_q=m.max_query_len,
            cu_seqlens_k=tier.cu_k[:n_req + 1],
            max_seqlen_k=m.max_seq_len,
            softmax_scale=self.scale,
            causal=True,
            window_size=None,
            softcap=self.logits_soft_cap,
            scheduler_metadata=None,
            fa_version=self.vllm_flash_attn_version,
            q_descale=(layer._q_scale.expand(descale_shape)
                       if self.supports_quant_query_input else None),
            k_descale=layer._k_scale.expand(descale_shape),
            v_descale=layer._v_scale.expand(descale_shape),
            num_splits=m.max_num_splits,
            s_aux=self.sinks,
        )
        if os.environ.get("KVCOMP_PREFILL_CHECK") not in (None, "", "0") \
                and lidx == 0:
            import torch as _t
            bt = m.block_table
            nz = int((bt[:n_req] != 0).any(dim=1).sum().item())
            print(f"[PF-BT] n_req={n_req} max_query_len={m.max_query_len} "
                  f"block_table shape={tuple(bt.shape)} nonzero_rows={nz}/{n_req} "
                  f"bt[0,:8]={bt[0, :8].tolist()} "
                  f"slotmap[:4]={m.slot_mapping[:4].tolist()}", flush=True)
        if os.environ.get("KVCOMP_PREFILL_CHECK") not in (None, "", "0") \
                and n_req >= 2 and lidx == 0:
            # Re-run FA-varlen for EACH request ALONE (its own kbuf/vbuf slice)
            # and compare to its slice of the batched output. A large diff =>
            # the batched prefill mixes requests (cu_k/gather/varlen batching
            # bug at mns>1). NOTE: shares kbuf/vbuf, so blind to gather-indexing
            # errors (both would be wrong-but-equal) -> also dump vbuf-vs-vref.
            import torch as _t
            qsl = m.query_start_loc
            for r in range(n_req):
                qa = int(qsl[r].item()); qb = int(qsl[r + 1].item())
                ka = int(tier.cu_k[r].item()); kb = int(tier.cu_k[r + 1].item())
                ql = qb - qa; kl = kb - ka
                if ql <= 0 or kl <= 0:
                    continue
                o0 = _t.empty_like(output[qa:qb])
                cq = _t.tensor([0, ql], device=output.device, dtype=_t.int32)
                ck = _t.tensor([0, kl], device=output.device, dtype=_t.int32)
                _fa_varlen()(
                    q=query[qa:qb], k=kbuf[ka:kb], v=vbuf[ka:kb], out=o0,
                    cu_seqlens_q=cq, max_seqlen_q=ql,
                    cu_seqlens_k=ck, max_seqlen_k=kl,
                    softmax_scale=self.scale, causal=True, window_size=None,
                    softcap=self.logits_soft_cap, scheduler_metadata=None,
                    fa_version=self.vllm_flash_attn_version,
                    q_descale=(layer._q_scale.expand((1, self.num_kv_heads))
                               if self.supports_quant_query_input else None),
                    k_descale=layer._k_scale.expand((1, self.num_kv_heads)),
                    v_descale=layer._v_scale.expand((1, self.num_kv_heads)),
                    num_splits=1, s_aux=self.sinks)
                d = (output[qa:qb].float() - o0.float()).abs().max().item()
                # FULL gather-indexing check: does ALL of vbuf match v_ref?
                vinfo = ""
                if tier.v_ref is not None:
                    npg = (kl + tier.page - 1) // tier.page
                    blks_r = m.block_table[r, :npg].long()
                    vref_r = tier.v_ref[lidx, blks_r].reshape(
                        npg * tier.page, tier.n_kv, -1)[:kl]
                    vbuf_r = vbuf[ka:kb]
                    diff = (vref_r.float() - vbuf_r.float()).abs()
                    vd = diff.max().item()
                    nbadpos = int((diff.amax(dim=(1, 2)) > 1e-3).sum().item())
                    fb = -1
                    if nbadpos:
                        fb = int((diff.amax(dim=(1, 2)) > 1e-3).nonzero()[0].item())
                    # localize at first_bad: staged vs pinned, and vbo aliasing
                    vpinfo = ""
                    if nbadpos and fb >= 0:
                        pg = fb // tier.page
                        off = fb % tier.page
                        blk = int(m.block_table[r, pg].item())
                        vbo_b = int(tier.vbo[blk].item())
                        pv_b = int(tier.pool_valid[lidx, :, blk].sum().item())
                        vb_val = vbuf_r[fb, 0, :3].float().tolist()
                        vr_val = vref_r[fb, 0, :3].float().tolist()
                        # what block does v_pool[vbo_b] actually hold? (aliasing)
                        owner = -1
                        if vbo_b >= 0:
                            vp_slot = tier.v_pool[lidx, vbo_b, off, 0, :4]
                            refsig = tier.v_ref[lidx, :, off, 0, :4]
                            eq = (refsig == vp_slot).all(dim=1).nonzero()
                            owner = eq[:3].flatten().tolist()
                        # how many OTHER blocks also map to vbo_b?
                        naliased = int((tier.vbo == vbo_b).sum().item()) if vbo_b >= 0 else 0
                        # how many of this request's pages are staged?
                        allblk = m.block_table[r, :npg].long()
                        nstaged = int((tier.vbo[allblk] >= 0).sum().item())
                        nflushed = int((tier.pool_valid[lidx, 0, allblk] > 0).sum().item())
                        sl_r = int(m.seq_lens[r].item())
                        vallo_p0 = (sl_r - ql) // tier.page
                        vallo_p1 = (sl_r - 1) // tier.page
                        vi = int(tier.counters[18].item())
                        va = int(tier.counters[19].item())
                        vtop = int(tier.v_free_top.item())
                        vpinfo = (f" | fb_pg={pg} blk={blk} vbo={vbo_b} "
                                  f"valloc_p0..p1={vallo_p0}..{vallo_p1} "
                                  f"staged={nstaged}/{npg} flushed={nflushed}/{npg} "
                                  f"valloc_iters={vi} valloc_alloc={va} "
                                  f"free_top={vtop}/{tier.NV}")
                    vinfo = (f" vbuf-vs-vref max={vd:.4f} badpos={nbadpos}/{kl}"
                             f" first_bad={fb}{vpinfo}")
                print(f"[PREFILL-ISO] n_req={n_req} r={r} ql={ql} kl={kl} "
                      f"batched-vs-isolated maxdiff={d:.4f}{vinfo}", flush=True)
        return output

    def forward(self, layer, query, key, value, kv_cache, attn_metadata,
                output=None, output_scale=None, output_block_scale=None):
        if DRAM2:
            return self._forward_dram2(layer, query, key, value, kv_cache,
                                       attn_metadata, output, output_scale,
                                       output_block_scale)
        m = attn_metadata
        # QUAD signal: a prefill/mixed wave means a (possibly new) request is
        # (re)filling KV -> drop cached page summaries so a recycled KV block
        # can never reuse a freed request's summary (mirrors dynkv_plugin.py).
        if SCORE == "quad" and m is not None \
                and getattr(m, "max_query_len", 1) > 1:
            kern0 = _load_kernels()
            if kern0 and kern0.quad_cache_clear is not None:
                kern0.quad_cache_clear()
        # Delegate everything that is not a plain pure-decode step on a
        # standard causal decoder layer with an unquantized cache.
        if (m is None or output is None
                or m.max_query_len != 1
                or kv_cache.numel() == 0
                or m.use_cascade
                or m.causal is not True
                or self.attn_type != AttentionType.DECODER
                or self.sliding_window != (-1, -1)
                or self.alibi_slopes is not None
                or self.sinks is not None
                or getattr(self, "dcp_world_size", 1) > 1
                or is_quantized_kv_cache(self.kv_cache_dtype)):
            # DRAM tier prefill hook: mirror this chunk's newly-completed V
            # pages into the pinned pool (piecewise/eager region; the KV of
            # the chunk is already in the paged cache at this point).
            spans = getattr(m, "dynkv_premirror", None) if m is not None else None
            if spans:
                dram = getattr(m, "dynkv_dram", None)
                if dram is not None and kv_cache.numel():
                    lidx = dram.layer_idx(getattr(layer, "layer_name", None))
                    if lidx is None:
                        _kill_dram(dram, layer)
                    else:
                        for r, p0, p1 in spans:
                            dram.premirror(lidx, kv_cache, m.block_table,
                                           r, p0, p1)
            return super().forward(layer, query, key, value, kv_cache, m,
                                   output, output_scale=output_scale,
                                   output_block_scale=output_block_scale)

        # --- pure single-token decode step (KV of the new token is already
        # in the paged cache: 0.24 writes it via the separate
        # unified_kv_cache_update custom op before attention) --------------

        # v2 FUSED BATCHED path: 5 launches total for the whole batch, no
        # host sync, no data-dependent host logic -> runs INSIDE full CUDA
        # graphs (this python executes only at capture / in eager mode).
        kern = _load_kernels()
        dyn = getattr(m, "dynkv", None)
        if kern and dyn is not None and not V1_LOOP:
            dram = getattr(m, "dynkv_dram", None)
            lidx = None
            if dram is not None:
                lidx = dram.layer_idx(getattr(layer, "layer_name", None))
                if lidx is None:
                    _kill_dram(dram, layer)
                    dram = None
            try:
                n_req = m.seq_lens.shape[0]      # num_reqs_padded
                out3 = (output if output.dim() == 3
                        else output.view(output.shape[0], self.num_heads, -1))
                kern.select_pages_batched(
                    query, kv_cache, m.block_table, m.seq_lens, dyn, n_req,
                    self.scale, 1 if TABLE == "topp" else 0, TOPP, SINK_PAGES,
                    layer_key=(getattr(layer, "layer_name", None) or id(layer)))
                if dram is not None:
                    # DRAM tier: miss-diff -> exact-LRU victims -> gather the
                    # winner V pages into the hot buffer, then Stage B reads
                    # V through the residency map (3 + 2 launches, all
                    # fixed-shape -> stays inside the FULL cudagraph).
                    dram.step(lidx, dyn.page_table, dyn.page_cnt,
                              m.block_table, m.seq_lens, kv_cache, n_req)
                    kern.dram.sparse_paged_decode_batched_dram(
                        query, kv_cache, m.block_table, m.seq_lens, dyn,
                        n_req, self.scale, out3, dram, lidx)
                else:
                    kern.sparse_paged_decode_batched(
                        query, kv_cache, m.block_table, m.seq_lens, dyn,
                        n_req, self.scale, out3)
            except Exception as e:
                _kill_kernels(e)
                kern = False
            else:
                global _V2_ANNOUNCED
                if not _V2_ANNOUNCED:
                    _V2_ANNOUNCED = True
                    print(f"[dynkv_backend_v1] v2 batched decode path ACTIVE "
                          f"(n_req={n_req} dram={dram is not None})",
                          flush=True)
                return output

        # --- v1 per-request loop (KVCOMP_DYN_V1_LOOP=1 A/B, or fallback) --
        n_req = min(m.num_actual_tokens, m.seq_lens.shape[0])
        if _DEBUG and n_req not in _BATCH_SEEN:
            _BATCH_SEEN.add(n_req)
            print(f"[dynkv_backend_v1] decode batch size seen: {n_req} "
                  f"(all: {sorted(_BATCH_SEEN)})", flush=True)
        page = int(kv_cache.shape[2])            # (nb, 2, page, n_kv, d)
        seq_lens = m.seq_lens[:n_req].tolist()   # one host sync per step

        def _eligible(seq_len: int) -> bool:
            n_pages = (seq_len + page - 1) // page
            n_sel_hi = n_pages - WIN_PAGES
            return n_sel_hi - SINK_PAGES > 1     # v0 guard: else dense is fine

        elig = [_eligible(s) for s in seq_lens]

        # --- path A: real kernels, whole batch eligible -> pure sparse ----
        kern = _load_kernels()
        if kern and all(elig):
            try:
                outs = [
                    self._kernel_decode_row(kern, query[r], kv_cache,
                                            m.block_table[r], seq_lens[r],
                                            page)
                    for r in range(n_req)
                ]
            except Exception as e:
                _kill_kernels(e)
                kern = False
            else:
                for r, out in enumerate(outs):
                    output[r].copy_(
                        out.reshape(output[r].shape).to(output.dtype))
                return output

        # --- path B: dense-then-overwrite (v0 semantics, batched) ---------
        ret = super().forward(layer, query, key, value, kv_cache, m,
                              output, output_scale=output_scale,
                              output_block_scale=output_block_scale)
        for r in range(n_req):
            if not elig[r]:
                continue
            if kern:
                try:
                    out = self._kernel_decode_row(kern, query[r], kv_cache,
                                                  m.block_table[r],
                                                  seq_lens[r], page)
                except Exception as e:
                    _kill_kernels(e)
                    kern = False
                    out = self._eager_sparse_row(query[r], kv_cache,
                                                 m.block_table[r],
                                                 seq_lens[r], page)
            else:
                out = self._eager_sparse_row(query[r], kv_cache,
                                             m.block_table[r], seq_lens[r],
                                             page)
            output[r].copy_(out.reshape(output[r].shape).to(output.dtype))
        return ret

    # --- real Triton kernel path (contract: vllm/kernels/INTERFACE.md;
    # verified against the implemented signatures: budget_b is the budget
    # FRACTION, stage B takes block_table for logical->physical translation).
    # Kernel selection semantics: mode 0 = fixed-b kvunion, mode 1 =
    # topp+kvunion (all heads of a GQA group attend the group union).
    def _kernel_decode_row(self, kern, q, kv_cache, bt_row, seq_len, page):
        n_pages = (seq_len + page - 1) // page
        mode = 1 if TABLE == "topp" else 0
        page_table, page_cnt, _cov = kern.select_pages(
            q, kv_cache, bt_row, n_pages, seq_len, self.scale,
            mode, BUDGET, TOPP, SINK_PAGES, WIN_PAGES)
        if kern.takes_bt:
            return kern.sparse_paged_decode(q=q, kv_cache=kv_cache,
                                            block_table=bt_row,
                                            page_table=page_table,
                                            page_cnt=page_cnt,
                                            seq_len=seq_len, scale=self.scale)
        return kern.sparse_paged_decode(q, kv_cache, page_table, page_cnt,
                                        seq_len, self.scale)

    # --- eager fallback: v0 exact selection, one request row --------------
    def _eager_sparse_row(self, q_row, kv_cache, bt_row, seq_len, page):
        n_kv = kv_cache.shape[3]
        d = kv_cache.shape[4]
        n_pages = (seq_len + page - 1) // page
        n_sel_hi = n_pages - WIN_PAGES
        bt = bt_row[:n_pages].long()
        K = kv_cache[bt, 0]                     # (P, page, n_kv, d)
        V = kv_cache[bt, 1]
        P = K.shape[0]
        Kf = K.permute(2, 0, 1, 3).reshape(n_kv, P * page, d)
        Vf = V.permute(2, 0, 1, 3).reshape(n_kv, P * page, d)
        H = q_row.shape[0]
        G = H // n_kv
        q = q_row.view(n_kv, G, d).to(Kf.dtype)
        logits = torch.einsum("kgd,ktd->kgt", q, Kf).float() * self.scale
        logits[..., seq_len:] = float("-inf")    # cache-page padding
        pm = logits.view(n_kv, G, P, page)
        pmass = torch.logsumexp(pm, dim=-1)      # (n_kv, G, P)
        sel = pmass[:, :, SINK_PAGES:n_sel_hi]   # selectable region
        n_selectable = n_sel_hi - SINK_PAGES
        b = max(1, math.ceil(BUDGET * n_selectable))
        dev = q_row.device
        if TAN_M > 0:
            lid = (id(self), int(bt[0]))
            st = _TAN_CACHE.get(lid)
            qf32 = q.float()
            if st is None or st["n"] > n_pages:      # new request reuses sink
                st = dict(qbuf=[], n=-1, step=0, Z=None, c=None, g=None)
                _TAN_CACHE[lid] = st
            st["qbuf"].append(qf32.detach().clone())
            if len(st["qbuf"]) > TAN_QBUF:
                st["qbuf"] = st["qbuf"][-TAN_QBUF:]
            st["step"] += 1
            if (st["Z"] is None or st["n"] != n_pages
                    or st["step"] % TAN_REFRESH == 0):
                QB = torch.cat(st["qbuf"], dim=1)            # (n_kv, N*G, d)
                Z = torch.stack([_tan_kmeans(QB[k], TAN_M)
                                 for k in range(n_kv)])
                Kp4 = Kf.float().view(n_kv, P, page, d)
                scz = torch.einsum("kmd,kptd->kmpt", Z, Kp4) * self.scale
                vmask = (torch.arange(P * page, device=dev)
                         < seq_len).view(P, page)
                scz = scz.masked_fill(~vmask[None, None], float("-inf"))
                cz = torch.logsumexp(scz, -1)                # (n_kv, mm, P)
                w = torch.softmax(scz, -1).nan_to_num(0.0)
                gz = torch.einsum("kmpt,kptd->kmpd", w, Kp4) * self.scale
                if TAN_INT8:
                    s8 = (gz.abs().amax(-1, keepdim=True) / 127.0
                          ).clamp_min(1e-12)
                    gz = (gz / s8).round().clamp(-127, 127) * s8
                st.update(Z=Z, c=cz, g=gz, n=n_pages)
            Zt, cz, gz = st["Z"], st["c"], st["g"]
            dqt = qf32[:, :, None, :] - Zt[:, None]          # (n_kv,G,mm,d)
            aff = cz[:, None] + torch.einsum("kmpd,kgmd->kgmp", gz, dqt)
            est = aff.amax(2)                                # (n_kv,G,P)
            slb = min(n_selectable, max(b, int(math.ceil(TAN_SL * b))))
            if slb < n_selectable:
                ssel = est[:, :, SINK_PAGES:n_sel_hi]
                smask = torch.zeros_like(ssel, dtype=torch.bool)
                smask.scatter_(-1, ssel.topk(slb, dim=-1).indices, True)
                extop = pmass[:, :, SINK_PAGES:n_sel_hi].topk(b, -1).indices
                _TAN_STAT["in"] += int(smask.gather(-1, extop).sum())
                _TAN_STAT["tot"] += extop.numel()
                pmass[:, :, SINK_PAGES:n_sel_hi].masked_fill_(
                    ~smask, float("-inf"))
        keep = torch.zeros(n_kv, G, P, dtype=torch.bool, device=dev)
        keep[:, :, :SINK_PAGES] = True           # sinks
        keep[:, :, n_sel_hi:] = True             # recent window
        if b >= n_selectable:                    # v0 parity: before ALL modes
            keep[:, :, SINK_PAGES:n_sel_hi] = True
        elif TABLE == "qhead":
            top = sel.topk(b, dim=-1).indices + SINK_PAGES
            keep.scatter_(-1, top, True)
        elif TABLE == "kvunion":
            top = sel.topk(b, dim=-1).indices    # (n_kv, G, b)
            um = torch.zeros(n_kv, n_selectable, dtype=torch.bool, device=dev)
            um.scatter_(-1, top.reshape(n_kv, G * b), True)
            keep[:, :, SINK_PAGES:n_sel_hi] |= um.unsqueeze(1)
        elif TABLE == "kvshared":
            gsel = torch.logsumexp(sel, dim=1)   # (n_kv, S) group mass
            top = gsel.topk(b, dim=-1).indices + SINK_PAGES
            keep.scatter_(-1, top.unsqueeze(1).expand(n_kv, G, b), True)
        elif TABLE in ("nrm", "groupmax"):
            # LSE-anchor swappable GQA combine (scratch_lse_anchor), eager
            # reference for the batched _combine_broadcast. Both fold the G
            # per-head EXACT page masses -> ONE shared top-b set (exactly b,
            # NO union overflow).
            if TABLE == "groupmax":
                score = pmass.amax(dim=1)                              # (n_kv,P)
            else:  # nrm soft consensus: per-head max over [0,n_sel_hi), exp, sum
                phmax = pmass[:, :, :n_sel_hi].amax(dim=-1, keepdim=True)
                score = torch.exp(pmass - phmax).sum(dim=1)            # (n_kv,P)
            top = score[:, SINK_PAGES:n_sel_hi].topk(b, dim=-1).indices + SINK_PAGES
            keep.scatter_(-1, top.unsqueeze(1).expand(n_kv, G, b), True)
        elif TABLE == "topp":
            probs = torch.softmax(pmass, dim=-1)  # (n_kv, G, P)
            selp = probs[:, :, SINK_PAGES:n_sel_hi]
            always = 1.0 - selp.sum(-1)          # sinks + window mass
            need = (TOPP - always).clamp_min(0.0)
            sp, idx = selp.sort(dim=-1, descending=True)
            before = sp.cumsum(-1) - sp          # coverage before page
            keep_sorted = before < need.unsqueeze(-1)
            um = torch.zeros_like(keep_sorted)
            um.scatter_(-1, idx, keep_sorted)
            keep[:, :, SINK_PAGES:n_sel_hi] |= um
        elif TABLE == "layershared":
            lsel = torch.logsumexp(sel.reshape(n_kv * G, -1), dim=0)  # (S,)
            mask = torch.zeros(n_selectable, dtype=torch.bool, device=dev)
            mask[lsel.topk(b).indices] = True
            keep[:, :, SINK_PAGES:n_sel_hi] |= mask
        else:
            raise ValueError(f"unknown KVCOMP_DYN_TABLE={TABLE!r}")
        tokmask = keep.unsqueeze(-1).expand(-1, -1, -1, page)
        tokmask = tokmask.reshape(n_kv, G, P * page)
        logits = logits.masked_fill(~tokmask, float("-inf"))
        attn = torch.softmax(logits, dim=-1)
        return torch.einsum("kgt,ktd->kgd", attn, Vf.float())


class DynKVMetadataBuilder(FlashAttentionMetadataBuilder):
    """FA builder + persistent DynKV buffers + per-step derived params.

    v2: declares UNIFORM_SINGLE_TOKEN_DECODE so the runner keeps the default
    FULL_AND_PIECEWISE mode: pure-decode batches are captured as FULL CUDA
    graphs WITH our attention inside (the batched kernel pipeline is
    fixed-shape, allocation-free and host-sync-free; all dynamic state lives
    in persistent buffers this builder refreshes each step OUTSIDE the
    graph). Mixed prefill+decode batches dispatch PIECEWISE and the impl
    delegates them wholesale to the stock FA path.

    v1 (KVCOMP_DYN_V1_LOOP=1) / eager fallback: NEVER -> runner downgrades
    full graphs, attention runs eagerly between graph pieces.
    """

    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        if _batched_available():
            if DRAM and os.environ.get("KVCOMP_DYN_DRAM_NO_GRAPH"):
                return AttentionCGSupport.NEVER
            return AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
        return AttentionCGSupport.NEVER

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._dyn_state = None
        self._dram = None
        self._dram_tried = False
        self._dram_step = 0
        self._dram_last = None
        self._dram_capture = False
        self._layer_names = list(layer_names)
        self._vllm_config = vllm_config
        self._device = device
        self._kv_dtype = getattr(kv_cache_spec, "dtype", torch.bfloat16)
        if not _batched_available():
            return
        kern = _load_kernels()
        try:
            max_reqs = vllm_config.scheduler_config.max_num_seqs
            max_model_len = vllm_config.model_config.max_model_len
            bs = self.block_size
            max_pages = (max_model_len + bs - 1) // bs
            n_kv = self.num_heads_kv
            G = self.num_heads_q // n_kv
            # split=128: measured StageB bandwidth knee at bs=1 (2064 vs 1674
            # GB/s @ split64, -18% StageB us) with NO bs=4 regression (pps
            # floors at MIN_PPS so active-split count is unchanged there).
            self._dyn_state = kern.BatchedDecodeState(
                device, max_reqs, n_kv, G, self.headdim, max_pages, BUDGET,
                split=128)
            print(f"[dynkv_backend_v1] batched buffers: reqs={max_reqs} "
                  f"n_kv={n_kv} G={G} d={self.headdim} max_pages={max_pages}",
                  flush=True)
        except Exception as e:
            # Loud but non-fatal only when full graphs are off; with
            # UNIFORM_SINGLE_TOKEN_DECODE declared this WILL crash capture.
            print("[dynkv_backend_v1] batched buffer alloc FAILED:", flush=True)
            traceback.print_exception(type(e), e, e.__traceback__)

    # ---- DRAM tier (P1 mirror / P2 K-only) --------------------------------
    def _ensure_dram(self):
        """Create the tier lazily at first build(): num_gpu_blocks is set by
        then, and build() runs on the host outside any graph capture."""
        if self._dram_tried:
            return self._dram
        self._dram_tried = True
        kern = _load_kernels()
        if not (DRAM and kern and kern.dram and self._dyn_state is not None):
            if DRAM2:
                raise RuntimeError(
                    "KVCOMP_DYN_DRAM=2 requires the batched kernels + "
                    "dram_tier module (no fallback without an engine V half)")
            return None
        try:
            nb = self._vllm_config.cache_config.num_gpu_blocks
            if not nb:
                raise RuntimeError("cache_config.num_gpu_blocks not set")
            st = self._dyn_state
            if DRAM2:
                sched = self._vllm_config.scheduler_config
                comp = self._vllm_config.compilation_config
                max_tokens = max(
                    int(getattr(sched, "max_num_batched_tokens", 0) or 0),
                    int(getattr(comp, "max_cudagraph_capture_size", 0) or 0),
                    st.max_reqs) + 8
                self._dram = kern.dram.DramValuesTierP2(
                    n_layers=len(self._layer_names), num_blocks=int(nb),
                    n_kv=self.num_heads_kv, page=self.block_size,
                    d=self.headdim, num_slots=DRAM_SLOTS,
                    max_reqs=st.max_reqs, max_pages=st.max_pages,
                    dtype=self._kv_dtype, device=self._device,
                    layer_names=self._layer_names,
                    max_pool_gb=DRAM_MAX_POOL_GB, nv_blocks=DRAM_VBLOCKS,
                    max_tokens=max_tokens)
                if _TIER2[0] is not None:
                    raise RuntimeError(
                        "KVCOMP_DYN_DRAM=2 supports exactly one KV-cache "
                        "group (second builder created a tier)")
                _TIER2[0] = self._dram
                d = self._dram
                print(f"[dynkv_backend_v1] DRAM tier ACTIVE (P2 K-only "
                      f"engine cache): layers={d.L} blocks={d.NB} "
                      f"slots/kv={d.S} v_blocks={d.NV} "
                      f"pinned_pool={d.pool_gib:.2f}GiB "
                      f"hot_vram={d.hot_gib:.2f}GiB "
                      f"vpool_vram={d.vpool_gib:.2f}GiB "
                      f"state_vram={d.state_gib:.3f}GiB", flush=True)
            else:
                self._dram = kern.dram.DramValuesTier(
                    n_layers=len(self._layer_names), num_blocks=int(nb),
                    n_kv=self.num_heads_kv, page=self.block_size,
                    d=self.headdim,
                    num_slots=DRAM_SLOTS, max_reqs=st.max_reqs,
                    max_pages=st.max_pages, dtype=self._kv_dtype,
                    device=self._device, layer_names=self._layer_names,
                    max_pool_gb=DRAM_MAX_POOL_GB)
                d = self._dram
                print(f"[dynkv_backend_v1] DRAM tier ACTIVE (values-cold v1 "
                      f"mirror): layers={d.L} blocks={d.NB} slots/kv={d.S} "
                      f"pinned_pool={d.pool_gib:.2f}GiB hot_vram={d.hot_gib:.2f}"
                      f"GiB state_vram={d.state_gib:.3f}GiB "
                      f"premirror={int(DRAM_PREMIRROR)}", flush=True)
            import atexit
            atexit.register(self._dram_log, "final")
        except Exception as e:
            if DRAM2:
                raise
            print("[dynkv_backend_v1] DRAM tier init FAILED (running "
                  "without it):", flush=True)
            traceback.print_exception(type(e), e, e.__traceback__)
            self._dram = None
        return self._dram

    def _dram_log(self, tag):
        d = self._dram
        if d is None:
            return
        c = d.read_counters()
        last = self._dram_last or {}
        dl = {k: c[k] - last.get(k, 0) for k in
              ("hits", "misses", "segs_pool", "segs_engine", "bypass",
               "fallback", "premirror_segs")}
        steps = max(1, (c["clock"] - last.get("clock", 1)) // max(1, d.L))
        served = dl["hits"] + dl["misses"]
        hit = dl["hits"] / served if served else float("nan")
        p2 = ""
        if "verr" in c:
            p2 = (f" | p2: staged={c['v_staged']} "
                  f"flush={c['flush_pages'] - last.get('flush_pages', 0)}pg "
                  f"verr={c['verr']} valloc_fail={c['valloc_fail']} "
                  f"flush_skip={c['flush_skip']} "
                  f"GT[hot={c.get('gt_hot',0)} stg={c.get('gt_stg',0)} "
                  f"pin={c.get('gt_pin',0)}] "
                  f"GATHER[pin_bad={c.get('g_pin_bad',0)} "
                  f"stg_bad={c.get('g_stg_bad',0)}] "
                  f"flush_bad={c.get('g_flush_bad',0)} "
                  f"gt_layer={c.get('gt_layer','?')}")
        print(f"[dynkv_dram] {tag}: steps={steps} hit_rate={hit:.4f} "
              f"hits={dl['hits']} misses={dl['misses']} "
              f"dram_read={dl['segs_pool'] * d.seg_bytes / 2**20:.1f}MiB "
              f"({dl['segs_pool'] * d.seg_bytes / steps / 2**20:.3f}MiB/step) "
              f"writethrough={dl['segs_engine'] * d.seg_bytes / 2**20:.1f}MiB "
              f"premirror={dl['premirror_segs'] * d.seg_bytes / 2**20:.1f}MiB "
              f"bypass={dl['bypass']} fallback={dl['fallback']} "
              f"overflow={c['overflow']}{p2}", flush=True)
        self._dram_last = c

    def build(self, common_prefix_len, common_attn_metadata,
              fast_build=False):
        md = super().build(common_prefix_len, common_attn_metadata,
                           fast_build)
        st = self._dyn_state
        if st is not None and md.max_query_len == 1:
            # refresh per-request (n_pages, n_sel_hi, b) ONCE per step (one
            # tiny launch); the captured decode kernels read these buffers.
            _load_kernels().derive_page_params(
                md.seq_lens, st, self.block_size, WIN_PAGES, SINK_PAGES,
                abs_pages=BUDGET_ABS)
            md.dynkv = st
            if _READS_LOG:
                self._reads_step = getattr(self, "_reads_step", 0) + 1
                if self._reads_step % _READS_LOG == 0:
                    n = md.seq_lens.shape[0]
                    # page_cnt is last step's selection (post-attention) —
                    # steady-state read fraction; host sync, debug only
                    cnt = st.page_cnt[:n].float().mean(1)
                    npg = st.n_pages[:n].clamp_min(1).float()
                    frac = (cnt / npg).mean().item()
                    crate = st.cert[:n].float().mean().item()
                    clb = st.covlb[:n]
                    print(f"[dynkv_reads] step={self._reads_step} "
                          f"n_req={n} read_frac={frac:.3f} "
                          f"pages={npg.mean().item():.0f} "
                          f"cert_rate={crate:.3f} "
                          f"covlb_mean={clb.mean().item():.3f} "
                          f"covlb>=.9={100 * (clb >= 0.9).float().mean().item():.0f}%",
                          flush=True)
        if DRAM and st is not None:
            d = self._ensure_dram()
            if d is not None and not d.disabled:
                if DRAM2:
                    # P2: v-block lifecycle + flush + v_slot_mapping refresh
                    # (all device kernels, outside the graph; allocator
                    # mutation skipped for capture dummy batches).
                    d.begin_step(md.block_table, md.seq_lens,
                                 md.query_start_loc, md.max_query_len,
                                 md.slot_mapping.shape[0],
                                 capture=self._dram_capture)
                    md.dynkv_dram = d
                    if md.max_query_len > 1:
                        cm = common_attn_metadata
                        n_req = cm.num_reqs
                        sl_cpu = cm.seq_lens_cpu_upper_bound
                        if sl_cpu is None:              # async-spec-free: exact
                            sl_cpu = md.seq_lens[:n_req].cpu()
                        total_k = d.set_prefill(sl_cpu, n_req)
                        bs = self.block_size
                        maxp = (md.max_seq_len + bs - 1) // bs
                        md.dynkv_p2_prefill = (total_k, maxp, n_req)
                    else:
                        self._dram_step += 1
                        if (DRAM_LOG_EVERY
                                and self._dram_step % DRAM_LOG_EVERY == 0):
                            self._dram_log(f"step{self._dram_step}")
                else:
                    # block-reuse safety: clear pool_valid + residency for
                    # every page written this step (one launch, outside the
                    # graph).
                    d.invalidate_written(md.block_table, md.seq_lens,
                                         md.query_start_loc)
                    md.dynkv_dram = d
                    if md.max_query_len > 1 and DRAM_PREMIRROR:
                        md.dynkv_premirror = self._premirror_spans(
                            common_attn_metadata)
                    elif md.max_query_len == 1:
                        self._dram_step += 1
                        if (DRAM_LOG_EVERY
                                and self._dram_step % DRAM_LOG_EVERY == 0):
                            self._dram_log(f"step{self._dram_step}")
        return md

    def build_for_cudagraph_capture(self, common_attn_metadata):
        # Capture/warmup dummy batches carry dummy block tables and seq
        # lens: the P2 v-block allocator must not act on them (the captured
        # kernels read persistent buffers the real build() refreshes).
        self._dram_capture = True
        try:
            return super().build_for_cudagraph_capture(common_attn_metadata)
        finally:
            self._dram_capture = False

    def _premirror_spans(self, cm):
        """Host-side (r, first_page, end_page) spans of pages COMPLETED by
        this step's prefill chunks (piecewise path; a couple of tiny host
        reads per prefill step are fine)."""
        qsl = getattr(cm, "query_start_loc_cpu", None)
        sls = getattr(cm, "seq_lens_cpu", None)
        if qsl is None:
            qsl = cm.query_start_loc.cpu()
        if sls is None:
            sls = cm.seq_lens.cpu()
        bs = self.block_size
        spans = []
        for r in range(cm.num_reqs):
            ql = int(qsl[r + 1]) - int(qsl[r])
            if ql <= 1:
                continue
            sl = int(sls[r])
            p0 = (sl - ql) // bs
            p1 = sl // bs               # complete pages only
            if p1 > p0:
                spans.append((r, p0, p1))
        return spans


class DynKVAttentionBackend(FlashAttentionBackend):
    @staticmethod
    def get_impl_cls() -> type["DynKVAttentionImpl"]:
        return DynKVAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["DynKVMetadataBuilder"]:
        return DynKVMetadataBuilder

    @staticmethod
    def get_kv_cache_shape(num_blocks, block_size, num_kv_heads, head_size,
                           cache_dtype_str="auto"):
        if DRAM2:
            # K-only engine cache (spec patched to head_size_v=0): the K/V
            # axis keeps size 1 so _kv_views/select(1, 0) still applies and
            # the flat buffer bytes (num_blocks * page_size_bytes) match.
            if block_size % 16 != 0:
                raise ValueError("Block size must be a multiple of 16.")
            return (num_blocks, 1, block_size, num_kv_heads, head_size)
        return FlashAttentionBackend.get_kv_cache_shape(
            num_blocks, block_size, num_kv_heads, head_size,
            cache_dtype_str=cache_dtype_str)


_FA_PATH = "vllm.v1.attention.backends.flash_attn.FlashAttentionBackend"
_OUR_PATH = f"{__name__}.DynKVAttentionBackend"
_ANNOUNCED = False


def _patch_kv_cache_spec() -> None:
    """KVCOMP_DYN_DRAM=2: make every full-attention layer's KV-cache spec
    K-ONLY (head_size_v=0). vLLM 0.24's FullAttentionSpec is natively
    asymmetric — real_page_size_bytes = block * n_kv * (head_size +
    head_size_v) * dtype — so the engine block pool halves its page size and
    num_gpu_blocks DOUBLES at the same gpu_memory_utilization. This is the
    realized-memory half of the DRAM tier (vllm/DRAM_TIER.md P2)."""
    import dataclasses

    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    orig = Attention.get_kv_cache_spec

    def get_kv_cache_spec(self, vllm_config):
        spec = orig(self, vllm_config)
        if spec is None:
            return spec
        if type(spec) is not FullAttentionSpec:
            raise RuntimeError(
                "KVCOMP_DYN_DRAM=2 requires plain FullAttentionSpec layers; "
                f"got {type(spec).__name__} for "
                f"{getattr(self, 'layer_name', '?')!r}")
        if spec.head_size_v != spec.head_size:
            raise RuntimeError(
                "KVCOMP_DYN_DRAM=2: layer has asymmetric head_size_v "
                f"({spec.head_size_v} != {spec.head_size}) — unsupported")
        return dataclasses.replace(spec, head_size_v=0)

    Attention.get_kv_cache_spec = get_kv_cache_spec
    print("[dynkv_backend_v1] DRAM=2: patched Attention.get_kv_cache_spec "
          "-> head_size_v=0 (K-only engine block pool)", flush=True)


def register() -> None:
    """vLLM general-plugin entry point (runs in every process)."""
    global _APPLIED
    if _APPLIED or _DISABLE:
        return
    if TABLE not in _TABLES:
        raise ValueError(f"KVCOMP_DYN_TABLE={TABLE!r} not in {_TABLES}")
    if DRAM2:
        if FORCE_EAGER or V1_LOOP:
            raise RuntimeError(
                "KVCOMP_DYN_DRAM=2 is incompatible with "
                "KVCOMP_DYN_FORCE_EAGER / KVCOMP_DYN_V1_LOOP: those paths "
                "read the engine V half, which does not exist")
        _patch_kv_cache_spec()

    from vllm.platforms import cuda
    # 0.24: defined on CudaPlatformBase (CudaPlatform is the Nvml/NonNvml
    # alias). Patch the class in the MRO that actually defines it.
    target = next(k for k in cuda.CudaPlatform.__mro__
                  if "get_attn_backend_cls" in k.__dict__)
    orig = target.__dict__["get_attn_backend_cls"].__func__

    def get_attn_backend_cls(cls, *args, **kwargs):
        path = orig(cls, *args, **kwargs)
        if path == _FA_PATH:
            global _ANNOUNCED
            if not _ANNOUNCED:
                _ANNOUNCED = True
                print(f"[dynkv_backend_v1] ACTIVE table={TABLE} "
                      f"budget={BUDGET} topp={TOPP} win_pages={WIN_PAGES} "
                      f"sink_pages={SINK_PAGES} -> {_OUR_PATH}", flush=True)
            return _OUR_PATH
        return path

    target.get_attn_backend_cls = classmethod(get_attn_backend_cls)
    _APPLIED = True
    print("[dynkv_backend_v1] registered "
          "(patched CudaPlatform.get_attn_backend_cls)", flush=True)
