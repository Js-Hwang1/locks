# DynRescore — vLLM Kernel & System Architecture Spec (K1–K6)

Status: design spec, 2026-07-02. Target: the INSTALLED vLLM 0.11.0 at
`/tmp/kvcomp_vllm/vllm/` (all `vllm/...` file:line citations below are against
that tree; `OPT/...` cites this repo). GPU: H200 NVL (SM90 → FA3 is the
default FA version, `vllm/attention/utils/fa_utils.py:36-37`). flashinfer is
NOT installed in the stack (no package dir, no dist-info; the FlashInfer
backend module `vllm/v1/attention/backends/flashinfer.py:11-16` imports it
unconditionally and would `ModuleNotFoundError`; vLLM only auto-prefers it on
Blackwell, `vllm/platforms/cuda.py:338-349`).

Serving contract being productionized (v0 semantics, measured LB-v1 Δ=−0.29
@cr0.95 through vLLM, RULER 92.4/91.2/88.4 @10/5/1%):

- prefill untouched (TTFT = parity claim);
- every decode step, per layer: stage-1 envelope screen over context pages →
  shortlist → stage-2 EXACT log-mass rescore → per-head top-b page tables →
  sparse attention over [sinks | selected | recent window];
- optional runtime exactness certificate `s_(b) >= max unscanned bound + log B`
  with adaptive shortlist growth;
- v0 reference implementation: `OPT/vllm/integration/dynkv_plugin.py` (dense
  forward runs first, output overwritten in place, lines 98-156); requires
  `enforce_eager=True` + `max_num_seqs=1`. Both restrictions are removed by
  this spec (K4).

Performance envelope (measured, `OPT/vllm/test_kernels.py`, T=51,200, Qwen3-4B
shapes H=32/KV=8/d=128/B=32): current Triton pipeline 544/306/119 µs/layer at
10/5/1% budgets vs 79 µs dense FA decode. Known flaw: per-QUERY-head programs
re-read each KV head's pages G=4×. Traffic roofline at 10% budget, mult=4:
stage-1 envelopes 6.6 MB + stage-2 int4 keys 13.1 MB + winner bf16 K+V 21.0 MB
≈ 41 MB/layer vs 210 MB/layer dense — a 5.2× byte reduction, i.e. ~16 µs
roofline at H200 HBM rates. The current kernels are therefore ~30× off
roofline; the fixes are structural (K2/K3), not exotic.

---

## 0. Spec-level decisions that need measurement input FIRST

These five decisions change interfaces below; each has a cheap measurement
already runnable (or nearly) in the v0 plugin. Do them before freezing K2/K3
buffers.

### D1. Page-selection churn (sizes the whole Phase-2 DRAM tier)

- Measure: per-(layer, kv-head, query-head) overlap of the competitive
  selected-page set between consecutive decode steps. Infra EXISTS:
  `KVCOMP_DYN_CHURN_LOG` in `OPT/vllm/integration/dynkv_plugin.py:41-85`.
  Additionally log the *stage-1 shortlist* hit-rate over next-step winners
  (prefetch precision) — small plugin extension.
- Design impact:
  - overlap ≥ 80% (vLLM RFC #33980 claim): Phase-2 hot buffer of ~1.5–2× b
    pages per (layer, kv-head) suffices; per-step PCIe ≈ (1−overlap)·b·page
    bytes → hideable under stage-2 (K5 as specced).
  - overlap ~55% (DSA-preprint claim): miss traffic at 10%/51K ≈ 72 pages ×
    16 KB × 8 kv-heads... only viable with (page, kv-head)-granular fetch
    (HND host layout, K5 option b) + shortlist prefetch; if even that misses
    the TPOT budget, Phase-2 falls back to values-only-on-host
    (keys-int4 stay resident; only V fetched for winners — halves fetch bytes).
- Cheap; do before any Phase-2 code. Also resolves a live public dispute
  (reporting win for the paper).

### D2. GQA table semantics: per-QUERY-head vs per-KV-head tables

- Facts on record: v0 plugin selects per-(kv-head, query-head) — independent
  top-b per query head, per-head truncated softmax
  (`dynkv_plugin.py:137-153`). Harness ablation: "head-shared" tables cost
  −7.2 @10% and −28.6 @1% vs per-head. LB-v1 −0.29 was obtained with the
  per-query-head plugin. CAUTION: the harness "head-shared" ablation must be
  re-checked for whether it shared across the GQA group only or across ALL
  heads — these are different designs and only the former is a candidate here.
- Measure: (a) |union of the G=4 per-query-head top-b| / b distribution per
  (layer, kv-head) — one line in the churn logger; (b) quality of
  group-pooled selection (sum of per-head log-mass over the group → one top-b
  per kv-head) at MATCHED READ BUDGET, i.e. compare per-head-b-with-union-read
  vs group-shared-with-b·E[|union|/b].
- Design impact: decides K3's table format. If E[|union|] ≲ 1.5·b, adopt
  per-query-head selection + per-KV-head UNION table + per-head membership
  bitmask (recommended below); attention reads |union| pages once per group.
  If |union| ≈ G·b AND group-pooled selection holds quality at matched reads,
  collapse to one table per kv-head and drop the bitmask (simpler kernel,
  smaller metadata). Also changes the paper's budget accounting: report both
  per-head b and measured read fraction.

### D3. Shortlist multiplier m and the certificate-growth policy

- Facts: mult=4 → RULER 91.93 vs 92.38 exact-full-scan, at 40% of key reads.
- Measure: per-(layer, head) distribution of the *certifying* m — the
  smallest shortlist for which `s_(b) >= max unscanned envelope bound + log B`
  holds; and the tail probability that m=4 fails.
- Design impact: (a) fixed-m fast path (graph-capturable, K4) vs adaptive
  growth (eager-only); (b) stage-2 buffer sizes (`NCAND_MAX = m_max·b_max`);
  (c) if cert-failure is rare (<1%/head/step), the "predicated second wave"
  in K2 (one extra fixed-size launch, masked off when certified) covers it
  with zero host syncs; if common at cr0.99, budget a second wave of 2m
  unconditionally at 1% budgets.

### D4. int4 vs bf16 stage-2 rescore

- Facts: int4 selection state measured −0.25 (RULER); int4 = 4× fewer stage-2
  bytes and is MANDATORY for Phase-2 (bf16 keys will not be VRAM-resident).
- Measure: (a) end-task delta at cr0.99 specifically (int4 error hurts most
  when b is small); (b) certificate behavior: with int4 scores the
  deterministic certificate needs a dequant-error radius
  `ε_page = Σ_c |q_c|·scale_c/2` added to the bound — measure how much ε
  inflates the certifying m.
- Design impact: (a) if bf16 rescore is kept for Phase-1, stage-2 winner
  logits are EXACT and can be forwarded to K3 (skip recomputing q·k for
  winner pages — saves ~b·B·G FLOPs/head but K reads remain for V-weighting;
  minor). With int4 rescore, K3 must recompute logits from bf16 K
  (correctness of the output path), so no logit reuse — simpler interface;
  (b) K1 must produce int4 copies either way (Phase-2), so the only question
  is which tensor stage-2 READS in Phase-1. Default: int4 (one code path,
  Phase-2-identical numerics), bf16 rescore kept as an ablation flag.

### D5. Selection page size B=32 vs vLLM block_size

- Facts: all quality numbers are at B=32. vLLM CUDA supports block_size up to
  32 (`vllm/config/cache.py:24,36-38`); FA requires block_size % 16 == 0
  (`vllm/v1/attention/backends/flash_attn.py:85-86`). Default on CUDA is 16.
- Decision: run the engine with `block_size=32` so selection pages == KV pages
  (1:1 with `block_table`, no aggregation layer). Alternative (kept only if a
  32-token page regresses something engine-side): block_size=16 with
  selection at 2-page granularity — every table entry expands to 2 physical
  pages in K3, envelopes/int4 aggregated over page pairs in K1.
- Measure: FullKV parity run at block_size=32 (pure engine check) + one
  quality run at B=16 to know the envelope-tightness sensitivity in case we
  are ever forced to 16.

---

## 1. vLLM 0.11.0 integration map (verified)

Where our code attaches. On CUDA, attention executes as the opaque custom op
`torch.ops.vllm.unified_attention_with_output`
(`vllm/attention/layer.py:598-624`, registered lines 639-645 with
`mutates_args=["output", ...]` and `tags=(torch._C.Tag.cudagraph_unsafe,)`,
lines 36-38; chosen because `CudaPlatform.opaque_attention_op()` returns True,
`vllm/platforms/cuda.py:410-412` → `use_direct_call=False`,
`vllm/attention/layer.py:209`). The op looks up the layer by name in the
forward context and calls `self.impl.forward(...)` with the layer's kv_cache
and per-layer metadata (`layer.py:607-622`).

- Impl entry point we replace: `FlashAttentionImpl.forward`
  (`vllm/v1/attention/backends/flash_attn.py:422-433`), signature
  `(layer, query[num_tokens,H,d], key[num_tokens,KV,d], value, kv_cache,
  attn_metadata, output=None, output_scale=None, output_block_scale=None)`.
  KV write into the paged cache: `reshape_and_cache_flash(...)` at
  `flash_attn.py:498-507` → `torch.ops._C_cache_ops.reshape_and_cache_flash`
  (`vllm/_custom_ops.py:1605-1615`). Dense attention: `flash_attn_varlen_func`
  at `flash_attn.py:526-548` (per-request `block_table`, FA3
  `scheduler_metadata`, `s_aux` sinks).
- Metadata: `FlashAttentionMetadata` (`flash_attn.py:110-140`) — fields we
  consume: `num_actual_tokens:120`, `max_query_len:121`, `query_start_loc:122`,
  `max_seq_len:123`, `seq_lens:124`, `block_table:125`, `slot_mapping:126`.
  Built per step by `FlashAttentionMetadataBuilder.build`
  (`flash_attn.py:223-361`) from `CommonAttentionMetadata`
  (`vllm/v1/attention/backends/utils.py:44-84`; `block_table_tensor:74`,
  `slot_mapping:75`).
- Cache layout: `get_kv_cache_shape` returns
  `(2, num_blocks, block_size, num_kv_heads, head_size)`
  (`flash_attn.py:78-87`); physical layout NHD (identity stride order) or HND
  (heads before block_size) chosen by `get_kv_cache_stride_order`
  (`flash_attn.py:89-100`) via `get_kv_cache_layout()`
  (`utils.py:344-364`, env `VLLM_KV_CACHE_LAYOUT`).
- Allocation: flat int8 buffer per layer group
  (`vllm/v1/worker/gpu_model_runner.py:3772-3776`), viewed to backend shape in
  `_reshape_kv_cache_tensors` (`gpu_model_runner.py:3797-3856`; MambaSpec
  multi-tensor precedent 3857-3880; any NEW spec type raises at 3881-3882).
  Per-layer specs come from `get_kv_cache_spec`
  (`gpu_model_runner.py:4038-4145`); a module can supply its own spec —
  DeepSeek indexer precedent at 4142-4143 and
  `vllm/model_executor/models/deepseek_v2.py:461-473`.
- Block pool / slot mapping: `BlockPool`
  (`vllm/v1/core/block_pool.py:118-148,257-272`), request block tables and the
  persistent `slot_mapping` buffer in `vllm/v1/worker/block_table.py:16-39`,
  computed as `block_numbers*block_size + offsets`
  (`block_table.py:106-113`), committed each step at
  `gpu_model_runner.py:942,1033-1036`, sliced into CommonAttentionMetadata at
  `gpu_model_runner.py:1177-1184`.
- CUDA graphs: modes NONE/PIECEWISE/FULL(+compound)
  (`vllm/config/compilation.py:34-65`). PIECEWISE (default) splits the fx
  graph at `_attention_ops` — includes
  `vllm.unified_attention_with_output` (`compilation.py:354-364`, default
  applied at 567,596; split done in
  `vllm/compilation/backends.py:235-278,569-570`) — SO UNDER THE DEFAULT
  MODE, ATTENTION ALWAYS RUNS EAGER while everything around it is captured.
  FULL-graph eligibility is declared per backend via
  `AttentionCGSupport` (`utils.py:215-229`) on the metadata builder
  (`utils.py:232-235`); FA declares ALWAYS on FA3 (`flash_attn.py:174-175`);
  the runner auto-downgrades the mode from the min support
  (`gpu_model_runner.py:3611-3691`). Dispatch per batch:
  `BatchDescriptor(num_tokens, uniform_decode)`
  (`vllm/forward_context.py:31-49`), uniform_decode computed at
  `gpu_model_runner.py:2271-2274`, dispatched at 2275-2294
  (`vllm/v1/cudagraph_dispatcher.py:96-125`). Persistent input buffers:
  `gpu_model_runner.py:344-368`. `enforce_eager` kills all of this
  (`vllm/config/__init__.py:378-382`, compilation level → NO_COMPILATION at
  336-343).
- Host tier in 0.11: EXISTS but is prefix-cache-style only —
  `vllm/v1/kv_offload/` (`CPUOffloadingSpec` `cpu.py:20`, block-granular,
  `spec.py:32-36`) wired through `OffloadingConnector`
  (`vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py:42`),
  loads whole blocks on prefix hit BETWEEN steps (`:155-205,207-247`), stores
  full blocks by hash (`:249-299`). NO per-decode-step fetch path. Reusable
  parts for K5: dual-stream + pinned-host + event pattern in
  `CpuGpuOffloadingHandler` (`vllm/v1/kv_offload/worker/cpu_gpu.py:49-59,
  96-100,102-156`) and the block-copy op `ops.swap_blocks`
  (`vllm/_custom_ops.py:1645-1647`).
- Backend injection: selection is by dotted-path string in
  `CudaPlatform.get_attn_backend_cls` (`vllm/platforms/cuda.py:240,301-306`;
  explicit override 311-326, defaults 338-368 → FLASH_ATTN on SM90). There is
  NO out-of-tree backend registry in 0.11; the clean injection is a general
  plugin (same mechanism as today, `dynkv_plugin.register()`) that patches
  `get_attn_backend_cls` to return our class path, or patches
  `FlashAttentionBackend.get_impl_cls/get_builder_cls`
  (`flash_attn.py:66-75`). Recommended: patch `get_attn_backend_cls` — one
  seam, returns `DynKVAttentionBackend` which SUBCLASSES FlashAttentionBackend
  so every non-decode path inherits.
- Sparse kernels already present (surprise findings):
  1. The vendored `vllm/vllm_flash_attn/` (FA 2.7.2.post1 + FA3 .so) EXPORTS
     MInference-style per-head sparse kernels: `sparse_attn_func`
     (`flash_attn_interface.py:450-522`) and `sparse_attn_varlen_func`
     (`:525-614`), taking per-(batch, QUERY-head) `block_count/block_offset/
     column_count/column_index` — but they run on CONTIGUOUS k/v
     (`(total_k, KV, d)`), FA2-only (`torch.ops._vllm_fa2_C.fwd_sparse`,
     :505), no `block_table`, no `seqused_k`, and are wired into NOTHING in
     vLLM. Not directly usable on the paged pool (see K3).
  2. `flash_attn_varlen_func`'s `block_table` (`flash_attn_interface.py:137`,
     semantics `(batch, max_blocks)` per-request, `:377`) is head-SHARED —
     usable for request-level page sparsity (Quest-style) but not per-head.
  3. FlashInfer paged APIs are per-request CSR (`paged_kv_indptr/indices/
     last_page_len`, `vllm/v1/attention/backends/flashinfer.py:327-350,
     466-499`; indices copied straight from the request block table,
     `:1163-1181`) — no head dimension, and the package is absent anyway.

Model constants used for sizing below (Qwen3-4B): 36 layers, H=32, KV=8,
G=4, d=128, bf16. Dense KV = 4 KB/token/layer (144 KB/token total; 7.0 GB at
50K). Selection state at B=32: envelopes 128 B/token/layer + int4 keys
512 B/token/layer + per-(page,kv,channel) fp16 scale/zp 128 B/token/layer =
768 B/token/layer = 18.75% of dense KV (≈5.3× reduction when only selection
state + hot pages are resident, matching the "~5-6× HBM-resident" estimate in
`OPT/vllm/integration/dynkv_backend.py`).

---

## 2. K1 — Prefill-side metadata builder (envelopes + int4 key copies)

### Semantics: finalize-on-full (recommended realization of "incremental")

A page is selectable only after it leaves the recent window, and the window is
≥1 page, so a partially-filled page is NEVER selectable (v0 invariant,
`dynkv_plugin.py:121-124`). Therefore per-page metadata need only exist for
FULL pages, and can be computed ONCE, idempotently, from the bf16 page already
sitting in the paged cache — no running min/max state, no atomics, no
rescale-on-append problem for the int4 scales (scales are per (page, kv-head,
channel) and fixed at finalize time).

- Prefill: after `reshape_and_cache_flash` for the layer, one kernel launch
  finalizes ALL newly-completed pages of the requests in the batch
  (grid = Σ new full pages × KV).
- Decode: a page completes every `block_size` steps per request; the same
  kernel runs with a tiny grid (usually 0 or 1 page per request). Launch it
  unconditionally with a device-computed page list (no host sync); empty grid
  is skipped via a fixed-size launch with masking.

### Interface

```
dynkv_finalize_pages(
    key_cache:  (num_blocks, block_size, KV, d) bf16   # NHD view, kv_cache[0]
    pages:      (P_max,) int32   physical block ids to finalize (−1 = pad)
    env:        (num_blocks, KV, 2, d) bf16|fp8_e4m3   # [lo, hi] per page/head
    k_q:        (num_blocks, KV, block_size, d/2) uint8  # int4 packed, 2/byte
    k_sc:       (num_blocks, KV, d) fp16               # per-channel scale
    k_zp:       (num_blocks, KV, d) fp16               # per-channel zero point
) -> None   # grid (P_max, KV); each program reads one (page, kv-head) tile
```

Quantization: symmetric-with-zp per (page, kv-head, channel):
`scale = (hi−lo)/15`, `zp = lo`; envelope lo/hi are exact min/max (byproduct of
the same pass — one read of the page produces env + int4 + scales).
Storage layout: (num_blocks, KV, ...) not (num_blocks, ..., KV) — stage-1/2
programs are KV-head-grouped and want per-(page, head) contiguity; this also
matches the Phase-2 HND fetch granularity.

### Page-list construction (device-side, no syncs)

From `slot_mapping` (`flash_attn.py:503` / `block_table.py:106-113`): a page
`p` of request `r` is newly-complete in this step iff the batch wrote slot
`p*block_size + (block_size−1)` (last slot in page). One tiny Triton kernel
over `slot_mapping[:num_actual_tokens]` emits the page list. Prefill chunks
are contiguous positions, so this rule handles prefill, chunked prefill, and
decode uniformly. (Also finalize the trailing partial page of the PREFIX at
the prefill→decode transition — NOT needed under finalize-on-full because that
page stays in the window until it fills; assert this invariant in tests.)

### Allocation of env/k_q/k_sc/k_zp (integration point)

- v1 (plugin-only, ships first): side tensors per layer keyed by PHYSICAL
  block id, lazily allocated at first forward from `kv_cache.shape[1]`
  (= num_blocks, `flash_attn.py:441`). No residency management needed —
  physical ids are stable while allocated, and reuse of a freed block is
  followed by a fresh fill + finalize (idempotent overwrite). Memory is NOT
  seen by vLLM's planner: at 18.75% of KV size, either lower
  `gpu_memory_utilization` accordingly or (cleaner) scale down
  `num_gpu_blocks` via `cache_config` before engine start; document the
  accounting in the harness manifest.
- v2 (upstreamable): a custom `KVCacheSpec` packing K/V + env + int4 into
  `page_size_bytes` (MambaSpec multi-tensor precedent,
  `vllm/v1/kv_cache_interface.py:218-233`,
  `gpu_model_runner.py:3857-3880`) — planner-accounted and freed with the
  block, but requires a `_reshape_kv_cache_tensors` branch
  (`gpu_model_runner.py:3881-3882` raises otherwise) → monkeypatch in the
  plugin or an upstream PR. Do v2 only when upstreaming.

### Reuse vs write / risks / effort

- WRITE (new Triton kernel + ~150 LoC host). Nothing in-tree computes
  per-page envelopes or int4 side copies. Reuse the churn-logger pattern for
  its debug dump.
- Risks: (a) fp8 KV cache mode (`flash_attn.py:509-514`) changes the read
  dtype — out of scope, assert bf16/fp16; (b) HND layout flips key_cache
  strides — read strides from the tensor, do not assume NHD
  (v0 bug precedent: layout disambiguation in `dynkv_plugin.py:113-119`);
  (c) prefix caching: a cache-hit request reuses blocks finalized by an
  earlier request — env/int4 keyed by physical id remain VALID (same content)
  — free win, but only if metadata is never freed before the block itself.
- Cost bound (TTFT parity claim): finalize reads each key page once =
  105 MB/layer at 50K → ~3.8 GB total, ~2 ms one-off during prefill on H200.
  Measure in K6; claim parity within noise.
- Effort: 3–5 days including parity tests (env/int4 vs fp32 reference).

---

## 3. K2 — Fused per-step selection (screen → rescore → top-b → certificate)

### GQA analysis (the critical design decision)

Kernel structure: programs are KV-HEAD-GROUPED — grid `(num_decode_reqs, KV)`;
each program loads a (page, kv-head) tile ONCE and scores ALL G query heads
against it (q tile `(G, d)` in registers, `tl.dot` → `(G, B)` scores). This is
the /G traffic fix and it makes the SELECTION cost identical for per-query-head
and per-KV-head table semantics — the semantics only differ downstream:

| | per-QUERY-head tables (v0) | per-KV-head (group-shared) |
|---|---|---|
| selection quality | measured: LB −0.29, RULER 92.4 @10% | "head-shared" ablation −7.2 @10%, −28.6 @1% (re-verify scope, D2) |
| K3 traffic | union fetch: reads E[\|union\|] ∈ [b, G·b] pages/kv-head once, per-head bitmask masks scores | exactly b pages/kv-head |
| K3 kernel | needs per-head page-membership mask | no mask |
| Phase-2 fetch | same union (page,kv-head) granularity | b pages |
| metadata/step | table (KV, U_max) + bitmask (KV, U_max) uint8 (G≤8 bits) | table (KV, b_max) |

RECOMMENDATION: per-QUERY-head selection with per-KV-head UNION tables +
per-head bitmasks. Rationale: (a) quality at cr0.99 is the paper's headline
and the −28.6 head-shared collapse is fatal there; (b) union-attend traffic is
bounded by G·b but expected ≪ (intra-group selections are correlated — D2
measures E[|union|]); (c) each head still attends EXACTLY its own top-b
(bitmask), preserving the certified-exact-selection claim — attending the
union unmasked would also be sound (extra true softmax terms only move output
toward dense) but changes the method definition mid-paper; keep
`KVCOMP_DYN_UNION_ATTEND` as an ablation flag. Fallback if D2 shows
E[|union|] ≈ G·b: revisit group-shared at matched read budget.

### Interface (a fused PIPELINE: one host call, 3 kernels + 2 device top-k,
### ZERO host syncs, fixed max shapes)

```
dynkv_select(
  # inputs
  q:          (T_dec, H, d) bf16        # decode-token queries (batch-reordered
                                        #  decode-first, see K4)
  env, k_q, k_sc, k_zp                  # K1 tensors, indexed via block_table
  block_table:(T_dec, MAX_BLOCKS) int32 # FlashAttentionMetadata.block_table
                                        #  rows for decode reqs (flash_attn.py:125)
  seq_lens:   (T_dec,) int32
  budget: float, win_pages: int, n_sink_pages: int, mult m: int
  # persistent outputs (allocated once in the builder, K4)
  sel_table:  (T_dec, KV, U_MAX) int32  # physical page ids, −1 pad
  sel_bitmask:(T_dec, KV, U_MAX) uint8  # bit g set ⇔ query head g selected it
  sel_count:  (T_dec, KV) int32
  win_lse:    (T_dec, H, B_MAX) fp32    # optional: exact winner log-mass
  cert_ok:    (T_dec, H) bool           # certificate verdict (logging/growth)
) 
```

Stages (each fixed-shape, capturable):

1. `envelope_screen` — grid `(T_dec, KV, cdiv(n_pages_max, TILE))`:
   loads `env[bt[p]]` once, emits per-QUERY-head upper bounds
   `ub(h,p) = Σ_c max(q_c·lo_c, q_c·hi_c)` (`OPT/vllm/kernels/sparse_attn.py:
   28-54` logic, extended with the G dimension and paged addressing
   `env[block_table[r,p]]`), writes `(T_dec, H, n_pages_max)` fp32, −inf pads
   for p ∉ [n_sink, seq_pages − win). Also emits per-head
   `ub_max_out(h) = max over non-shortlisted` — see 4.
2. shortlist top-(m·b): `torch.topk` over the group-max of ub
   (`max_g ub(g,·)` per kv-head) → `(T_dec, KV, NCAND_MAX)` candidate pages.
   Group-max shortlist (not per-head) so stage 2 reads each candidate once per
   group. torch.topk is graph-safe on fixed shapes. b is computed on-device:
   `b = ceil(budget·(seq_pages − win − n_sink))` per request; NCAND used =
   `min(m·b, n_select)`, rest padded.
3. `rescore_exact` — grid `(T_dec, KV, NCAND_TILES)`: int4-dequant
   (`(k_q − zp_as_int)·scale` folded as fused-multiply on the fp16 scale/zp)
   or bf16 loads (D4 flag); `tl.dot((G,d),(d,B)) → (G,B)`; per-head
   `lse(g,cand) = logsumexp` (kernel 2 in `sparse_attn.py:71-101`, extended:
   G-tile, paged, int4). Writes `(T_dec, H, NCAND_MAX)` fp32.
4. per-head `torch.topk(b_max)` → per-head winner candidate indices; then
   `table_build` kernel — grid `(T_dec, KV)`: unions the G winner lists into
   `sel_table` + `sel_bitmask` (sorted-merge over ≤ G·b_max int32s in shared
   memory), computes the CERTIFICATE per head:
   `cert_ok(h) = lse_(b)(h) ≥ ub_max_out(h) + log B [+ ε_int4(h), D4]`,
   where `ub_max_out(h)` is the max stage-1 bound over pages OUTSIDE the
   shortlist (computed in stage 1; envelope bound ≥ true logit, so
   ub + log B ≥ page log-mass — admissible).
5. adaptive growth (eager mode only, K4): a SECOND fixed-size wave —
   rescore of the next m·b candidates, predicated per (req, kv-head) on
   `!cert_ok` (programs exit immediately when certified; no host decision,
   no host sync, bounded cost). Under FULL graphs the wave is always resident
   in the graph and mostly predicated off. Unbounded growth-to-certainty
   remains a research-mode flag (host loop, eager only).

### Integration point

Called from `DynKVAttentionImpl.forward` (subclass of `FlashAttentionImpl`)
on the decode segment of the batch, AFTER `reshape_and_cache_flash`
(`flash_attn.py:498-507`) and K1 finalize, BEFORE attention. Decode/prefill
split comes from the builder (K4). Everything it needs is already in
`FlashAttentionMetadata` (block_table :125, seq_lens :124) + K1 tensors.

### Reuse vs write

- REUSE: `block_score_envelope` / `block_rescore_exact` math and their fp32
  references (`OPT/vllm/kernels/sparse_attn.py:27-116`,
  `OPT/vllm/test_kernels.py` harness); torch.topk for both top-k steps.
- WRITE: G-tiling, paged addressing, int4 dequant path, batch dim,
  table_build+certificate kernel, predicated second wave. This is a rewrite
  of the two kernels' shells around reused inner math.
- REJECTED: doing top-k inside Triton (bitonic) — torch.topk on
  `(T_dec, H, NCAND_MAX)` is a solved, graph-safe op; fuse later only if
  profiling shows it matters.

### Risks

- Envelope screen at 128K contexts scans 4096 pages × KV — stage-1 becomes
  the traffic floor (6.6 MB/layer at 51K; 26 MB at 205K). Mitigation
  (Phase-1.5): fp8 envelopes (halves bytes, bound stays admissible with
  +max-quant-error slack) or hierarchical 2-level envelopes (page-of-pages).
- Register pressure: (G=4..8, d=128) q-tile + (B=32, d=128) K-tile per
  program; fits SM90 comfortably at bf16 but audit occupancy for G=8 models
  (Llama-3.1-8B: H=32, KV=8, G=4 — same; Qwen2.5-72B TP: G may reach 8).
- `b` grows with seq_len → all buffers sized at engine start from
  `max_model_len` (B_MAX = budget·max_pages, U_MAX = min(G,4)·B_MAX capped);
  VRAM cost of persistent buffers is O(max_num_seqs·KV·U_MAX) int32 —
  negligible (<20 MB at 128K/10%/seqs=16).

### Effort: 1–1.5 weeks (kernels 4–5 d, certificate + parity vs
`dynkv_plugin` reference on live prompts 2–3 d).

---

## 4. K3 — Sparse paged decode attention

### Decision: extend our Triton kernels (KV-head-grouped). Rationale:

| option | verdict |
|---|---|
| (A) Extend our `sparse_paged_decode` (Triton) | RECOMMENDED. We control per-(kv-head) tables + per-head bitmasks + paged addressing + sinks/window fusion; inner online-softmax already written and tested (`OPT/vllm/kernels/sparse_attn.py:122-216`); the /4 fix + tl.dot G-tile is exactly the K2 structure. |
| (B) vendored FA2 `sparse_attn_varlen_func` (per-head tables!) | NO for serving: contiguous K/V only (`flash_attn_interface.py:555-557`), no block_table/paged, FA2-only (`_vllm_fa2_C.varlen_fwd_sparse`, :591), unused by all of vLLM (zero call sites). Gathering winner pages into a contiguous buffer per step costs the same bytes as attention itself — doubles traffic. KEEP as a cross-check oracle in tests (feed it gathered pages, compare outputs). |
| (C) FlashInfer sparse wrappers | package absent; paged APIs are per-request CSR with no head dim (`flashinfer.py:327-350,1163-1181`). NO. |
| (D) FA3 `flash_attn_varlen_func` with a pruned per-request block_table (Quest-style union across ALL heads) | works TODAY with zero kernel work (block_table is just physical page ids; pass subset + adjusted seqused_k) but collapses to request-level sparsity: union across 8 kv-heads × 4 q-heads ≈ dense at 10%. Useful as a FAST BASELINE line ("request-level tables") in the paper, not as the method. |
| (E) CUDA from scratch / fork vllm-flash-attn `fwd_sparse` adding paged+GQA-table support | best perf ceiling (tensor-core decode like FA3's packed-GQA), but a fork of the `vllm-flash-attn` build (ABI-pinned wheel, container quirks) — 4-6 weeks. Only if Triton misses the TPOT target after tuning. |

### Interface

```
dynkv_sparse_decode(
  q:          (T_dec, H, d) bf16
  key_cache:  (num_blocks, block_size, KV, d) bf16   # kv_cache[0]
  value_cache:(num_blocks, block_size, KV, d) bf16   # kv_cache[1]
  sel_table, sel_bitmask, sel_count                  # from K2
  block_table:(T_dec, MAX_BLOCKS) int32              # for sinks + window pages
  seq_lens:   (T_dec,) int32
  n_sink_pages:int, win_pages:int, scale:float
  output:     (T_dec, H, d) — written IN PLACE into the engine's output
              buffer slice (accept_output_buffer=True, flash_attn.py:39;
              output allocated by Attention.forward, layer.py:297-302)
) -> None
```

Grid `(T_dec, KV, SPLIT)`: program iterates
`[sink pages | sel_table entries | window pages]` via
`page_ptr = key_cache[table_entry]` (physical ids — no translation), G heads
in registers, per-head running (m, l, acc) online softmax; a sel page's
`(G, B)` score tile is masked per head by `sel_bitmask` bit g (−inf where the
head did not select the page) — sinks/window unmasked. SPLIT>1 (flash-decode
style split-K over pages, then a small merge kernel reusing
`merge_attn_states`-style math, cf. `vllm/attention/ops/merge_attn_states`
import at `flash_attn.py:15`) — needed because T_dec·KV = 8 programs at bs=1
underfills H200's 132 SMs; target ≥ 4 waves.

Winner-logit reuse (`win_lse` from K2): only valid when stage-2 rescored in
bf16 (D4); saves the QK matmul for sel pages but NOT the K/V loads (V-weighting
needs per-token probs → recompute exp from per-token logits, which stage-2
would have to spill: `NCAND·B·H·2B ≈ 2.6 MB/layer` reused buffer — viable).
Implement as a flag AFTER the plain version is at target; skip if D4 lands on
int4 rescore (expected).

Remainder-(Z,U) slot: kernel support exists (`sparse_attn.py:185-194`) but the
correction was REFUTED on cwe (95→83.6, `OPT/vllm/integration/
dynkv_backend.py`); keep the flag, default OFF, do not spec effort for it.

### Integration point

`DynKVAttentionImpl.forward`: prefill tokens → delegate to parent
(`flash_attn_varlen_func` path, `flash_attn.py:516-549`, incl. FA3
scheduler_metadata and cascade); decode tokens → K2 then this kernel, writing
`output[decode_rows]`. The dense-then-overwrite v0 path
(`dynkv_plugin.py:100-155`) is DELETED — this is the 2× decode-compute
recovery.

### Risks

- Correctness at seams: page-0 sinks + window overlap when context is short
  (v0 guards `n_sel_hi <= 2 → dense`, `dynkv_plugin.py:122-124`) — keep the
  dense fallback for short sequences by delegating those rows to the parent
  FA path (they're cheap anyway).
- Numerics parity gate: outputs vs `sparse_paged_decode_ref` on random data
  AND end-task LB-v1 within ±0.1 of the v0 plugin at cr0.95 (same records) —
  regression gate before any latency claims (repo rule 1-3, `OPT/CLAUDE.md`).
- GQA packed layout: q rows for a request are contiguous in
  `(T_dec, H, d)`; loading a (G, d) tile is strided — pre-permute q to
  `(T_dec, KV, G, d)` in one cheap kernel if profiling shows bad L2 behavior.

### Effort: 1–1.5 weeks (kernel 4–5 d incl. split-K merge; parity + fallback
plumbing 3–4 d). Combined K2+K3 target: ≤ 40 µs/layer @10%/51K (roofline 16;
dense 79) → sparse TPOT < dense TPOT at T ≳ 8–16K, memory win at all T.

---

## 5. K4 — Batch > 1 and CUDA-graph compatibility

### What exists today and why it's blocked

v0 requires `enforce_eager=True` (kills ALL graphs + compilation,
`vllm/config/__init__.py:336-343,378-382`) and `max_num_seqs=1` (plugin
assumes `m.num_actual_tokens == 1`, `dynkv_plugin.py:104`).

### The path (three gates, in order)

GATE 1 — real backend, PIECEWISE graphs, batch>1 (the 90% win):
- Ship `DynKVAttentionBackend(FlashAttentionBackend)` +
  `DynKVAttentionImpl(FlashAttentionImpl)` +
  `DynKVMetadataBuilder(FlashAttentionMetadataBuilder)`; inject by patching
  `CudaPlatform.get_attn_backend_cls` (`vllm/platforms/cuda.py:240`) from the
  existing general plugin.
- KEY FACT: with the default `cudagraph_mode=PIECEWISE`, attention custom ops
  are SPLITTING OPS (`vllm/config/compilation.py:354-364`) — our entire
  select+attend pipeline runs EAGER between captured graph pieces. So
  data-dependent shapes and even the adaptive certificate loop are LEGAL
  under the default production mode; what we owe is low CPU overhead (the
  woosuk warning at `flash_attn.py:462-469`): no per-step allocations
  (persistent buffers in the builder), no `.item()`/host syncs (b, page
  lists, cert all device-side), minimal python between launches.
- Batch>1: builder calls `_init_reorder_batch_threshold(1)`
  (`utils.py:249-263`) so decodes are packed at the front of the batch
  (`reorder_batch`, `utils.py:283-298`); split rows by
  `query_start_loc`: decode rows → K2/K3, prefill rows → parent FA. Metadata
  builder precomputes `num_decodes`, per-decode-row request indices, and
  slices of `block_table`/`seq_lens` into the DynKV metadata dataclass
  (extends `FlashAttentionMetadata` with: `num_decodes:int`,
  `sel_table/sel_bitmask/sel_count/cert_ok` persistent buffer refs, K1 tensor
  refs).
- Remove `max_num_seqs=1` from the runner; keep per-request churn state
  keyed by request slot index.

GATE 2 — FULL-graph uniform-decode capture — **DONE (v2, 2026-07)**:
`DynKVMetadataBuilder` declares UNIFORM_SINGLE_TOKEN_DECODE; batched fused
kernels (select_pages_batched 3 launches + sparse_paged_decode_batched 2, per
LAYER not per request) run INSIDE the FULL decode graphs; per-request
dynamics (n_pages, b) refreshed once per step by the builder
(derive_page_params) into persistent buffers; short-context rows degrade to
attend-all in-kernel; v1 loop kept behind KVCOMP_DYN_V1_LOOP=1. Original
plan below:
- Declare `cudagraph_support = AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE`
  (`utils.py:226-227`) on the builder → runner auto-selects
  FULL_AND_PIECEWISE (`gpu_model_runner.py:3623-3663`): FULL graphs for
  uniform decode batches (dispatch keyed on `BatchDescriptor`,
  `gpu_model_runner.py:2271-2278`), PIECEWISE for mixed.
- Graph-safety requirements inside the captured region: fixed shapes → the
  fixed-m pipeline only (D3), buffers sized to `max_model_len`-derived
  B_MAX/U_MAX/NCAND_MAX at builder init (same pattern as FA3's persistent
  `scheduler_metadata`, `flash_attn.py:200-218,334-342`); stable addresses
  (runner checks them in DEBUG, `vllm/compilation/cuda_graph.py:188-196`);
  implement `build_for_cudagraph_capture` (`utils.py:300-308`) to build
  worst-case-shape metadata; adaptive growth degrades to the always-resident
  predicated second wave; certificate becomes log-only (a device counter read
  at end-of-request, not per-step).
- torch.topk with fixed k and fixed input shape is capture-safe; k must not
  depend on seq_len inside the graph → always top-B_MAX, consume only b (mask
  by rank index vs device-b) — b variation handled INSIDE kernels, not by
  shape.

GATE 3 — spec-decode (query_len>1 decode) — OUT OF SCOPE for the paper;
UNIFORM_BATCH would require q-tile > 1 in K2/K3 (mechanical but not free).
Declare unsupported; runner will keep those batches on PIECEWISE.

### Risks

- The plugin must keep patching in the ENGINE CORE process (plugin loads
  everywhere — already solved, "ACTIVE" gate in `OPT/CLAUDE.md`).
- FULL-graph capture memory: graphs captured per size bucket
  (`gpu_model_runner.py:3442-3466`) replicate our launch params, not buffers
  (persistent) — fine; but verify capture at max_num_seqs with 128K-sized
  U_MAX buffers doesn't trip the 992-size FA3 scheduler limit
  (`flash_attn.py:200-206`) — orthogonal (that's num_tokens, not our dims).
- Batch reorder interacts with cascade attention thresholds
  (`flash_attn.py:636-702`) — cascade only triggers on ≥8-request common
  prefixes; delegate cascade batches wholesale to parent (dense) and log.

### Effort: GATE 1: 1–2 weeks (backend + builder + batching + LB regression
gate). GATE 2: 3–5 days. Total with K2/K3 in place: ~2–3 weeks.

---

## 6. K5 — Phase-2 DRAM tier (full exact KV on host, hot pages in VRAM)

### Architecture

Per layer: VRAM holds (a) K1 selection state for ALL pages (env + int4 + 
scales = 768 B/token — the 5.3× resident win), (b) sinks + window pages bf16
(always resident), (c) a HOT-PAGE BUFFER: fixed pool of `N_hot` page-slots
(granularity decided by D1: whole page 128 KB, or (page, kv-head) 16 KB with
host HND layout — `VLLM_KV_CACHE_LAYOUT=HND` puts heads before block_size,
`flash_attn.py:96-97`, `utils.py:344-364`, making per-(page,head) segments
contiguous for cudaMemcpyAsync), plus (d) `residency: (num_host_pages,) int32`
map page→slot (−1 = not resident) and slot→page reverse map + clock/LRU bits.
Host: pinned mirror of the FULL bf16 KV, written once per page at K1 finalize
time (pages are immutable once full → single D2H per page, no dirty tracking),
on a dedicated d2h stream (pattern: `CpuGpuOffloadingHandler`,
`vllm/v1/kv_offload/worker/cpu_gpu.py:58-59,96-100`).

Decode-step dataflow per layer:
1. K2 stage-1 shortlist lands → PREFETCH kernel+copy: for shortlist pages
   missing from residency, enqueue H2D `cudaMemcpyAsync` batches on the h2d
   stream IMMEDIATELY — stage-2 rescore needs only int4 (resident), so the
   fetch of probable winners overlaps the entire stage-2 + top-k window
   (~30–60 µs). This is the latency-hiding trick: shortlist ⊇ winners with
   the certificate's own guarantee.
2. After top-b: winners not yet resident (shortlist-prefetch misses only) →
   blocking fetch on the h2d stream; K3 waits on the h2d event
   (`torch.cuda.Event` per layer, pattern `cpu_gpu.py:148-156`).
3. K3 reads sel pages THROUGH residency indirection:
   `page_ptr = hot_buf[residency[table_entry]]` — one extra int32 load per
   page per program.
4. Eviction: clock over slots not referenced this step (device kernel updates
   ref bits; host-side asynchronous policy is fine since eviction is
   never on the critical path — only allocation of free slots is).

### What is host-side systems code vs kernels

- HOST (systems): slot allocator + clock/LRU; stream & event lifecycle;
  transfer batching (coalesce adjacent pages into single memcpys); PCIe byte
  accounting (per-step counters, K6); host-pool block table per request
  (mirrors vLLM's, but sized to host RAM); back-pressure when h2d falls
  behind (skip-prefetch, never skip winner fetch); integration with vLLM
  block lifecycle — hook block free → release host page (subscribe via our
  builder observing block_table diffs; vLLM has no free-callback API in 0.11,
  so diff-based reclamation).
- DEVICE (kernels): residency-gather (build missing-page list from
  shortlist/winners without host sync — output is a compacted int32 list +
  count in pinned memory for the copy loop; ONE pinned readback per layer per
  step is unavoidable for issuing memcpys — alternatively use
  `cudaMemcpyBatchAsync`-style fixed-fan-out issued blind on the shortlist,
  measured choice); K1 finalize gains a D2H enqueue; K3 indirection as above.
- REUSE: `ops.swap_blocks` (`vllm/_custom_ops.py:1645-1647`) for block-granular
  copies if page-granularity fetch (D1) wins; the `kv_offload` handler
  pattern for streams/events/pinning. Do NOT reuse `OffloadingConnector` —
  it is prefix-cache save/load between scheduler steps
  (`offloading_connector.py:155-299`), wrong granularity and wrong timing;
  cite it (and vLLM RFC #33980) as the shape of what we productize.

### Budget check (why D1 gates this)

PCIe Gen5 x16 ≈ 64 GB/s ⇒ 128 KB page ≈ 2 µs. At 10%/51K, b=160/kv-head,
E[union across heads within a page... ] worst case all-miss = 160 pages ×
128 KB = 20 MB → 320 µs/layer: NOT hideable. At 80% overlap → 4 MB → 64 µs,
marginal; with shortlist prefetch overlapping stage-2 and (page,kv-head)
granularity (÷8 if selections are head-disjoint) it hides. If D1 comes back
pessimistic: values-only-on-host mode (int4 keys resident answer stage-2;
fetch only V of winners = half bytes; K exactness for winners then requires
storing bf16 K... it does not: output = Σ p_i v_i needs exact per-token
logits, which int4 K cannot give losslessly — so values-only mode pairs with
bf16-K-resident (drops resident savings to ~2.3×) or accepts int4-logit
attention (quality run needed). This trade is Phase-2's main open risk —
declare it in the paper as measured, not assumed.

### Effort: 2–4 weeks (allocator+streams 1 wk; kernels+indirection 3–4 d;
correctness under eviction/battering 1 wk; tuning 1 wk). Build LAST.

---

## 7. K6 — Measurement harness

Same-engine discipline: every number vs dense FA on the SAME engine build,
`KVCOMP_DYN_DISABLE=1` for the reference line (`dynkv_plugin.py:90-91`), same
prompts via `kvcomp.prompting` (repo rule, `OPT/CLAUDE.md`).

- TTFT / TPOT (ground truth): streaming client against the offline engine
  (AsyncLLM) recording first-token wall time and inter-token gaps; grid:
  T ∈ {8K, 32K, 50K, 128K} × budgets {10, 5, 1%} × batch {1, 4, 16} ×
  {dyn, dense}. Report TPOT p50/p95 and the TTFT delta (parity claim: K1
  finalize ≤ ~2 ms at 50K — verify).
- Per-phase device timing: CUDA-event ring buffer inside
  `DynKVAttentionImpl.forward` (eager region under PIECEWISE → safe to
  record events; under FULL graphs, wrap events outside the captured region
  only) for: K1-finalize / stage-1 / topk / stage-2 / table+cert / K3-attend /
  H2D-fetch-wait. Dump JSON at exit — reuse the churn-logger pattern
  (`dynkv_plugin.py:72-85`).
- Peak VRAM: `torch.cuda.max_memory_allocated()` + `memory_reserved()` +
  NVML total, sampled at prefill end and steady-state decode; report resident
  KV bytes explicitly (dense KV vs selection-state + hot buffer) — this is
  the paged-allocator-realizable memory claim.
- PCIe bytes (published reporting gap — report it): per-step counters
  incremented at every H2D/D2H enqueue in K5 (bytes, transfers, prefetch
  hit-rate); cross-check with NVML PCIe throughput counters over a window.
- Churn + |union| + certificate-rate logs (D1–D3) folded into the same dump.
- Baselines in the SAME engine: (a) dense FA (disable flag), (b) option D
  request-level pruned block_table (Quest-style) as the "request-level
  tables" line, (c) envelope-only selection (skip stage-2) as the
  Quest-quality line — all reuse K2/K3 with flags; Twilight head-to-head runs
  in its own harness per GONOGO queue.
- Integration: extend `OPT/vllm/integration/run_longbench_vllm.py` result
  layout (`results/<model>-vllm/<tag>/...`) with a `latency/` sibling;
  keep manifest.json recording engine config + plugin env + git rev.

Effort: 3–5 days, parallel with K4 GATE 1.

---

## 8. Build order, effort, and gates

| # | item | effort | gate to pass |
|---|---|---|---|
| B0 | D1–D3 measurements via v0 plugin (churn, union size, cert-m, block_size=32 parity) | 2–3 d, mostly GPU-idle-time | numbers in hand; D2/D3 frozen |
| B1 | K1 finalize kernel + side tensors + parity tests | 3–5 d | env/int4 match fp32 ref; TTFT delta < 5 ms @50K |
| B2 | K2 selection pipeline (KV-head-grouped, batched, no-sync, cert) | 1–1.5 wk | selected sets ≡ v0 plugin sets on live prompts; ≤ 25 µs/layer @10%/51K for stages 1–2 |
| B3 | K3 sparse decode (G-tile, paged, bitmask, split-K) | 1–1.5 wk | output parity vs ref + LB-v1 within ±0.1 of v0 @cr0.95; K2+K3 ≤ 40 µs/layer |
| B4 | K4 GATE 1: DynKV backend, batch>1, PIECEWISE, kill dense-overwrite | 1–2 wk | LB-v1 regression gate; TPOT < dense @32K bs=1 and bs=8; no enforce_eager |
| B5 | K6 harness (with B4) | 3–5 d | full latency/VRAM table for the paper |
| B6 | K4 GATE 2: FULL_AND_PIECEWISE uniform-decode capture | 3–5 d | TPOT delta vs PIECEWISE quantified |
| B7 | K5 DRAM tier + PCIe accounting | 2–4 wk | lossless quality preserved under eviction; per-step PCIe bytes reported; resident-KV ≥ 4× reduction end-to-end |

Critical path to the paper's TPOT+memory claims: B0→B1→B2→B3→B4(+B5)
≈ 5–7 weeks. B6/B7 are additive claims (capture polish; DRAM tier) and can
land during writing.

Global risks (beyond per-K): (1) vLLM version drift — everything binds to
0.11.0 file:line above; pin the container stack, re-audit on any bump.
(2) Two sparse-selection serving efforts are converging publicly (Twilight,
vLLM RFC #33980) — B0's churn measurement and B4's honest same-engine latency
are the two artifacts that must exist before a preprint. (3) The certificate
is the paper's novelty anchor: K2's cert must be DETERMINISTIC (envelope
admissibility + int4 ε-radius), never sampled — review any kernel change
against that claim ("exact top-b SELECTION", never "exact attention").
