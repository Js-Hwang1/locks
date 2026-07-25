# Kernel interface contract (v1 production path, vLLM 0.24)

Target stack: /tmp/kvcomp_vllm24 (vLLM 0.24.0, torch 2.11, FLASH_ATTN backend).
Cache layout: kv_cache (num_blocks, 2, page, n_kv, d) bf16 [0.24; detect
(2, nb, ...) for 0.11 compat], page = engine block_size (run at 32; must also
work at 16). GQA: H query heads, n_kv KV heads, G = H/n_kv.

Selected mode (measured, ours_doc/GONOGO_REVIEW.md): **topp + kvunion** —
per-(kv,g) nucleus over exact page masses at coverage target p, unioned
across the G heads of each KV group; fixed-b as bounded-cost fallback mode.
Sinks page 0 + last W pages always attended (W=16 default per LongBench fix;
window pages counted toward coverage).

## Stage A — select_pages (per layer, per decode step, per request)
```
select_pages(q,            # (H, d) bf16 — this step's query
             kv_cache,     # engine tensor, layout above
             block_table,  # (max_pages,) int32 — this request's pages
             n_pages, seq_len, scale,
             mode,         # 0 fixed-b | 1 topp
             budget_b, topp_p, n_sink_pages=1, win_pages)
  -> page_table (n_kv, cap) int32   # selected page INDICES into block_table
     page_cnt   (n_kv,)    int32    # valid entries per KV head
     coverage   (n_kv, G)  fp32     # realized mass coverage (certificate/telemetry)
```
v1 = full exact scan: per (kv, g), logits q_g.k over all cached tokens
(kv-head-grouped: ONE pass over K scores all G heads — never re-read K per
query head), per-page logsumexp -> masses; nucleus/top-b per (kv,g); union
across g -> page_table. Envelope screen is v2 (drop-in before rescore).
cap = n_pages (allocate once at max_model_len/page; graph-safe fixed shape;
page_cnt carries the dynamic size).

## Stage B — sparse_paged_decode (per layer, per decode step)
```
sparse_paged_decode(q,          # (H, d) bf16
                    kv_cache, page_table, page_cnt, seq_len, scale)
  -> out (H, d)  # same dtype as engine output tensor
```
Online softmax (fp32 m/l/acc) over the KV head's selected pages only; the G
query heads of a group process the SAME pages (one K/V read per group —
G-tile with tl.dot). Last (partial) page masked by seq_len. Must be
launch-shape-static (graph-capturable): grid (n_kv,) or (n_kv, split_k).

Optimization pass (2026-07, HANDOFF_V2 §3): the P·V product is an fp16
tl.dot with fp32 accumulate (tensor cores; the fp32-ieee CUDA-core dot was
the 3x-off-roofline bottleneck), and split-K runs over CONTIGUOUS page
chunks of PPS = max(PPS_MIN, ceil(cnt/SPLIT)) pages (PPS_MIN = 4 at bs=1,
16 at bs>=2, chosen per launch from n_req — a capture-bucket constant).
Inactive splits exit without storing partials; the merge kernel recomputes
the active count from page_cnt and masks its loads. Measured (H200,
bs4/32K topp95, union reads 23%): 114 -> 44.9 us/layer = 2.8 TB/s
(dense FA3 batched = 172 us at 3.1 TB/s; Stage B alone = 0.26x dense).
Attention error vs fp32 gathered reference: 2.0e-4 (gate 2e-3).

## v2 — fused multi-request batched path (FULL-cudagraph-safe; the default)

One launch per stage for the WHOLE decode batch; grids over (req, kv_head
[, tile/split]) sized from ENGINE MAXIMA only; per-request dynamics
(seq_len, n_pages, b) read from persistent device buffers inside the kernels.
Zero host syncs, zero allocations, zero data-dependent host logic -> the
pipeline is capturable inside FULL CUDA graphs (verified: capture + replay
after in-place mutation of q/seq_lens/KV is bit-identical to eager rerun).

```
BatchedDecodeState(device, max_reqs, n_kv, G, head_dim, max_pages, budget_b)
  # persistent buffers, allocated ONCE in the metadata builder:
  # masses/probs (R, n_kv, G, MP) fp32, keepg int8, page_table (R, n_kv, MP)
  # int32, page_cnt (R, n_kv) int32, coverage (R, n_kv, G) fp32,
  # n_pages/n_sel_hi/b_fix (R,) int32, m/l_part (R, n_kv, SPLIT, G) fp32,
  # acc_part (R, n_kv, SPLIT, G, d) fp32.  R = max_num_seqs,
  # MP = ceil(max_model_len / page).

derive_page_params(seq_lens, st, page, win_pages, n_sink_pages)
  # ONCE per STEP (from the metadata builder, OUTSIDE the graph): refreshes
  # st.{n_pages, n_sel_hi, b_fix} from the engine's persistent seq_lens.
  # b = min(max(1, ceil(budget*S)), S) computed in fp64 (v1 host parity).

select_pages_batched(q, kv_cache, block_table, seq_lens, st, n_req, scale,
                     mode, topp_p, n_sink_pages)      # 3 launches
  # q (T, H, d) rows [0, n_req); block_table (n_req, max_blocks) int32 and
  # seq_lens (n_req,) int32 = FlashAttentionMetadata tensors (persistent).
  # Results in st.page_table/page_cnt/coverage rows [0, n_req).

sparse_paged_decode_batched(q, kv_cache, block_table, seq_lens, st, n_req,
                            scale, out)               # 2 launches
  # writes rows [0, n_req) of out (T, H, d) in place.
```

In-kernel per-request semantics (replaces ALL per-request host logic):
  * n_selectable <= 1 (the v1 backend's short-context "dense is fine" guard)
    -> attend ALL pages (exact; equals dense up to fp32-softmax numerics);
  * padded request rows (seq_len 0, runner zeroes them) -> page_cnt 0 and a
    ZERO output row (merge kernel guards l_tot == 0), never NaN.
Semantics for n_selectable > 1 are bitwise-identical to v1 select_pages
(verified: selection sets exactly equal, outputs equal at fp32 out).

## v2.1 — Stage-A screen over selection-state metadata (KVCOMP_DYN_SCREEN=1)

Default OFF; when unset the full-scan batched path is byte-identical to v2.
Batched path only. Env (the KVCOMP_* aliases survive bench_serve's
KVCOMP_DYN_* per-config scrub):
  KVCOMP_DYN_SCREEN / KVCOMP_SCREEN = 1    enable
  KVCOMP_DYN_MULT   / KVCOMP_MULT   = 4    shortlist size = mult * b
  KVCOMP_DYN_KBITS  / KVCOMP_KBITS  = 4|16 rescore dtype (16 = bf16 exact)

Pipeline (replaces `_page_mass_kernel_b`; rank/union kernels UNCHANGED;
6 launches, fixed shapes, no host syncs, FULL-cudagraph-verified):
  A0 selection_state.refresh — per-LAYER side tensors keyed by PHYSICAL
     block id (env (nb, n_kv, 2, d) bf16 lo/hi + kq (nb, n_kv, page, d/2)
     int4-packed + tag (nb, n_kv, 8) bf16 = 20.6 KB/block/layer = 15.7% of
     the 128 KB KV block; 4.2 KB / 3.2% without kq at KBITS=16), allocated
     ONCE from kv_cache.shape[0] at the first eager call (vLLM warms up
     eagerly before every capture). Incremental with content-tag
     invalidation: per finalized page, compare the page-final token's
     first 8 K channels against the stored tag; rebuild on mismatch (first
     touch, page just finalized, physical block reused) — block reuse is
     handled with zero engine lifecycle hooks and works under graph REPLAY.
  A1 `_env_screen_kernel_b` — group-max envelope upper bound
     ub(p) = max_g sum_c max(q_gc*lo_c, q_gc*hi_c) over selectable
     finalized pages (16x fewer bytes than the full K scan at page=32);
     also seeds st.masses with -inf.
  A1.5 `_shortlist_kernel_b` — per (req, kv): top-(mult*b) pages by ub
     (in-register sort threshold, b = st.b_fix device-side); emits the
     COMPACTED rescore list st.shortidx segmented [always | shortlist]
     with st.alwcnt / st.shortcnt.
  A2 `_rescore_bf16_kernel_b` (sinks + window incl. the partial last page
     — bitwise the full-scan mass math; ALL=True also covers the shortlist
     at KBITS=16) + `_rescore_int4_kernel_b` (KBITS=4: fp16 mantissa-OR
     dequant of the int4 keys against env-derived scale/zp). Pages outside
     the shortlist keep -inf mass -> probability 0: nucleus/top-b/union
     semantics are the v2 ones on the TRUNCATED distribution.

Round 2 (2026-07-03): the rank/shortlist sorts run over the SELECTABLE
slice [n_sink, n_sel_hi) only (S_PAD = next_pow2(MP - win - sink), often
HALF of P_PAD — serving max_model_len lands just past 1024 pages): rank
28.7 -> 9.7 us at serving shapes, bitwise-identical selection; rank W=16.
Engine profiler = vllm/integration/bench_profile.py (in-process core,
torch.profiler sees kernels inside FULL-graph replays): engine dense FA3
= 135.7 us/layer at bs4/32K (the microbench single-varlen-call line
overstates it at 172); per-kernel in-engine times match the graph-replay
microbench within noise. Page-table audit: layouts are reader-optimal,
no per-(layer,head) serialization; VLLM_KV_CACHE_LAYOUT=HND makes each
(kv-head, page) tile 8KB-contiguous (NHD scatters it into 32 x 256B rows
at 2KB stride) — measured ~0.5 ms/step dyn-side serving win, dense flat;
HND is also the DRAM-tier fetch-granularity layout (KERNEL_SPEC K5).
Rank+union fusion evaluated and REJECTED: union is 4.65 us TOTAL
(probs re-read included) — fusing saves < 5 us and costs 4x rank-grid
parallelism.

## CERTIFIED envelope-pruned fixed-b selection (KVCOMP_DYN_CERT=1, mode 0)

`_select_pages_batched_cert`: env screen -> top-(mult*b) shortlist by
bound + U_out (max EXCLUDED bound) -> EXACT bf16 rescore of the shortlist
-> per-head deterministic certificate tau_b > U_out + ln(page) (the
ln(page) is the LSE slack: ub bounds the max logit, an excluded page's
mass is at most ub + ln B — REQUIRED for admissibility) -> predicated
FULL rescan + re-rank of any (req, kv) group with an uncertified head ->
union. Sets equal the full scan's on EVERY input by construction; the
certificate rate only moves latency. All fixed-shape/sync-free
(FULL-cudagraph-verified; gates in test_screen.py cert_gate: sets
identical at separation std 3/30/100 with cert-rates 0 / .53-.95 /
.67-1.0 — both branches exercised). MEASURED on the real model
(Qwen3-4B, 32K): cert-rate 0-3% at mult 4-8 — the box envelope bound
does not separate at page granularity on real K, so this mode is
latency-NEGATIVE today; it is the production realization of the paper's
exactness certificate (Prop-1), and the latency win requires tighter
per-page bounds (ball/hybrid envelopes — open research lever).

Measured (bench_stageb.py, H200, CUDA-graph replay, post-optimization-pass,
bs=4 T=32K): Stage-A bytes 4.9-5.0x less at KBITS=4, 2.1x at KBITS=16.
us/layer composites: full-scan 87.8, screen-i4 m4 82.1 / m8 106.1,
screen-bf16 m4 75.0. Optimization-pass notes (2026-07): int4 rescore launch
is num_warps=1 / NS=3 (87 -> 53 us at m8; the (16, d/2) tile makes extra
warps pure partitioning overhead). Five structural rewrites (dequant
folding, row-gather supertile, channel-interleaved single dot, 2-page
unroll, 3-D (PIN,PAGE,d/2) tile) ALL converge to ~51-53 us at m8 — the
kernel is page-visit-rate/issue-limited in Triton, not bytes- or
FMA-limited. HAND-CUDA ATTEMPTED AND MEASURED (2026-07-03, i4cuda.py):
warp-per-page = 155us (smem-broadcast LSU-bound), block-per-page + float4
= 235us at full occupancy/zero spills — the fused dequant is
INSTRUCTION-PIPE-bound (nibble INT ops + int->float conversions ~95us at
this scale); Triton's mantissa-OR bitcast + tensor-core tl.dot avoid
exactly those pipes, which is why 53us stands. Beating it needs mma.sync
with smem-staged fragments (KERNEL_SPEC option-E class). i4cuda.py kept
behind KVCOMP_DYN_I4CUDA=1 (default OFF; correctness fully validated:
32/32 identical sets, graph-safe). The always-page rescore grid is bounded by sinks+window+1
(not MP). tl.sort in rank/shortlist BEATS a 33-step exact bisection
threshold (8.4 vs 11.3 us) — do not re-attempt without a single-reduction
formulation. CONFIG GUIDANCE: screen stays the BYTES pick (P2 resident
format); for pure serving latency, full-scan Stage A wins for topp95
(mult=8 shortlist reads ~80% of pages anyway), screen-bf16-m4 wins for
fixed-b (sets 100% identical there). Selection recall vs full scan
(heavy-tail synthetic, 5 seeds x 8 kv-heads): fixed-b mult=4 — sets 100%
identical at KBITS=16, recall .993 / coverage delta ~0 at KBITS=4; topp95
digs deeper into the tail — mult=8 gives recall .99 / dcov 4e-4
(mult=4: .83 / 9e-3). First-touch metadata build = one K read of the layer
(~0.75 ms bs=4/32K, once per request lifetime, amortized over its decode
steps).

## DRAM values tier (P1, dram_tier.py; active under KVCOMP_DYN_DRAM=1)

Between Stage A and Stage B on the decode path (per layer, inside the FULL
cudagraph), and a Stage-B replacement:

```
DramValuesTier(n_layers, num_blocks, n_kv, page, d, num_slots, max_reqs,
               max_pages, dtype, device, layer_names)   # builder-owned
tier.invalidate_written(block_table, seq_lens, query_start_loc)
  # once per STEP from the builder, OUTSIDE the graph (block-reuse safety)
tier.step(lidx, st.page_table, st.page_cnt, block_table, seq_lens,
          kv_cache, n_req)                              # 3 launches
sparse_paged_decode_batched_dram(q, kv_cache, block_table, seq_lens, st,
                                 n_req, scale, out, tier, lidx)  # 2 launches
  # drop-in for sparse_paged_decode_batched; V comes from the hot buffer
  # via tier.page2slot (engine-V fallback for incomplete/overflow pages)
```
Consumes st.page_table/page_cnt/m_part/l_part/acc_part and G/split from
BatchedDecodeState (read-only), and imports sparse_decode's
_merge_splits_kernel_b + select_pages._kv_views. If those interfaces change,
dram_tier.py must follow.

## Rules
- NO python in the steady-state decode path. v2: pure-decode batches replay
  as FULL cudagraphs (attention inside, zero python); mixed batches run
  piecewise and delegate to stock FA. v1 loop path kept behind
  KVCOMP_DYN_V1_LOOP=1 for A/B; eager fallback kept for debugging.
- Correctness oracle: the eager reference in integration/dynkv_plugin.py
  (topp/kvunion branches) — bitwise-equal selection sets required on test
  cases; attention output within 2e-3 of fp32 eager reference.
- Microbench target (H200, T=51.2K, page 32, p=.95): Stage A+B combined
  <= 160 us/layer (dense flash ~79 us; reads at p=.95 are ~25% of dense —
  headroom is real). Report bytes-touched alongside time.
  STATUS 2026-07-02 (post-optimization, bench_stageb.py): bs4/32K A+B =
  150us full-scan topp95 vs 172us dense batched FA3 (0.87x); Stage B alone
  44.9us = 0.26x dense. bs1/32K A+B = 77us vs 56us dense (bs=1 is
  launch/width-bound: P_PAD sort cliff + underfilled grids). Beware the
  pow2 sort-width cliff: max_model_len just past 1024 pages doubles the
  rank/shortlist sort width (rank 8.5 -> 22-28us); rank uses W=16 there.
