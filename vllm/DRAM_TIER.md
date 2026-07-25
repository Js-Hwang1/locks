# DRAM tier design — zero host code in the decode loop

## Memory + latency hierarchy (the target; measured-vs-target labelled)

Two independent wins, both driven by "attend to significantly fewer KV":

MEMORY (resident-VRAM reduction), staged:
- P2 — V OFFLOAD (BUILT; measured 2026-07-03): engine cache is K-only
  (head_size_v=0), exact V lives in a pinned host pool. MEASURED same-workload
  peak VRAM 96.7 -> 59.6 GiB = 37.1 GiB / 38% saved (K bf16 resident, V cold).
  Resident KV ~= K only ~= 50% of FullKV, + int4 selection state (~15% of C).
- P3 — int4-RESIDENT K (SPEC/TARGET, NOT built): quantize the RESIDENT K to
  int4 (exact bf16 K cold in the host pool alongside V); Stage-A scans the
  int4 K directly (the certificate's int4-interval bound already makes this
  sound — ours_doc/CERT_BOUNDS_RESEARCH.md). Resident KV -> int4 K (~6% of
  FullKV KV bytes) + selection state. TARGET ~5-6x resident-KV reduction.
  Gates: same lossless bar as P2; measured per-component byte budget.
  NOTE: today int4 is ONLY selection state (Stage-A screen + cert bound), NOT
  the attention K. Attention K is bf16. P3 = make the resident attention K
  int4 too.

LATENCY / THROUGHPUT (attend fewer KV -> fewer reads/step): sparse decode
reads sink+window+union pages (~1-14% of context) for the actual attention
vs dense reading 100%. Net TPOT vs dense = Stage-A mass scan (currently full
bf16 K) + Stage-B sparse attention, vs dense fused FA. GAIN is NOT assumed —
it MUST be profiled per context length (see bench below); the Stage-A full-K
scan is the floor, which int4-K scanning (P3) shrinks 4x. Throughput win at
scale = more concurrent requests / longer context in the freed HBM (needs the
multi-request path correct — WIP).

ALL numbers in this doc are MEASURED unless tagged (SPEC/TARGET). Re-profile,
do not inherit.

# DRAM tier design (original) — zero host code in the decode loop

Principle: the latency question is not "Python vs Rust" — ANY host-driven
per-step logic (miss handling, copy scheduling, even cudaMemcpyAsync launches)
costs round-trips and breaks CUDA-graph capture. The design below has NO
per-step host participation: every per-step decision runs in device kernels,
the whole step is graph-capturable, and host code (any language) runs only at
startup/teardown. A native-language (C++/Rust) component is welcome for the
setup/allocator layer, but it is out of the hot loop by construction.

## Memory plan
- Full exact KV per layer lives in PINNED, DEVICE-MAPPED host memory
  (cudaHostAlloc(cudaHostAllocMapped) — UVA zero-copy: GPU kernels read DRAM
  directly over PCIe at near-peak bandwidth for coalesced 16KB+ segments).
  Written once per page at page-finalize (same hook as envelope/int4 builder).
- VRAM holds: int4 selection keys + envelopes (~15% of C), the HOT-PAGE
  BUFFER (fixed slot array, size = S slots per (layer, kv-head)), and a
  device-resident RESIDENCY MAP: page_id -> slot (int32, -1 = cold), plus an
  LRU clock array (uint32 per slot).

## Per decode step (all device-side, one captured graph)
1. Stage A (select_pages) runs on int4 keys + envelopes — always VRAM-resident,
   never misses.
2. MISS-DIFF kernel: for the selected page_table, gather residency map ->
   split into (hit slots, miss page ids). Sync-free compaction (prefix sums).
3. GATHER kernel: for each miss, copy the page's exact K/V from mapped DRAM
   into a victim slot (LRU clock choose + update, atomics), coalesced
   128B-lane reads. This IS the "call KV from DRAM" — a kernel, not a memcpy,
   so it is graph-capturable and needs no host involvement. Runs on a side
   stream started by the graph; overlap with Stage-A epilogue + Stage-B on
   hit pages (split-phase attention: hits first, misses joined via event).
4. Stage B (sparse_paged_decode) indexes the HOT BUFFER via the updated
   slot table (one extra indirection vs engine cache; kernel change is an
   address-computation branch).
5. Telemetry counters (hits, misses, bytes) accumulate in device memory;
   host reads them once per request, not per step.

## Sizing (from measured D1 churn 0.62-0.65 @ p=.95 reads ~25% of pages)
- Naive (buffer == working set): miss ≈ 35% of read set/step — PCIe-bound.
- Buffer 2-3x working set: reuse distance >> 1 step; expected hit rate
  0.85-0.95 (to be measured, not assumed — bench below).
- Hard feasibility number: sustained ZERO-COPY GATHER BANDWIDTH on H200
  (pinned DRAM -> HBM via kernel reads). If ~20+ GB/s, a 16K-context
  p=.95 miss stream (few MB/step) hides under Stage-A/B compute; if far
  below, fall back to batched cudaMemcpyAsync with a persistent copy thread
  (host code, but a dedicated C++ thread outside Python — the one place a
  native component becomes hot-path).

## Phasing
- P0 (DONE, GO): standalone prototype + microbench of steps 2-3 (residency
  map, miss-diff, LRU gather) on synthetic data; sustained zero-copy floor
  34.9 GB/s (threshold 20) -> results/qwen3-4B-vllm/bench/dram_p0.json.
- P1 (DONE): VALUES-COLD tier behind KVCOMP_DYN_DRAM=1 in the v2 batched
  backend (dram_tier.DramValuesTier + sparse_paged_decode_batched_dram;
  wiring in dynkv_backend_v1.py). v1 = MIRROR mode: the engine V half stays
  allocated (every fallback is bitwise-correct); V bits are duplicated in a
  pinned mapped pool, decode winner V pages are gathered into a VRAM
  hot-page buffer per step, Stage B reads V through the page2slot residency
  map. Block-reuse/prefix-cache/chunked-prefill safety = one
  invalidate_written launch per step from the metadata builder (outside the
  graph) + lazy write-through at first miss; prefill premirror
  (KVCOMP_DYN_DRAM_PREMIRROR, default on) pre-populates the pool so decode
  misses are DRAM-sourced. FULL cudagraph capture works with the tier
  INSIDE the graph (5+5 launches/step/layer). Verified: samsum limit6
  score 43.84 == non-DRAM reference exactly; standalone bitwise-equivalence
  suite incl. reuse/overflow/graph-replay.
- P2 (design 2026-07-03, KVCOMP_DYN_DRAM=2): realize the VRAM saving.
  * ALLOCATION: vLLM 0.24's FullAttentionSpec is natively asymmetric —
    real_page_size_bytes = block * n_kv * (head_size + head_size_v) *
    dtype. Plugin patches the runner's spec construction to head_size_v=0
    for our layers => the engine block pool is K-ONLY and num_gpu_blocks
    for the same gpu_memory_utilization DOUBLES (the realized saving).
    DynKVAttentionBackend.get_kv_cache_shape returns (nb, 1, page, n_kv,
    d); _kv_views handles the K-only tuple.
  * V-STAGING POOL (the "prefill surgery"): a per-layer paged V pool
    (nv_blocks, page, n_kv, d) + host-side v_block_table (n_req,
    max_blocks; -1 = not staged) + free-list allocator that runs in the
    metadata builder (host, outside graphs, prefill-rate). Lifecycle:
    v-block allocated when a page is first written; FREED once the page
    is (a) finalized, (b) flushed to the pinned host pool, and (c) its
    request is PAST PREFILL (a prefilling request keeps its whole prefix
    staged — causal chunked prefill reads all prior V). Steady-state
    decode holds ~1-2 v-blocks/request (partial page + pending flush);
    nv_blocks ~= 2 x max_model_len/page + 4 x max_num_seqs (~130 MB/layer
    at 33K — bounded, vs the ~half-of-cache V it replaces).
  * WRITE PATH: bypass reshape_and_cache_flash (it wants a symmetric
    cache): two tiny scatter kernels write K -> engine cache via the
    engine slot_mapping and V -> v_pool via a v_slot_mapping the builder
    derives from v_block_table.
  * PREFILL ATTENTION: bypass super().forward. Gather the batch's K
    (engine pages) and V (v_pool pages) into a contiguous varlen scratch
    (max ~2 x max_model_len tokens, reused across layers) and call
    flash_attn_varlen_func on contiguous KV (FA takes ONE block table for
    both halves, so paged-K + differently-paged-V cannot feed the paged
    path). Cost: O(prefix) HBM copies per chunk-layer ~= 5-15 ms total
    per 32K request against a ~2.8 s prefill — TTFT parity preserved. No
    PCIe on the prefill path (V comes from the staging pool, not host).
  * DECODE: P1 machinery unchanged except the Stage-B "engine-V
    fallback" branch becomes a v_pool lookup (v_block_table indirection)
    for the non-finalized partial page; finalized pages: hot buffer hit
    or LRU gather from the pinned host pool (P1 kernels). Finalize-flush:
    per-step device copy v_pool -> host pool for pages finalized this
    step (extends the P1 write-through), v-block freed next build().
  * GATES: generation parity vs the P1 line (same tokens at limit-N,
    samsum-limit6 score identity); TTFT delta < 2% at 32K; peak-VRAM +
    num_gpu_blocks accounting table (the paper's realized-memory row);
    then hit-rate vs buffer size; side-stream gather overlap stays the
    follow-up.
