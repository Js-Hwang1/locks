# LOCKS-fast test suite

A release-grade correctness gate for **LOCKS-fast** (K+V resident, decode-time
page selection + sparse attention) in vLLM — single-batch **and** multi-batch
serving. Everything runs inside the NGC container on one H200.

```
tests/
  run.sh                        canonical container runner (GPU arg + pytest args)
  conftest.py                   fixtures + markers (GPU / CUDA-build / serving skips)
  _kit.py                       Stage-A/Stage-B references + synthetic case builders
  _serving.py                   in-vLLM engine harness (subprocess + token diff)
  _serving_driver.py            standalone one-engine token dumper (per config)
  test_kernels.py     [kernels] CUDA-vs-Triton bitwise kernel gates
  test_edge.py        [edge]    short-ctx / budget / sink-window / GQA / ragged / padded
  test_serving_single.py [serving]   mns=1 end-to-end gates
  test_serving_multibatch.py [serving] mns=2,4 end-to-end gates
```

## Running

```bash
tests/run.sh                      # GPU 1, full suite (kernels + edge + serving)
tests/run.sh 1 -m kernels         # only the kernel bitwise gates (fast-ish)
tests/run.sh 1 -m edge            # only the edge-case gates
tests/run.sh 1 -m 'not serving'   # everything except the slow engine gates
tests/run.sh 1 -m serving -x      # only the end-to-end engine gates, stop on first fail
tests/run.sh 1 tests/test_kernels.py::test_cuda_topb_byte_eq_triton
```

First arg is the GPU index (default **1** = the GPU granted on `h200x4-04`); the
rest pass straight to pytest. The hand-CUDA Hopper kernels build once via
`cpp_extension` (~2-3 min each) at first use and are then disk-cached under
`/tmp/kvcomp_cache24`; the session warmup fixture pays that cost up front and
skips a gate cleanly if a build fails (never a hard error).

`run.sh` sets the canonical container env (the block from
`scratch_dram_repro/run_eq.sh`) plus `$KVCOMP_ROOT/src` on `PYTHONPATH` so
`import locks` resolves. It requires the node-local vLLM stack at
`/tmp/kvcomp_vllm24` and the RULER-16K llama3.1-8B dataset for the serving gates
(both auto-skip if absent).

Tuning knobs for the serving gates (env): `LOCKS_TEST_NREQ` (6), `LOCKS_TEST_GEN`
(24), `LOCKS_TEST_LENGTH` (16384), `LOCKS_TEST_GPU_BLOCKS` (12000),
`LOCKS_TEST_GPU_UTIL` (0.55), `LOCKS_TEST_TIMEOUT` (2400s per engine).

## What each gate means

### Kernel bitwise gates (`test_kernels.py`, marker `kernels`)
The batch-noise-free regression net for any change to the hot kernels.

| gate | invariant |
|---|---|
| `test_triton_score_matches_torch` | Triton `r8_score` == torch einsum reference (score `rel|Δ|` < 2e-3); its top-b **sets** match the torch top-b reference. |
| `test_cuda_score_topb_sets_match_triton` | CUDA `r8_score` -> the selected top-b **sets** are bit-identical to Triton's; `page_table` / `page_cnt` **byte-equal**. (Raw scores differ by ~1e-4 tensor-core noise; the *sets* are the contract.) |
| `test_cuda_topb_byte_eq_triton` | On the **same** score, CUDA `topb_select` and Triton `topb_select` write byte-identical `page_table` + `page_cnt` (isolates the selector). |
| `test_cuda_score_is_deterministic` | CUDA `r8_score` run twice -> byte-identical (no race). |
| `test_decode_all_pages_equals_dense[triton/cuda]` | decode over ALL pages == full fp32 dense attention (the split-K / online-softmax / merge math). |
| `test_decode_topb_equals_restricted_dense[triton/cuda]` | decode over the selected pages == fp32 dense **restricted** to exactly those pages (attends exactly the selected set). |
| `test_cuda_decode_matches_triton_matched_split` | CUDA decode == Triton decode at **matched split-K** (`LOCKS_CUDA_PPS` pinned to the Triton `pps_min`); residual is bf16/fp16 rounding (< 5e-3). |

### Edge-case gates (`test_edge.py`, marker `edge`)
Kernel-level (synthetic paged K/KV, no engine) so they are fast and reliable.

- **short-ctx dense fallback** — when `n_selectable <= 1`, selection attends ALL
  pages (`page_cnt == n_pages`); CUDA byte-equal to Triton.
- **budget sweep** `{0.02, 0.1, 1.0}` — Triton matches the torch top-b ref, CUDA
  byte-equal; `budget=1.0` keeps every page.
- **sink/window** `(2,2)/(1,3)/(4,1)` — the always-kept sinks + window + partial
  tail are present in every set; CUDA byte-equal.
- **GQA fan-outs** `n_kv/G ∈ {8/4, 8/8, 4/8, 8/2}` — group-max union selection is
  correct; CUDA scorer yields the same sets.
- **ragged batch** — wide seq-length spread; sets match ref, CUDA byte-equal.
- **padded request rows** — state sized to `max_reqs > n_req`; the extra rows
  stay pristine (`page_cnt == 0`), no over-launch clobber.
- **empty selection** — a `page_cnt == 0` request decodes to zeros, never NaN.

### End-to-end serving gates (`test_serving_*`, marker `serving`)
Real Llama-3.1-8B in vLLM on RULER-16K, greedy + `ignore_eos` (deterministic).

**These are FLOOR gates, by design.** The strict byte-for-byte regression net is
the KERNEL suite above (CUDA vs Triton selection is *byte-equal*; their decode
matches to `<5e-3`). End-to-end, the two decode kernels still differ by ~1e-4
tensor-core rounding, which greedy decoding occasionally amplifies into a single
benign MID-STREAM token flip. (Measured: the SAME request/position, `req0@11`,
flips under BOTH `cuda-vs-triton` AND `dense-vs-FullKV` — an argmax near-tie in
that prompt, not a kernel bug.) So the reliable end-to-end contract is: **no
divergence at `t=0`** (a real decode bug flips the first token for many/all
requests) + a **high bitwise majority** + exact **determinism**.

- **matched-mns CUDA vs Triton** — `test_matched_mns_cuda_vs_triton` (mns=1 in
  `_single`, mns=2 and 4 in `_multibatch`): same page selection + wired decode;
  asserts no `t=0` divergence and `>= 66%` bitwise. LOCKS-fast keeps K+V
  resident, so the mns=2/4 variants are the multi-request regression net — a
  shared-buffer indexing bug would flip `t=0` and fail the gate. Measured 5-6/6.
- **dense(budget=1.0) vs FullKV floor** (`test_dense_vs_fullkv_floor`, mns=1):
  r8 selecting ALL pages tracks stock FlashAttention; no `t=0` divergence,
  `>= 60%` bitwise. Measured 5/6.
- **determinism** — the same config run twice (independent engines) is asserted
  **byte-identical** (mns=1 and mns=2); the LOCKS-fast path is fully reproducible
  run-to-run. Measured 6/6.

## Design notes

- Each serving config is a **separate vLLM engine subprocess** (`_serving.py` ->
  `_serving_driver.py`): `LOCKS_CONFIG`, `LOCKS_DISABLE` and the CUDA-vs-Triton
  latch are process singletons, so a fresh process is the only clean way to
  switch them. Runs are memoised per config for the session so the gold gate and
  the floor/determinism gates share the expensive engine starts.
- `use_cuda` is driven through `LOCKS_CONFIG` JSON (`{"variant":"fast","budget":…,
  "use_cuda":true/false}`), the same single-source-of-truth `LocksConfig` the
  plugin builds at `register()`.
- The references in `_kit.py` are the SAME ones the LOCKS build agents validated
  in `scratch_r8b/validate_selection.py` and `scratch_r8c/test_decode_kernel.py`,
  factored into one place (no blind duplication).

> `tests/distributed/` is a **separate** agent's tree — not owned or run by this
> suite. Run this suite with `-m 'kernels or edge or serving'` (or a `tests/test_*.py`
> path) to keep the two independent.
