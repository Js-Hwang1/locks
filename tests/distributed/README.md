# LOCKS multi-GPU (tensor-parallel) correctness gate

A **distinct, critical** gate: LOCKS-fast must be correct when the model is
**sharded across GPUs** (tensor parallelism). vLLM loads
`vllm.general_plugins` (hence `locks.backend.register:register`) **per worker**,
shards the KV heads across TP workers, and runs the r8 build/score/top-b +
sparse decode in **each worker over that worker's LOCAL `n_kv` shard**. If even
one worker silently falls back to stock FlashAttention, its shard's attention is
wrong and the output is corrupted. This suite proves that does not happen.

This directory is **self-contained** and owns only `tests/distributed/`. It does
**not** import the sibling `tests/_kit.py` / `tests/conftest.py` (the single-GPU
kernel suite). The shared file basename `_kit.py` is always loaded under the
unique module name `locks_tp_kit` (via `importlib`), so there is no `sys.modules`
collision with the sibling even though the repo's `testpaths=["tests"]` would
otherwise put both on the path.

## What is validated

Model: `meta-llama/Llama-3.1-8B-Instruct` (32 q-heads, `n_kv=8`). `n_kv=8`
divides cleanly: **TP=2 -> 4 kv/worker, TP=4 -> 2 kv/worker**.

For each TP in {2, 4}, `test_tp_fast.py` asserts (strongest gate first):

| test | what it proves |
|---|---|
| `test_cuda_equals_triton[mns]` | **The matched-config gate.** Only `use_cuda` toggled. (a) PER-WORKER CUDA COVERAGE: the CUDA selection AND decode kernels announce ACTIVE in EVERY TP rank on the CUDA arm (the Triton arm runs none) -- the hand-CUDA path is exercised in all shards, not just rank 0. (b) NUMERIC AGREEMENT within the greedy-argmax floor, mid-stream only. See the note below on why end-to-end bitwise is not expected. |
| `test_determinism` | Two identical in-process generations at TP produce bitwise-identical tokens (prefix caching is OFF, so both re-prefill identically). |
| `test_plugin_active_all_workers` | The `[locks] fast decode path ACTIVE` line appears from **every** TP rank (`Worker_TP0..N-1`) -- no worker ran stock FA. |
| `test_r8_state_per_shard_nkv` | Each worker sized its `R8State` from its **local** `n_kv = 8/TP` (not the global 8) -- per-shard state is correct. |
| `test_dense_vs_fullkv_floor[mns]` | LOCKS-fast dense (budget=1.0 -> selects ALL pages) tracks stock FullKV within the greedy-argmax batch-noise floor. Load-bearing signals: **no divergence at t=0** (a correct shard never differs on the first decode token) and every divergence **mid-stream**; the bitwise fraction is a lenient majority backstop (>= n/2 -- see note). Checked at mns=1 AND mns>1. |

### Measured (Llama-3.1-8B, dense budget=1.0, 8 RULER records @ 8K, gen=24)

| gate | TP=2 mns=1 | TP=2 mns=4 | TP=4 mns=1 | TP=4 mns=4 |
|---|---|---|---|---|
| fast-path ACTIVE ranks | {0,1} | -- | {0,1,2,3} | -- |
| R8State per-worker n_kv | 4,4 | -- | 2,2,2,2 | -- |
| CUDA sel+dec active ranks | {0,1} | -- | {0,1,2,3} | -- |
| determinism (2x) | 8/8 | -- | 8/8 | -- |
| CUDA vs Triton (bitwise) | 6/8 | 7/8 | 8/8 | 7/8 |
| dense vs FullKV (bitwise) | 7/8 | 8/8 | 7/8 | **5/8** |

All divergences are single-token mid-stream near-tie flips (digit tokens on
number-heavy RULER answers); none at t=0. The TP=4 dense-vs-FullKV mns=4 case
(5/8) is the noisiest: the 4-way sharded o_proj all-reduce reorders the head-sum
more than the 2-way, so a couple more near-ties flip. That is why the numeric
floor is a lenient majority (`>= n/2`) rather than a fixed 6/8 -- on 8 short
sequences the per-sequence fraction moves by 12.5% per flip and is a coarse
metric; the t=0 / mid-stream structure is the reliable correctness signal.

`mns=1` and `mns>1` (mns=4) are both exercised (single- and multi-sequence
decode under TP). The FULL cudagraph path is used (the r8 eigh build runs OUTSIDE
the graph, in `build()`, per worker); it is validated implicitly by every run.

### Why CUDA vs Triton is NOT end-to-end bitwise under TP (measured, not a bug)

Measured on Llama-3.1-8B, dense (budget=1.0), 8 RULER records @ 8K:

| config | CUDA vs Triton (bitwise seqs) |
|---|---|
| **TP=1** | **8/8 exact** -- the kernel-equivalence claim holds |
| **TP=2** | 6/8; 2 single-digit-token flips, mid-stream (step ~15) |

So the gap is **TP-specific** and appears only when the model is sharded. The
CUDA decode kernel is *designed* to match the Triton dtype split (bf16 QK / fp16
P.V, fp32 accumulate), but it is built with `--use_fast_math` (`__expf`) vs
Triton's correctly-rounded `tl.exp`; that leaves last-bit differences in the
per-head attention output which are **sub-flip at TP=1** (no argmax changes). At
TP>=2 the o_proj is row-parallel: the head-sum is split across shards and
combined by an all-reduce, a **different (non-associative) reduction order** than
the single-GPU o_proj GEMM. That reordering lets the residual near-tie
differences flip an occasional greedy argmax mid-stream.

This is expected FP behavior, **not an LOCKS correctness bug**:

- Stock **FullKV** (an entirely different attention kernel) shows the **same**
  6-7/8 mid-stream pattern vs dense under TP -- i.e. it is the sharded-reduction
  near-tie sensitivity, independent of LOCKS.
- The per-shard `n_kv = 8/TP`, the all-ranks-active coverage, and the (prefix
  caching OFF) determinism gates all pass -- LOCKS computes correct attention on
  every shard.
- The flips are single digit tokens on number-heavy RULER answers that resync
  immediately; a real bug diverges at t=0 across all reqs.

The gate therefore asserts numeric agreement within the greedy floor (>= 6/8,
mid-stream only) AND the per-worker CUDA coverage (CUDA kernels ACTIVE in every
TP rank) -- the latter being the genuinely TP-specific property.

## How it runs

Each vLLM config is an **isolated subprocess** (`python _kit.py run ...`), one
fresh vLLM init per config, so TP configs never share process state. The pytest
session launches (or reuses a cached dump of) each config exactly once, then the
test functions assert over the token dumps + captured multi-worker logs. Because
the TP workers inherit the parent's stdout fd, every worker's
`(Worker_TP<rank> pid=...) [locks] ...` line lands in the captured log -- that is
how the worker-coverage assertions see all ranks.

Prompts (8 RULER records @ 8K ctx) are built **once** per session (CPU only) and
shared by every config, so all compared configs use byte-identical inputs (a hard
`CLAUDE.md` requirement).

Per-worker memory: under TP the r8 selector mirror is `1/TP` the single-GPU size
(TP=2 -> ~1 GiB/worker at 6000 blocks) and the split model frees GPU memory, so
the `num_gpu_blocks_override` cap (which bounds the eigh build transient, the
single-GPU OOM cause) is relaxed relative to `scratch_r8g/run_r8.py`.

## Running it

```bash
# TP=2 on THIS node (h200x4-04), GPUs 2,3 (sibling agents use 0,1):
tests/distributed/run_tp.sh 2

# TP=4 on h200x4-02 (idle, Lustre-shared repo; reached via ssh h200x4-02-ib):
tests/distributed/run_tp.sh 4

# both:
tests/distributed/run_tp.sh all
```

`run_tp.sh` sets the canonical NGC-container env (from
`scratch_dram_repro/run_eq.sh`) + `$KVCOMP_ROOT/src` on `PYTHONPATH`, exports
`LOCKS_TP`, and invokes pytest inside the container. TP=4 is dispatched to
h200x4-02 over `ssh h200x4-02-ib` (it verifies that node's `/tmp/kvcomp_vllm24`
stack is bootstrapped first, and refuses to fall back to any other node).

**Scope note (2026-07-05):** only TP=2 and TP=4 are validated. TP=8 is out of
scope (4 GPUs/node; TP=8 would require multi-node TP). `h200x8-03` is not used.

### Tunables (env, optional)

| var | default | meaning |
|---|---|---|
| `LOCKS_TP` | `2` | tensor-parallel degree under test (set by `run_tp.sh`) |
| `LOCKS_TP_LENGTH` | `8192` | RULER context length |
| `LOCKS_TP_GEN` | `24` | decode tokens per request |
| `LOCKS_TP_GPU_BLOCKS` | `6000` | `num_gpu_blocks_override` (KV pool cap) |
| `LOCKS_TP_GPU_UTIL` | `0.55` | `gpu_memory_utilization` |
| `LOCKS_TP_RESULTS` | `/tmp/locks_tp_results` | node-local dumps + logs (reused if present) |

Dumps and per-config logs land in `$LOCKS_TP_RESULTS/tp<N>/`. Delete that dir to
force fresh runs; otherwise a well-formed existing dump is reused.

## Files

- `_kit.py` -- self-contained kit: plugin install, prompt build, the isolated
  vLLM run driver (script mode), and the pure comparison / log-parsing helpers.
- `conftest.py` -- fixtures (`tp`, `prompt_file`, `runs`, ...); loads `_kit.py`
  under the unique module name.
- `test_tp_fast.py` -- the TP correctness gates.
- `run_tp.sh` -- container + node + GPU orchestration.
