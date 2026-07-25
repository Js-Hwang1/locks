# Reproducing the accuracy benchmarks

**One entrypoint.** Every accuracy cell (method x benchmark x budget) is
reproduced with a single command:

```bash
python benchmarks/run.py --method <m> --bench <b> [--budget B | --cr C] [options]
```

`run.py` reads `benchmarks/registry.py` (the single source of truth), assembles
the exact sm_120 container command, **prints it**, and runs it inside
`scripts/container_exec.sh`. Add `--dry-run` to print the command without
touching a GPU. You never hand-write the env block or remember which
`KVCOMP_*` toggle a method needs.

Where the config lives:
- **`benchmarks/registry.py`** -- method -> {family, budget style, backend, env
  extras, flags, canonical tag}; benchmark -> {runner, model, subsets, defaults};
  the sm_120 container env block; the model table. Edit this, not the sweep
  scripts.
- **`vllm/integration/runner_common.py::configure_env()`** -- the authoritative
  method -> plugin (VLLM_PLUGINS) + core `KVCOMP_*` mapping, called by every
  runner from `--method`. The registry captures only what `configure_env` does
  not: the container env block, the sweep-script extras, and the locks plugin
  materialization.

---

## Prerequisites (once per node)

Everything runs inside the NGC container via `scripts/container_exec.sh`, over a
**node-local** vLLM 0.24 stack at `/tmp/kvcomp_vllm24` (NOT on Lustre -- the FS
watchdog SIGKILLs pip). Bootstrap the stack on the node first (see
`reference-b40x4-sm120-vllm-run` / `scripts/`), then:

- Models: retrieval uses `models/Llama-3.1-8B-Instruct` (a **plain-dir symlink**
  outside the hub cache, so vLLM skips the gated-repo snapshot check on sm_120);
  reasoning uses the ungated `Qwen/Qwen3-4B`.
- GPUs: one cell per GPU; pass `--gpu <id>`. Agents must **never** submit SLURM
  (`sbatch/salloc/srun`) -- `ssh <node>-ib` into an allocated node only.
- `run.py` sets `KVCOMP_ROOT` for you (repo root); everything else is exported
  inside the container by the registry's env block.

sm_120 env-block families (auto-selected by method; see registry):
- **locksfast** (`locksfast`, `locks-r*`): no `VLLM_ATTENTION_BACKEND`; stub
  `flash_attn`; materialize the locks general-plugin dist-info. backend **v1**.
- **dynkv** (`locks-quad`, `locks-lse-cov`): no attn backend; dynkv is
  pre-registered; adds `VLLM_ENABLE_V1_MULTIPROCESSING=0`, `HF_HUB_OFFLINE=1`,
  `KVCOMP_DYN_WINDOW_PAGES=16`. backend **v0**.
- **fa** (everything else): `VLLM_ATTENTION_BACKEND=FLASH_ATTN` (FA2 on sm_120).
  backend **v1**. Override with `--attn-backend ''` to let vLLM auto-select.

---

## Methods

| `--method`      | what it is                                         | budget axis            | plugin / runner-method | tag        |
|-----------------|----------------------------------------------------|------------------------|------------------------|------------|
| `fullkv`        | dense reference (same-engine, every table needs it)| none (`dense`)         | fullkv                 | `fullkv`   |
| `locks-quad`    | **LOCKS flagship**: adaptive topp+kvunion coverage | `--cr` {0.90,0.95}     | dynkv (`locks`)        | `quad`\*   |
| `locks-lse-cov` | LOCKS coverage with exact-LSE page mass            | `--cr` {0.90,0.95}     | dynkv (`locks`)        | `lse5`\*   |
| `locksfast`     | LOCKS-Fast: fixed-budget deployable release (CLSE) | `--budget` (grid)      | locks (`locksfast`)    | `locks-fast` |
| `locks-r8i4`   | LOCKS-Fast, packed rank-8 int4 CLSE                | `--budget` (grid)      | locks (`locksfast`)    | `locks-r8i4` |
| `locks-r4`      | LOCKS-Fast, pure rank-4 anchor (no moment)         | `--budget` (grid)      | locks (`locksfast`)    | `locks-r4` |
| `locks-r2`      | LOCKS-Fast, pure rank-2 anchor (no moment)         | `--budget` (grid)      | locks (`locksfast`)    | `locks-r2` |
| `lse`           | exact log-sum-exp oracle, nrm GQA combine          | `--budget` (grid)      | lse                    | `lse-nrm`  |
| `quest`         | Quest page-max bound selection                     | `--budget` (grid)      | quest                  | `quest`    |
| `snapkv`        | SnapKV prefill-commit eviction                     | `--budget` (grid)      | snapkv                 | `snapkv`   |
| `chunkkv`       | ChunkKV chunk-level eviction (NeurIPS'25); faithful port of the official NVIDIA/kvpress `ChunkKVPress(SnapKVPress(), chunk_length=20)`, selection shared across KV heads, keeps top-(B//20) chunks | `--budget` (grid)      | chunkkv                | `chunkkv`  |
| `rkv`           | R-KV redundancy + importance eviction              | `--budget` (grid)      | rkv                    | `rkv`      |
| `magicpig`      | MagicPIG LSH sampling                              | `(K,L)` = (10,150)     | magicpig               | `magicpig` |
| `kvzip`         | KVzip context-reconstruction **(STUB)**            | `KVCOMP_KVZIP_BUDGET`  | kvzip (porting)        | --         |
| `vattention`    | vAttention adaptive-sampling **(STUB)**            | `base_rate` (not tokens)| HF hub adapter        | --         |

Budget grid (tokens per (layer, KV-head)): **{64, 128, 256, 512, 1024, 2048}**.
\* the coverage-path flagship's published tags are `quad5`/`quad10` (cr0.95/0.90)
and `lse5`; pass `--tag quad5` etc. to land in the published result dir.

Stubs are listed for discoverability but refuse to dispatch through `run.py`
until the parent finishes the port (`src/kvzip/`, `baselines/sparse-attention-
hub/`). vAttention is a different execution path entirely (HF `ModelAdapter`,
not a vLLM plugin; knob is a sampling base-rate, not a token budget) -- run it
via `baselines/smoke_vattention.py`.

## Benchmarks

| `--bench`     | runner (impl)                              | model        | axis / subsets                                  | default records |
|---------------|--------------------------------------------|--------------|-------------------------------------------------|-----------------|
| `longbenchv1` | `vllm/integration/run_longbench_vllm.py`   | llama3.1-8B  | `--subset` (14 subsets, or `all`)               | full (frac 1.0) |
| `ruler`       | `vllm/integration/run_ruler_vllm.py`       | llama3.1-8B  | `--length` {4096,8192,16384,32768} + `--subset all` (13 tasks) | frac 0.1 |
| `math500`     | `vllm/integration/run_reasoning_vllm.py`   | qwen3-4B     | fixed subset math500 (thinking ON)              | frac 0.1        |
| `aime25`      | `vllm/integration/run_reasoning_vllm.py`   | qwen3-4B     | fixed subset aime25, avg@k (~38912 tok)         | full (frac 1.0) |

LongBench-v1 subsets: `narrativeqa qasper multifieldqa_en hotpotqa 2wikimqa
musique dureader gov_report qmsum multi_news trec triviaqa samsum
passage_retrieval_en`.

The discoverable per-bench entrypoints `benchmarks/{longbenchv1,ruler,reasoning}/
run_*.py` delegate to these runners; prefer `run.py` (it also builds the env).

---

## Command matrix (one line per cell)

Retrieval (LongBench-v1, `--subset <s>`; RULER, `--length <L> --subset all`).
Reasoning (math500 / aime25; no subset flag).

```bash
# ---- FullKV dense reference (run once per benchmark; no budget) ----
python benchmarks/run.py --method fullkv --bench longbenchv1 --subset hotpotqa --gpu 0
python benchmarks/run.py --method fullkv --bench ruler --length 16384 --subset all --fraction 0.1 --gpu 0
python benchmarks/run.py --method fullkv --bench aime25 --gpu 0
python benchmarks/run.py --method fullkv --bench math500 --gpu 0
#   (match a coverage table's engine with --backend v0.)

# ---- LOCKS-Fast (fixed budget; sweep --budget over {64,128,256,512,1024,2048}) ----
python benchmarks/run.py --method locks-r8i4 --bench longbenchv1 --subset hotpotqa --budget 256 --gpu 1
python benchmarks/run.py --method locks-r4    --bench ruler --length 16384 --subset all --budget 128 --fraction 0.1 --gpu 1
python benchmarks/run.py --method locks-r2    --bench aime25 --budget 512 --gpu 1
python benchmarks/run.py --method locksfast   --bench math500 --budget 256 --gpu 1

# ---- LOCKS flagship (adaptive coverage; --cr in {0.90,0.95}; tag quad5/quad10) ----
python benchmarks/run.py --method locks-quad --bench longbenchv1 --subset qasper --cr 0.95 --tag quad5  --gpu 2
python benchmarks/run.py --method locks-quad --bench longbenchv1 --subset qasper --cr 0.90 --tag quad10 --gpu 2

# ---- exact-LSE oracle (fixed budget) ----
python benchmarks/run.py --method lse --bench longbenchv1 --subset qasper --budget 128 --gpu 3
python benchmarks/run.py --method lse --bench ruler --length 16384 --subset all --budget 128 --fraction 0.1 --gpu 3

# ---- prior-art baselines (fixed budget; magicpig has no budget) ----
python benchmarks/run.py --method quest    --bench longbenchv1 --subset hotpotqa --budget 256 --gpu 4
python benchmarks/run.py --method snapkv   --bench longbenchv1 --subset hotpotqa --budget 256 --gpu 5
python benchmarks/run.py --method rkv      --bench longbenchv1 --subset hotpotqa --budget 256 --gpu 6
python benchmarks/run.py --method magicpig --bench longbenchv1 --subset hotpotqa --gpu 7
```

Sweep a full budget grid for one (method, bench) across GPUs, e.g.:

```bash
i=0; for b in 64 128 256 512 1024 2048; do
  python benchmarks/run.py --method locks-r8i4 --bench longbenchv1 \
    --subset hotpotqa --budget $b --gpu $((i%8)) &   # one GPU per budget
  i=$((i+1)); done; wait
```

Use `--limit N` for a crash/smoke check (>= 50 records = `frac0.1` minimum for
any measured claim; `frac0.02` is smoke only).

---

## Results layout (unchanged; owned by `runner_common.leaf_dir`)

```
results/{model}-vllm/{tag}/{benchmark}/{subset}/{cr_dir}/seed{seed}/{part}/
        {metrics.json, manifest.json, ...}
```

| segment    | values                                                             |
|------------|--------------------------------------------------------------------|
| `model`    | `llama3.1-8B` (retrieval) / `qwen3-4B` (reasoning)                  |
| `tag`      | method's canonical tag (table above) or `--tag`                    |
| `benchmark`| `longbench` / `ruler` / `reasoning`                                 |
| `subset`   | LongBench subset / RULER `{length}/{task}` / `math500` / `aime25`   |
| `cr_dir`   | `B{budget}` (tokens) · `cr{C}` (coverage) · `cr0` (fullkv) · `K10L150` (magicpig) |
| `seed`     | `seed0` (single seed unless a band is requested)                   |
| `part`     | `limit{N}` > `frac{f}` > `full` (full == fraction 1.0)             |

Every measured claim needs a **same-engine FullKV line** for the identical
record subset, at `frac0.1` (>= 50 records) minimum.

---

## When the stubs land

- **kvzip**: `src/kvzip/` (config + reference scorer ready; parent finishing the
  vLLM backend + parity). Budget is `KVCOMP_KVZIP_BUDGET` (tokens/unit), NOT
  `--budget`; knobs `KVCOMP_KVZIP_{NSINK,CHUNK,PLUS,LAYERWISE,DENSE_LAYERS}`.
  To enable: drop `stub=True` in `registry.py`, add the budget-env wiring
  (`budget_style` handling for an env-carried budget), and verify parity with
  `src/kvzip/smoke_scorer.py PARITY=1`.
- **vattention**: `baselines/sparse-attention-hub/` (long-context'26 adaptive sampler).
  Runs through the hub's HF `ModelAdapter` benchmark harness, not a vLLM plugin,
  so it needs its own `--bench` dispatch (or keep it out of `run.py` and drive it
  via `baselines/smoke_vattention.py`). Knob is `base_rate_sampling`
  (epsilon=0.1, delta=0.05), not a token budget.
```
