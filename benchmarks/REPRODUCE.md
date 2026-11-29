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
- **locks** (`locks`, `locks-rki4`, `locks-r4`, `locks-r2`): no `VLLM_ATTENTION_BACKEND`; stub
  `flash_attn`; materialize the locks general-plugin dist-info. backend **v1**.
- **fa** (everything else): `VLLM_ATTENTION_BACKEND=FLASH_ATTN` (FA2 on sm_120).
  backend **v1**. Override with `--attn-backend ''` to let vLLM auto-select.

---

## Methods

| `--method`      | what it is                                         | budget axis            | plugin / runner-method | tag        |
|-----------------|----------------------------------------------------|------------------------|------------------------|------------|
| `fullkv`        | dense reference (same-engine, every table needs it)| none (`dense`)         | fullkv                 | `fullkv`   |
| `locks-r4`      | **LOCKS r4i4**: rank-4 int4, fixed budget; used for the r4i4 paper results | `--budget` (grid) | locks                  | `locks-r4` |
| `locks`         | LOCKS r8i4: rank-8 int4, fixed budget, full-resident, nrm combine | `--budget` (grid) | locks                  | `locks-rki4` |
| `locks-rki4`    | explicit synonym of `locks` (r8i4, fixed budget) | `--budget` (grid)      | locks                  | `locks-rki4` |
| `locks-r2`      | LOCKS r2i4: rank-2 int4, fixed budget              | `--budget` (grid)      | locks                  | `locks-r2` |
| `lse`           | exact log-sum-exp oracle, nrm GQA combine          | `--budget` (grid)      | lse                    | `lse-nrm`  |
| `quest`         | Quest page-max bound selection                     | `--budget` (grid)      | quest                  | `quest`    |
| `rkv`           | R-KV redundancy + importance eviction              | `--budget` (grid)      | rkv                    | `rkv`      |

Budget grid (tokens per (layer, KV-head)): **{64, 128, 256, 512, 1024, 2048}**.

Use `--method locks-r4` for the paper's r4i4 results. This sets
`LOCKS_RKI4_RANK=4`; `--method locks` and `--method locks-rki4` select rank 8.
The AIME26 command below uses r4i4 at `b=512` with Qwen3-4B and avg@4,
matching the configuration of the paper's reported 64.2% result.


## Benchmarks

| `--bench`     | runner (impl)                              | model        | axis / subsets                                  | default records |
|---------------|--------------------------------------------|--------------|-------------------------------------------------|-----------------|
| `longbenchv1` | `vllm/integration/run_longbench_vllm.py`   | llama3.1-8B  | `--subset` (14 subsets, or `all`)               | full (frac 1.0) |
| `ruler`       | `vllm/integration/run_ruler_vllm.py`       | llama3.1-8B  | `--length` {4096,8192,16384,32768} + `--subset all` (13 tasks) | frac 0.1 |
| `math500`     | `vllm/integration/run_reasoning_vllm.py`   | qwen3-4B     | fixed subset math500 (thinking ON)              | frac 0.1        |
| `aime26`      | `vllm/integration/run_reasoning_vllm.py`   | qwen3-4B     | fixed subset aime26, avg@k (~38912 tok)         | full (frac 1.0) |

LongBench-v1 subsets: `narrativeqa qasper multifieldqa_en hotpotqa 2wikimqa
musique dureader gov_report qmsum multi_news trec triviaqa samsum
passage_retrieval_en`.

The discoverable per-bench entrypoints `benchmarks/{longbenchv1,ruler,reasoning}/
run_*.py` delegate to these runners; prefer `run.py` (it also builds the env).

---

## Command matrix (one line per cell)

Retrieval (LongBench-v1, `--subset <s>`; RULER, `--length <L> --subset all`).
Reasoning (math500 / aime26; no subset flag).

```bash
# ---- FullKV dense reference (run once per benchmark; no budget) ----
python benchmarks/run.py --method fullkv --bench longbenchv1 --subset hotpotqa --gpu 0
python benchmarks/run.py --method fullkv --bench ruler --length 16384 --subset all --fraction 0.1 --gpu 0
python benchmarks/run.py --method fullkv --bench aime26 --gpu 0
python benchmarks/run.py --method fullkv --bench math500 --gpu 0
#   (match a coverage table's engine with --backend v0.)

# ---- LOCKS r4i4 (fixed budget; sweep --budget over {64,128,256,512,1024,2048}) ----
python benchmarks/run.py --method locks-r4   --bench longbenchv1 --subset hotpotqa --budget 256 --gpu 1
python benchmarks/run.py --method locks-r4   --bench ruler --length 16384 --subset all --budget 128 --fraction 0.1 --gpu 1
python benchmarks/run.py --method locks-r4   --bench aime26 --budget 512 --model qwen3-4B --avg-k 4 --gpu 1
python benchmarks/run.py --method locks-r4   --bench math500 --budget 256 --gpu 1


# ---- exact-LSE oracle (fixed budget) ----
python benchmarks/run.py --method lse --bench longbenchv1 --subset qasper --budget 128 --gpu 3
python benchmarks/run.py --method lse --bench ruler --length 16384 --subset all --budget 128 --fraction 0.1 --gpu 3

# ---- prior-art baselines (fixed budget) ----
python benchmarks/run.py --method quest    --bench longbenchv1 --subset hotpotqa --budget 256 --gpu 4
python benchmarks/run.py --method rkv      --bench longbenchv1 --subset hotpotqa --budget 256 --gpu 6
```

Sweep a full budget grid for one (method, bench) across GPUs, e.g.:

```bash
i=0; for b in 64 128 256 512 1024 2048; do
  python benchmarks/run.py --method locks-r4 --bench longbenchv1 \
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
| `subset`   | LongBench subset / RULER `{length}/{task}` / `math500` / `aime26`   |
| `cr_dir`   | `B{budget}` (tokens) · `cr{C}` (coverage) · `cr0` (fullkv) |
| `seed`     | `seed0` (single seed unless a band is requested)                   |
| `part`     | `limit{N}` > `frac{f}` > `full` (full == fraction 1.0)             |

Every measured claim needs a **same-engine FullKV line** for the identical
record subset, at `frac0.1` (>= 50 records) minimum.

