# LOCKS

**Page-Local Compact Key Summaries for Efficient Long-Context Decoding.**

Research code for **LOCKS** -- the method, the evaluation harness, and faithful
implementations of the KV-cache compression baselines -- for reproducing the
accuracy and efficiency results. The pip-installable vLLM plugin is a separate,
minimal package: **[`locks-kv`](https://github.com/Js-Hwang1/locks-kv)** (`pip
install locks-kv`).

## What LOCKS is

At every decode step LOCKS gives each KV *page* a compact, query-independent
summary of its keys -- the `rki4` low-rank int-4 page summary -- and attends only
the top-`b` pages that summary ranks highest per (layer, KV-head), always keeping
the sink and most-recent pages. Because the summary closely reconstructs each page's
attention mass, a small working set (often 5-13% of the cache) reproduces
full-attention quality: within ~1 point of FullKV at budgets where prior
selectors and evictors lose 7-30+ points. Prefill is untouched (TTFT parity). One
entry point serves both **GQA** models (Llama, Qwen, GLM) and **MLA** models
(DeepSeek V2/V3/V3.2).

## Repository layout

| path | what |
|---|---|
| `src/locks/` | the LOCKS method: rki4 selector + sparse paged decode, optional DRAM value tier, and the MLA (DeepSeek latent-attention) path |
| `src/kvcomp/` | evaluation harness -- dataset loaders, scorers, and prompt construction (engine-agnostic, byte-identical scoring across methods) |
| `src/<baseline>/` | faithful baseline implementations: Quest, ShadowKV, RocketKV, R-KV, TriAttention, LazyEviction, LSE |
| `vllm/integration/` | vLLM runners (RULER, LongBench, reasoning, SWE-bench, InfiniteBench) + the LOCKS / baseline attention plugins |
| `vllm/kernels/` | the CUDA / Triton hot-path kernels |
| `benchmarks/` | benchmark entry point (`run.py`), method/model registry, reproduction notes (`REPRODUCE.md`) |

## Setup

Requires an NVIDIA GPU and Python >= 3.10. The measured runs use vLLM 0.24 +
PyTorch 2.x inside an NGC PyTorch container; `scripts/container_exec.sh` shows the
exact runtime wrapper. In brief:

```bash
pip install "vllm==0.24.*" torch triton transformers datasets
pip install -e .            # or add src/ to PYTHONPATH
export PYTHONPATH="$PWD/src:$PWD/vllm:$PYTHONPATH"
```

Model weights are pulled from the Hugging Face Hub on first use (`HF_HOME` to set
the cache location); `scripts/download_models.sh` pre-fetches the roster.

## Running the benchmarks

Every benchmark goes through `benchmarks/run.py`, which selects a method and a
benchmark and writes metrics to `results/<model>/<tag>/`:

```bash
# FullKV reference
python benchmarks/run.py --method fullkv --bench ruler --length 16384 --model llama3.1-8B

# LOCKS r4i4 at a fixed per-(layer, KV-head) token budget
python benchmarks/run.py --method locks-r4 --bench ruler --length 16384 \
    --budget 2048 --model llama3.1-8B

# a baseline (Quest / ShadowKV / RocketKV / R-KV / TriAttention / ...)
python benchmarks/run.py --method quest --bench longbenchv1 --budget 2048 --model llama3.1-8B
```

Use `--method locks-r4` for the paper's r4i4 results; `--method locks` and
`--method locks-rki4` select r8i4. See the
[reproduction guide](benchmarks/REPRODUCE.md) for benchmark commands, including
AIME26 at `--budget 512`.

Benches: `ruler`, `longbenchv1`, `reasoning` (MATH-500 / AIME), `infinitebench`,
`swebench` (**scaffold**: single-shot patch generation + oracle retrieval; emits a
SWE-bench `preds.jsonl` for *external* docker/cloud evaluation -- not runnable
in-repo yet, see `benchmarks/registry.py`), plus `efficiency` for the decode
latency measurements. LOCKS itself is configured with a single `LocksConfig`
(inline `LOCKS_CONFIG` JSON/YAML); see `src/locks/config.py`.

## Baselines

Retrieval / long-document QA: **Quest, ShadowKV, RocketKV**. Long-form
reasoning: **Quest, R-KV, TriAttention, LazyEviction**. All run in the same engine against the same FullKV
reference on identical records; the exact-LSE (read-every-key) oracle is included
as the selection ceiling.

## The vLLM plugin

For deployment (not just evaluation), install the standalone plugin:

```bash
pip install locks-kv          # import name: locks
# fixed page budget. budget_pages counts SELECTED pages only, EXCLUDING the
# always-attended sink + recent, so 126 + 1 sink + 1 recent = 128 pages =
# 2048 tokens (the paper's b at page size 16).
export LOCKS_CONFIG='{"variant":"fast","r8_rank":4,"budget_pages":126,"sink_pages":1,"window_pages":1}'
vllm serve meta-llama/Llama-3.1-8B-Instruct
```

See **[`locks-kv`](https://github.com/Js-Hwang1/locks-kv)** for the packaged
plugin and configuration reference. Benchmark evaluation and reproduction
instructions are in [this repository](benchmarks/REPRODUCE.md).

## License

Apache-2.0. See `LICENSE`.
