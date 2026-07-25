# LOCKS

**Page-Local Compact Key Summaries for Efficient Long-Context Decoding.**

Research code for **LOCKS** -- the method, the evaluation harness, and faithful
implementations of the KV-cache compression baselines -- for reproducing the
accuracy and efficiency results. The pip-installable vLLM plugin is a separate,
minimal package: **[`locks-kv`](https://github.com/Js-Hwang1/locks-kv)** (`pip
install locks-kv`).

## What LOCKS is

At every decode step LOCKS gives each KV *page* a compact, query-independent
summary of its keys -- the `r8i4` rank-8 int-4 page summary -- and attends only
the top-`b` pages that summary ranks highest per (layer, KV-head), always keeping
the sink and most-recent pages. Because the summary tracks each page's *exact*
attention mass, a small working set (often 5-13% of the cache) reproduces
full-attention quality: within ~1 point of FullKV at budgets where prior
selectors and evictors lose 7-30+ points. Prefill is untouched (TTFT parity). One
entry point serves both **GQA** models (Llama, Qwen, GLM) and **MLA** models
(DeepSeek V2/V3/V3.2).

## Repository layout

| path | what |
|---|---|
| `src/locks/` | the LOCKS method: r8i4 selector + sparse paged decode, optional DRAM value tier, and the MLA (DeepSeek latent-attention) path |
| `src/kvcomp/` | evaluation harness -- dataset loaders, scorers, and prompt construction (engine-agnostic, byte-identical scoring across methods) |
| `src/<baseline>/` | faithful baseline implementations: Quest, KVzip, ShadowKV, RocketKV, MagicPIG, R-KV, TriAttention, LazyEviction, TOVA, SnapKV, ParisKV, ChunkKV, HardKV, LSE |
| `vllm/integration/` | vLLM runners (RULER, LongBench, reasoning, SWE-bench, InfiniteBench) + the LOCKS / baseline attention plugins |
| `vllm/kernels/` | the CUDA / Triton hot-path kernels |
| `benchmarks/` | benchmark entry point (`run.py`), method/model registry, reproduction notes (`REPRODUCE.md`) |
| `configs/` | per-model and per-method configuration |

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

# LOCKS at a fixed per-(layer,KV-head) page budget
python benchmarks/run.py --method locks --bench ruler --length 16384 \
    --budget 2048 --model llama3.1-8B

# a baseline (Quest / KVzip / ShadowKV / RocketKV / R-KV / TriAttention / ...)
python benchmarks/run.py --method quest --bench longbenchv1 --budget 2048 --model llama3.1-8B
```

Benches: `ruler`, `longbenchv1`, `reasoning` (MATH-500 / AIME), `infinitebench`,
`swebench` (Verified, via the `verified-oracle` split; predictions are emitted as
a SWE-bench `preds.jsonl` for cloud evaluation), plus `efficiency` for the decode
latency measurements. LOCKS itself is configured with a single `LocksConfig`
(inline `LOCKS_CONFIG` JSON/YAML); see `src/locks/config.py`.

## Baselines

Retrieval / long-document QA: **Quest, KVzip, ShadowKV, RocketKV** (+ SnapKV,
ParisKV, ChunkKV, MagicPIG). Long-form reasoning: **Quest, R-KV, TriAttention,
LazyEviction, TOVA**. All run in the same engine against the same FullKV
reference on identical records; the exact-LSE (read-every-key) oracle is included
as the selection ceiling.

## The vLLM plugin

For deployment (not just evaluation), install the standalone plugin:

```bash
pip install locks-kv          # import name: locks
export LOCKS_CONFIG='{"variant":"fast","coverage":0.95}'
vllm serve meta-llama/Llama-3.1-8B-Instruct
```

See **[`locks-kv`](https://github.com/Js-Hwang1/locks-kv)** for the packaged
plugin, config reference, and the headline result tables.

## License

Apache-2.0. See `LICENSE`.
