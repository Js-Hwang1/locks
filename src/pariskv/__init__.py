"""Faithful ParisKV (Polar ANN KV cache + 4-bit RaBitQ rerank) for vLLM.

Pure-torch reimplementation of the SELECTION in baselines/ParisKV (analytic
PolarANN sign product-quantization + 6-tier collision + 4-bit RaBitQ reranking),
decoded through our vLLM per-q-head sparse token attention. NO custom CUDA, NO
fast-hadamard-transform, NO upstream QwenModel engine -- only ParisKV's
deterministic, fully reproducible selection. Parity-gated against the shipped
repo torch references (see src/pariskv/test_parity.py). Mirrors src/quest /
src/snapkv / src/kvzip backend contract.
"""
