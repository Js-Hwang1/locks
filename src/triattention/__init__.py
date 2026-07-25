"""Faithful TriAttention (Trigonometric KV Compression) SELECTION for vLLM.

Pure-torch reimplementation of the trigonometric key SCORING in
baselines/TriAttention (Mao et al., arXiv 2604.04921; github.com/WeianMao/
triattention @81552bb, Apache-2.0): per-(layer, KV-head) precomputed pre-RoPE query
centers (q_mean_complex, q_abs_mean) scored against the post-RoPE cache keys via a
trigonometric series over a geometric offset grid, plus a magnitude (MLR) term.
Decoded through our vLLM per-q-head sparse token attention (src/sparse_kernels.
qh_decode); calibration is one-time per model (scripts/calibrate.py). NO custom CUDA
(the repo ships none for the accuracy path), NO reliance on its bespoke vLLM runtime.
Parity-gated bitwise against the shipped repo torch references (test_parity.py).
Mirrors src/pariskv / src/quest / src/shadowkv backend contract.
"""
