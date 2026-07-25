"""Faithful ChunkKV (NeurIPS'25, arXiv:2502.00299) for vLLM.

Official code: NVIDIA/kvpress kvpress/presses/chunkkv_press.py (added by the
paper's first author, commit fd16d8b "add ChunkKV"; the arXiv abstract points
at github.com/NVIDIA/kvpress as the code release). The official evaluation
registration is ChunkKVPress(press=SnapKVPress(), chunk_length=20)
(evaluation/evaluate_registry.py:78), i.e. SnapKV observation-window scoring
(window 64, avg_pool kernel 5, per-GQA-group mean) pooled to contiguous chunks
(sum over KV heads -> mean over chunk tokens; selection SHARED across heads).

src/chunkkv/reference.py is a pure-torch reimplementation validated bitwise
against the unmodified upstream classes in test_parity.py. decode.py runs the
same selection one-time at first decode over the vLLM paged cache and decodes
sparsely over the kept chunks + generated tokens (contract of src/snapkv).
"""
