"""kvcomp — benchmark loaders/scorers + prompt parity for the vLLM pipeline.

The method itself (per-decode-step certified page selection) lives under
vllm/ (plugin, kernels, runners). This package keeps only the engine-agnostic
pieces: vendored benchmark loaders + scorers (byte-identical to all collected
results) and prompt construction (prompting.py).

The retired HF-transformers research harness (methods/, engine/, models/,
oracle ladder, distillation stack) is preserved in git history — see the
"Checkpoint: full research tree before vLLM-first restructure" commit.
"""
__version__ = "0.1.0"
