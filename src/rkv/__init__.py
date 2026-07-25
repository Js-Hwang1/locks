"""Faithful R-KV (redundancy-aware KV compression, NeurIPS'25) for vLLM.

Clean reimplementation of the algorithm (the official Zefan-Cai/R-KV repo has NO
LICENSE, so its source is NOT vendored here; it is cloned read-only to
scratch_rkv_ref/ purely to validate against). See ours_doc/RKV_SPEC.md.
"""
