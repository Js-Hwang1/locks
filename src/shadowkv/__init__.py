"""ShadowKV baseline (ICML'25 Spotlight, Sun et al., arXiv 2410.21465).

Faithful ACCURACY-ONLY reimplementation of ShadowKV's approximation, ported from
the official bytedance/ShadowKV @ e51904c (Apache-2.0), read-only clone at
baselines/ShadowKV.

ShadowKV's quality loss has TWO independent sources, and BOTH are reproduced:

  (1) SELECTION approximation -- chunk/landmark retrieval.  Landmarks are the
      per-chunk MEAN of the EXACT post-RoPE keys (kv_cache.py:248); at decode the
      query scores landmarks, softmax over chunks, max over the GQA group, top-k
      chunks (kv_cache.py:289-297).
  (2) RECONSTRUCTION approximation -- the selected chunks' keys are NOT the exact
      keys.  They are rebuilt from a per-SEQUENCE rank-160 SVD of the PRE-RoPE
      key cache, then RoPE'd (kv_cache.py:314-334, get_svd at :195-213).

NOTE (documented deviation from the task brief, verified in the official source):
the low-rank basis does NOT drive SELECTION -- it drives the RECONSTRUCTED KEYS
that the attention actually consumes.  Selection runs on exact-key landmarks.
Reproducing only (1) and attending over exact keys would INFLATE ShadowKV;
driving (1) from the low-rank basis would DEFLATE it.  We do neither: we
reproduce the official mechanism exactly.  See test_parity.py, which executes the
OFFICIAL ShadowKVCache class and compares against this port.

Always-exact (never approximated) parts of the attended set, all reproduced:
  * local window  : prefill_local = local_chunk*chunk_size + (L mod chunk_size)
                    exact post-RoPE keys (kv_cache.py:243-245)
  * outlier chunks: the chunks WORST summarized by their mean (min cosine
                    similarity), kept exact and excluded from the landmark table
                    (kv_cache.py:251-277)
  * generated tokens: exact (kv_cache.py:336-348)
  * ALL values V  : exact everywhere (ShadowKV offloads V, it does not compress it)
"""
from .config import ShadowkvConfig, get_active, set_active

__all__ = ["ShadowkvConfig", "get_active", "set_active"]
