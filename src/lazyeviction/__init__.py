"""Faithful LazyEviction (Lagged KV Eviction with Attention Pattern Observation)
for vLLM.

Clean-room reimplementation of the decode-time eviction in the official repo
(Halo-949/LazyEviction @051d663, Apache-2.0 / MIT dual-labelled).
The official checkout in baselines/LazyEviction is used for parity tests.
The method tracks, per
(layer, query-head, token) a *Token Importance Recurrence* statistic over an
observation window during long CoT, and every ``obs_size`` decode steps -- once
the resident cache exceeds ``max_kv_capacity`` -- keeps the ``max_kv_capacity``
tokens with the highest MRI-centric importance (always retaining the ``obs_size``
most recent). Prefill is untouched (dense), exactly as the official.

The faithful math lives in reference.py (parity-gated BITWISE against the
unmodified official ``Window_LAZYKVCluster.update_kv_in_decoding`` +
``TempCache.record_recurrence`` in test_parity.py). decode.py is the paged-cache
adaptation (position-tracked, per query-head).
"""
