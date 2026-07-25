"""Faithful TOVA (Token Omission Via Attention) baseline for vLLM.

TOVA, from "Transformers are Multi-State RNNs" (Oren, Hassid, Adi, Schwartz,
EMNLP 2024; arXiv:2401.06104). Official code: github.com/schwartz-lab-NLP/TOVA
(Apache-2.0, vendored read-only under baselines/TOVA for parity ONLY).

Decode-time KV EVICTION to a fixed multi-state budget C. After every attention
forward the cache is reduced to the C tokens with the highest attention weight,
where the per-token weight is the MEAN OVER ALL QUERY HEADS of the LAST query
row's post-softmax attention (baselines/TOVA/src/tova_cache.py:44). The kept-index
set is SHARED across all KV heads (a single per-(layer, sequence) selection applied
to every head via expand, tova_cache.py:47) -- unlike our per-KV-head baselines.
No sink pin, no recent-window pin: pure attention top-k (the "omission" is
permanent, which is the whole multi-state-RNN framing).

This package reimplements that omission rule in pure torch (reference.py, parity-
gated bitwise against the unmodified official TOVACache.reduce in test_parity.py)
and drives it through our vLLM per-q-head sparse token decode (src/sparse_kernels.
qh_decode). Prefill stays dense (TTFT parity); the omission score is computed from
the RESIDENT cache each step (TOVA's attention matrix is over its own bounded
resident set, so no full L x L matrix is ever needed -- see ours_doc/
TOVA_VALIDITY_2026-07-23.md). Mirrors src/rkv / src/triattention backend contract.
"""
