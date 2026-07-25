"""Exact log-sum-exp page selection -- the LOCKS objective without the summary.

src/lse computes the TRUE per-page log-sum-exp over exact q.k logits and selects
pages by it (plus forced sink + recent pages, counted in the budget). It is the
exact accuracy ceiling that LOCKS approximates. See ours_doc/LSE_SPEC.md.
"""
