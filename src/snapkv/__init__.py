"""Faithful SnapKV (NeurIPS'24) for vLLM.

Clean reimplementation of SnapKVCluster.update_kv (baselines/SnapKV, which HAS a
LICENSE). Validated bitwise against it in test_parity.py. See ours_doc (SnapKV
notes) and src/quest for the backend contract.
"""
