"""Bitwise parity: src/rkv/reference.rkv_update_kv must equal the OFFICIAL
R1KV.update_kv (run from scratch_rkv_ref/, never vendored). CPU. Run:
    RKV_REF=/abs/path/to/scratch_rkv_ref python src/rkv/test_parity.py

Both packages are named `rkv`, so the official one owns the `rkv` package name
(via RKV_REF on sys.path) and OURS is loaded by explicit file path.
"""
from __future__ import annotations

import importlib.util
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("our_rkv_ref",
                                               os.path.join(_HERE, "reference.py"))
_our = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_our)
rkv_update_kv = _our.rkv_update_kv

REF = os.environ.get("RKV_REF", "scratch_rkv_ref")
sys.path.insert(0, REF)
from rkv.compression import R1KV  # official (read-only, from scratch)  # noqa: E402


def _one(budget, S, window=8, kernel=7, kvh=2, groups=4, d=128, seed=0):
    torch.manual_seed(seed)
    qh = kvh * groups
    key = torch.randn(1, kvh, S, d)
    val = torch.randn(1, kvh, S, d)
    q = torch.randn(1, qh, window, d)          # the last `window` queries

    kc, vc, _ = rkv_update_kv(key, q, val, budget=budget, window_size=window,
                              kernel_size=kernel)
    off = R1KV(budget=budget, window_size=window, kernel_size=kernel,
               record_kept_token_indices=False)
    ko, vo = off.update_kv(key, q, val)

    ek = (kc - ko).abs().max().item()
    ev = (vc - vo).abs().max().item()
    return ek, ev, (kc.shape == ko.shape), kc.shape[-2]


def main():
    cases = [
        dict(budget=128, S=400), dict(budget=128, S=300, window=8),
        dict(budget=256, S=1000, window=32, kernel=5),
        dict(budget=64, S=200, kvh=4, groups=1),   # MHA (no GQA)
        dict(budget=64, S=50),                      # S < budget -> no-op
    ]
    worst = 0.0
    for c in cases:
        ek, ev, ok, kept = _one(**c)
        worst = max(worst, ek, ev)
        print(f"  budget={c['budget']:>4} S={c['S']:>4} -> kept={kept:>4} "
              f"shape_ok={ok} max|dK|={ek:.2e} max|dV|={ev:.2e}")
    assert worst < 1e-6, f"R-KV reference deviates from official: {worst}"
    print(f"R-KV reference == official (bitwise, worst {worst:.2e})")

    # tiled cal_similarity == untiled (needed for long-prompt RULER compaction)
    torch.manual_seed(5)
    key = torch.randn(1, 3, 5000, 128)
    u = _our.cal_similarity(key)
    t = _our.cal_similarity_tiled(key, tile=512)
    et = (u - t).abs().max().item()
    assert et < 1e-5, f"tiled cal_similarity != untiled: {et}"
    print(f"tiled==untiled cal_similarity (S=5000, tile=512): max|d|={et:.2e}")


if __name__ == "__main__":
    main()
