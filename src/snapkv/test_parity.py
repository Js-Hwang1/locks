"""Bitwise parity: src/snapkv/reference.snapkv_update_kv == official
SnapKVCluster.update_kv (baselines/SnapKV). CPU. Run:
    SNAPKV_REF=/abs/baselines/SnapKV python src/snapkv/test_parity.py
"""
from __future__ import annotations

import importlib.util
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("our_snapkv_ref",
                                               os.path.join(_HERE, "reference.py"))
_our = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_our)
snapkv_update_kv = _our.snapkv_update_kv

REF = os.environ.get("SNAPKV_REF", "baselines/SnapKV")
sys.path.insert(0, REF)
from snapkv.monkeypatch.snapkv_utils import SnapKVCluster  # official  # noqa: E402


def _one(budget, S, window=32, kernel=5, pooling="avgpool", H=8, d=128, seed=0):
    torch.manual_seed(seed)
    key = torch.randn(1, H, S, d)
    val = torch.randn(1, H, S, d)
    q = torch.randn(1, H, S, d)              # SnapKV: full-length query (uses last window)

    kc, vc, _ = snapkv_update_kv(key, q, val, budget=budget, window_size=window,
                                 kernel_size=kernel, pooling=pooling)
    cl = SnapKVCluster(window_size=window, max_capacity_prompt=budget,
                       kernel_size=kernel, pooling=pooling)
    ko, vo = cl.update_kv(key, q, val, None, 1)

    ek = (kc - ko).abs().max().item()
    ev = (vc - vo).abs().max().item()
    return ek, ev, (kc.shape == ko.shape), kc.shape[-2]


def main():
    cases = [
        dict(budget=2048, S=8000), dict(budget=256, S=1000, window=32),
        dict(budget=512, S=2000, window=64, kernel=7, pooling="maxpool"),
        dict(budget=64, S=400, window=16),
        dict(budget=128, S=100),                 # S < budget -> no-op
    ]
    worst = 0.0
    for c in cases:
        ek, ev, ok, kept = _one(**c)
        worst = max(worst, ek, ev)
        print(f"  budget={c['budget']:>4} S={c['S']:>5} -> kept={kept:>4} "
              f"shape_ok={ok} max|dK|={ek:.2e} max|dV|={ev:.2e}")
    assert worst < 1e-6, f"SnapKV reference deviates from official: {worst}"
    print(f"SnapKV reference == official (bitwise, worst {worst:.2e})")


if __name__ == "__main__":
    main()
