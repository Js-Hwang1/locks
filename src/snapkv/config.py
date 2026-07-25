"""SnapKVConfig -- single source of truth for the standalone SnapKV backend.

SnapKV (Li et al. 2024, arXiv:2404.14469): one-time prefill KV compression. Uses
the last `window` prompt queries (observation window) to score prompt keys by the
attention they receive (summed over the window, pooled), keeps top-(budget-window)
+ the window = budget prompt tokens, PER QUERY HEAD (the official repeats KV to
q-heads before selecting). See baselines/SnapKV/snapkv/monkeypatch/snapkv_utils.py.

Env (from_env): KVCOMP_SNAPKV_BUDGET (max_capacity_prompt), KVCOMP_SNAPKV_WINDOW
(default 32), KVCOMP_SNAPKV_KERNEL (5), KVCOMP_SNAPKV_POOLING (avgpool),
KVCOMP_SNAPKV_DENSE_LAYERS (default none), KVCOMP_SNAPKV_TILE.
"""
from __future__ import annotations

import dataclasses
import os
from typing import Optional, Tuple


@dataclasses.dataclass(frozen=True)
class SnapKVConfig:
    budget: int = 2048
    window_size: int = 32
    kernel_size: int = 5
    pooling: str = "avgpool"
    dense_layers: Tuple[int, ...] = ()
    tile: int = 8192

    def __post_init__(self) -> None:
        if self.budget - self.window_size <= 0:
            raise ValueError(f"budget ({self.budget}) must exceed window_size "
                             f"({self.window_size})")
        if self.pooling not in ("avgpool", "maxpool"):
            raise ValueError(f"pooling {self.pooling} not supported")

    @classmethod
    def from_env(cls) -> "SnapKVConfig":
        dl = os.environ.get("KVCOMP_SNAPKV_DENSE_LAYERS", "")
        dense = tuple(int(x) for x in dl.split(",") if x.strip() != "")
        return cls(
            budget=int(os.environ.get("KVCOMP_SNAPKV_BUDGET", "2048")),
            window_size=int(os.environ.get("KVCOMP_SNAPKV_WINDOW", "32")),
            kernel_size=int(os.environ.get("KVCOMP_SNAPKV_KERNEL", "5")),
            pooling=os.environ.get("KVCOMP_SNAPKV_POOLING", "avgpool"),
            dense_layers=dense,
            tile=int(os.environ.get("KVCOMP_SNAPKV_TILE", "8192")),
        )


_ACTIVE: Optional[SnapKVConfig] = None


def set_active(cfg: SnapKVConfig) -> None:
    global _ACTIVE
    _ACTIVE = cfg


def get_active() -> Optional[SnapKVConfig]:
    return _ACTIVE
