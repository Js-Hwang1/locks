"""ChunkKVConfig -- single source of truth for the standalone ChunkKV backend.

ChunkKV (Liu et al., NeurIPS'25, arXiv:2502.00299): one-time prefill KV
compression at CHUNK granularity. SnapKV-style observation-window scores
(kvpress SnapKVPress: window 64, avg_pool kernel 5, GQA group-mean, window
positions padded to the global max so they are never pruned) are pooled to
contiguous chunks of length C (sum over KV heads -> mean over chunk tokens)
and the top-(budget//C) chunks are kept, SHARED across all KV heads of the
layer (kvpress ChunkKVPress.compress). Official kvpress registration:
ChunkKVPress(press=SnapKVPress(), chunk_length=20); the paper's own ablation
(Table 10) prefers chunk size 10 -- both reachable via KVCOMP_CHUNKKV_CHUNK.

Env (from_env): KVCOMP_CHUNKKV_BUDGET (tokens kept per KV head),
KVCOMP_CHUNKKV_CHUNK (default 20 = official registration),
KVCOMP_CHUNKKV_WINDOW (default 64 = kvpress SnapKVPress default),
KVCOMP_CHUNKKV_KERNEL (5), KVCOMP_CHUNKKV_DENSE_LAYERS (default none).
"""
from __future__ import annotations

import dataclasses
import os
from typing import Optional, Tuple


@dataclasses.dataclass(frozen=True)
class ChunkKVConfig:
    budget: int = 2048
    chunk_length: int = 20
    window_size: int = 64
    kernel_size: int = 5
    dense_layers: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.chunk_length <= 0:
            raise ValueError(f"chunk_length must be positive ({self.chunk_length})")
        if self.budget < self.chunk_length:
            raise ValueError(f"budget ({self.budget}) must be >= chunk_length "
                             f"({self.chunk_length})")

    @classmethod
    def from_env(cls) -> "ChunkKVConfig":
        dl = os.environ.get("KVCOMP_CHUNKKV_DENSE_LAYERS", "")
        dense = tuple(int(x) for x in dl.split(",") if x.strip() != "")
        return cls(
            budget=int(os.environ.get("KVCOMP_CHUNKKV_BUDGET", "2048")),
            chunk_length=int(os.environ.get("KVCOMP_CHUNKKV_CHUNK", "20")),
            window_size=int(os.environ.get("KVCOMP_CHUNKKV_WINDOW", "64")),
            kernel_size=int(os.environ.get("KVCOMP_CHUNKKV_KERNEL", "5")),
            dense_layers=dense,
        )


_ACTIVE: Optional[ChunkKVConfig] = None


def set_active(cfg: ChunkKVConfig) -> None:
    global _ACTIVE
    _ACTIVE = cfg


def get_active() -> Optional[ChunkKVConfig]:
    return _ACTIVE
