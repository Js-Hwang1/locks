"""RKVConfig -- single source of truth for the standalone R-KV backend.

R-KV (Cai et al. 2025, arXiv:2505.24133): redundancy-aware fixed-budget STREAMING
KV compression. Physical cache is clamped to ``budget + buffer``; when full it is
compacted back to ``budget`` (their vLLM fork's buffered cadence, VLLM_V1_R_KV_BUFFER
default 64). Selection = importance (pooled obs-window attention) minus a redundancy
penalty (key cosine). See ours_doc/RKV_SPEC.md.

Env vars (read ONLY by :meth:`RKVConfig.from_env`):
  KVCOMP_RKV_BUDGET=128        total kept KV per (kv-head) after compaction.
  KVCOMP_RKV_BUFFER=128        extra slots before a compaction fires. PUBLISHED
                               reasoning setting (README B_buffer=128, run_math.py);
                               64 was the throughput vLLM-fork default (NOT reported).
  KVCOMP_RKV_WINDOW=8          always-kept recent tokens / obs-window queries.
  KVCOMP_RKV_KERNEL=7          importance max_pool1d kernel (r1_kv default 7).
  KVCOMP_RKV_LAMBDA=0.1        mix: final = imp*lambda - redundancy*(1-lambda).
                               PUBLISHED reasoning value (HF run_math.py default 0.1,
                               README AIME cmd); 0.07 is the R1KV class default that
                               only the throughput vLLM fork inherits (NOT reported).
  KVCOMP_RKV_RETAIN_RATIO=0.2  cal_similarity retain_ratio (HF reasoning default 0.2;
                               no-op for retain_direction=last).
  KVCOMP_RKV_RETAIN_DIR=last   cal_similarity retain_direction.
  KVCOMP_RKV_DENSE_LAYERS=     comma list of fully-dense layers (default none).
  KVCOMP_RKV_TILE=2048         row-tile for cal_similarity so long-prompt (RULER)
                               O(S^2) redundancy stays memory-bounded.
"""
from __future__ import annotations

import dataclasses
import os
from typing import Optional, Tuple


@dataclasses.dataclass(frozen=True)
class RKVConfig:
    budget: int = 128
    buffer: int = 128          # PUBLISHED reasoning (README/run_math); 64 = fork default
    window_size: int = 8
    kernel_size: int = 7
    mix_lambda: float = 0.1    # PUBLISHED reasoning (HF default); 0.07 = R1KV class default
    retain_ratio: float = 0.2  # PUBLISHED reasoning (no-op for retain_direction=last)
    retain_direction: str = "last"
    dense_layers: Tuple[int, ...] = ()
    tile: int = 2048

    def __post_init__(self) -> None:
        if self.budget - self.window_size <= 0:
            raise ValueError(f"budget ({self.budget}) must exceed window_size "
                             f"({self.window_size})")
        if self.buffer < self.window_size:
            raise ValueError(f"buffer ({self.buffer}) must be >= window_size "
                             f"({self.window_size}) (compaction needs a full window)")

    @classmethod
    def from_env(cls) -> "RKVConfig":
        dl = os.environ.get("KVCOMP_RKV_DENSE_LAYERS", "")
        dense = tuple(int(x) for x in dl.split(",") if x.strip() != "")
        return cls(
            budget=int(os.environ.get("KVCOMP_RKV_BUDGET", "128")),
            buffer=int(os.environ.get("KVCOMP_RKV_BUFFER", "128")),
            window_size=int(os.environ.get("KVCOMP_RKV_WINDOW", "8")),
            kernel_size=int(os.environ.get("KVCOMP_RKV_KERNEL", "7")),
            mix_lambda=float(os.environ.get("KVCOMP_RKV_LAMBDA", "0.1")),
            retain_ratio=float(os.environ.get("KVCOMP_RKV_RETAIN_RATIO", "0.2")),
            retain_direction=os.environ.get("KVCOMP_RKV_RETAIN_DIR", "last"),
            dense_layers=dense,
            tile=int(os.environ.get("KVCOMP_RKV_TILE", "2048")),
        )


_ACTIVE: Optional[RKVConfig] = None


def set_active(cfg: RKVConfig) -> None:
    global _ACTIVE
    _ACTIVE = cfg


def get_active() -> Optional[RKVConfig]:
    return _ACTIVE
