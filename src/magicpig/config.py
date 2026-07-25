"""MagicPIGConfig -- single source of truth for the standalone MagicPIG backend.

MagicPIG (Chen et al. 2024, arXiv:2410.16179): decode-time attention that keeps
SINK+LOCAL tokens dense and SAMPLES the middle ("offload") tokens with SimHash
LSH (a token is used iff it collides with the query in >=2 of L tables), with an
importance-sampling correction on each sampled logit. See ours_doc/
MAGICPIG_SPEC.md for the line-by-line provenance from baselines/MagicPIG.

Env vars (read ONLY by :meth:`MagicPIGConfig.from_env`):
  KVCOMP_MAGICPIG_K=10           SimHash bits per table (README headline K10L150).
  KVCOMP_MAGICPIG_L=150          number of SimHash tables.
  KVCOMP_MAGICPIG_SINK=4         always-dense leading tokens (attnserver.py:num_sink).
  KVCOMP_MAGICPIG_LOCAL=64       always-dense trailing tokens (attnserver.py:num_local).
  KVCOMP_MAGICPIG_DENSE_LAYERS=  comma list of FULLY-dense layer indices
                                 (default "0,16,32,48,64", models/attnserver.py).
  KVCOMP_MAGICPIG_SEED=0         SimHash projection seed (repro only; any random
                                 Gaussian projection is an equally-faithful SimHash).
"""
from __future__ import annotations

import dataclasses
import os
from typing import Optional, Tuple


@dataclasses.dataclass(frozen=True)
class MagicPIGConfig:
    K: int = 10
    L: int = 150
    num_sink: int = 4
    num_local: int = 64
    dense_layers: Tuple[int, ...] = (0, 16, 32, 48, 64)
    seed: int = 0

    def __post_init__(self) -> None:
        if self.K < 1:
            raise ValueError(f"K must be >= 1 (K=0 is FullKV; use fullkv), got {self.K}")
        if self.L < 2:
            raise ValueError(f"L must be >= 2 (the >=2-collision rule), got {self.L}")
        if self.num_sink < 0 or self.num_local < 1:
            raise ValueError(f"bad sink/local {self.num_sink}/{self.num_local}")

    @classmethod
    def from_env(cls) -> "MagicPIGConfig":
        dl = os.environ.get("KVCOMP_MAGICPIG_DENSE_LAYERS", "0,16,32,48,64")
        dense = tuple(int(x) for x in dl.split(",") if x.strip() != "")
        return cls(
            K=int(os.environ.get("KVCOMP_MAGICPIG_K", "10")),
            L=int(os.environ.get("KVCOMP_MAGICPIG_L", "150")),
            num_sink=int(os.environ.get("KVCOMP_MAGICPIG_SINK", "4")),
            num_local=int(os.environ.get("KVCOMP_MAGICPIG_LOCAL", "64")),
            dense_layers=dense,
            seed=int(os.environ.get("KVCOMP_MAGICPIG_SEED", "0")),
        )


_ACTIVE: Optional[MagicPIGConfig] = None


def set_active(cfg: MagicPIGConfig) -> None:
    global _ACTIVE
    _ACTIVE = cfg


def get_active() -> Optional[MagicPIGConfig]:
    return _ACTIVE
