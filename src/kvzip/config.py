"""KVzipConfig -- single source of truth for the standalone KVzip backend.

KVzip (Kim et al., NeurIPS'25 Oral, arXiv:2505.23416): QUERY-AGNOSTIC one-time KV
compression via CONTEXT RECONSTRUCTION. After prefilling the context, KVzip re-
feeds the context in chunks behind a "Repeat the previous context exactly" prompt
and scores each cached KV pair by the MAX cross-attention it receives during that
reconstruction (per (layer, KV-head, position), reduced over the GQA group and the
reconstruction query positions). The lowest-scoring pairs are evicted to reach the
target budget; the first n_sink positions are always kept. See
third_party/kvpress/kvpress/presses/kvzip_press.py (faithful reference we port).

Budget axis is APPLES-TO-APPLES with AMASS/SnapKV/Quest: a fixed per-(layer,
KV-head) TOKEN budget B (env KVCOMP_KVZIP_BUDGET); compression_ratio is derived
per sequence as 1 - B/L so exactly B tokens/unit survive, matching the shared
{64,128,256,512,1024,2048} grid. Reconstruction is inherently ~2-3x prefill.

Env (from_env): KVCOMP_KVZIP_BUDGET (tokens/unit B), KVCOMP_KVZIP_NSINK (4),
KVCOMP_KVZIP_CHUNK (2048 reconstruction chunk), KVCOMP_KVZIP_PLUS (0/1 the
||h||/||WoV|| normalization), KVCOMP_KVZIP_LAYERWISE (0/1 uniform per-layer cr),
KVCOMP_KVZIP_DENSE_LAYERS (never compress these), KVCOMP_KVZIP_DISABLE.
"""
from __future__ import annotations

import dataclasses
import os
from typing import Optional, Tuple


@dataclasses.dataclass(frozen=True)
class KVzipConfig:
    budget: int = 2048          # fixed tokens/unit B (matched to AMASS/SnapKV/Quest)
    n_sink: int = 4             # first n_sink positions always retained (score = 1.0)
    chunk_size: int = 2048      # context-reconstruction chunk length
    prev_postfix: int = 8       # tokens of the previous chunk cued into "starting with"
    kvzip_plus: bool = False    # ||h|| / ||WoV|| normalization (KVzip+)
    layerwise: bool = False     # uniform per-layer cr (else global top-k across layers)
    dense_layers: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.budget <= 0:
            raise ValueError(f"budget ({self.budget}) must be positive (tokens/unit)")
        if self.n_sink < 0:
            raise ValueError(f"n_sink ({self.n_sink}) must be >= 0")

    @classmethod
    def from_env(cls) -> "KVzipConfig":
        dl = os.environ.get("KVCOMP_KVZIP_DENSE_LAYERS", "")
        dense = tuple(int(x) for x in dl.split(",") if x.strip() != "")
        return cls(
            budget=int(os.environ.get("KVCOMP_KVZIP_BUDGET", "2048")),
            n_sink=int(os.environ.get("KVCOMP_KVZIP_NSINK", "4")),
            chunk_size=int(os.environ.get("KVCOMP_KVZIP_CHUNK", "2048")),
            prev_postfix=int(os.environ.get("KVCOMP_KVZIP_PREV_POSTFIX", "8")),
            kvzip_plus=os.environ.get("KVCOMP_KVZIP_PLUS", "0") == "1",
            layerwise=os.environ.get("KVCOMP_KVZIP_LAYERWISE", "0") == "1",
            dense_layers=dense,
        )


_ACTIVE: Optional[KVzipConfig] = None


def set_active(cfg: KVzipConfig) -> None:
    global _ACTIVE
    _ACTIVE = cfg


def get_active() -> Optional[KVzipConfig]:
    return _ACTIVE
