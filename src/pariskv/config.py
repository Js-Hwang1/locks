"""PariskvConfig -- single source of truth for the standalone ParisKV backend.

ParisKV (Polar ANN KV cache + 4-bit RaBitQ rerank). Faithful reimplementation of
the SELECTION in baselines/ParisKV/cache_hub/polar_cache.py (the analytic PolarANN
+ 6-tier collision + RaBitQ rerank) in pure torch, decoded through our vLLM sparse
token attention (src/sparse_kernels.qh_decode). Prefill stays dense; selection
runs only at decode. NO custom CUDA, NO fast-hadamard-transform, NO upstream engine.

The paper's main knob is final_topk. Our shared budget axis B maps to
  final_topk = max(1, B - sink_size - local_size)
so the ACHIEVED attended tokens/kv-head = sink + local + buffer + final_topk ~= B
(buffer = generated tokens since the last index update; logged per run). B <= ~256
hits the sink+local floor (off ParisKV's paper regime, which uses topk ~2048).

Env (from_env): KVCOMP_PARISKV_BUDGET (achieved-budget target; sets final_topk),
KVCOMP_PARISKV_TOPK (explicit final_topk override, wins over BUDGET),
KVCOMP_PARISKV_SINK (4), KVCOMP_PARISKV_LOCAL (64),
KVCOMP_PARISKV_UPDATE_INTERVAL (128), KVCOMP_PARISKV_FULL_ATTN (2000).
Config defaults match baselines/ParisKV/config/Llama-3.1-8B-Instruct.json.
"""
from __future__ import annotations

import dataclasses
import os
from typing import Optional


@dataclasses.dataclass(frozen=True)
class PariskvConfig:
    budget: int = 2048            # achieved-budget target on our shared axis
    final_topk: int = 0           # 0 => derive from budget; else explicit override
    sink_size: int = 4
    local_size: int = 64
    update_interval: int = 128     # dynamic_update_interval
    full_attn_threshold: int = 2000

    def __post_init__(self) -> None:
        if self.sink_size < 0 or self.local_size < 0:
            raise ValueError("sink_size / local_size must be >= 0")
        if self.update_interval < 1:
            raise ValueError("update_interval must be >= 1")
        if self.budget < 1 and self.final_topk < 1:
            raise ValueError("need budget >= 1 or final_topk >= 1")

    @property
    def topk(self) -> int:
        """Selected retrieval tokens per (layer, kv-head) per step."""
        if self.final_topk > 0:
            return self.final_topk
        return max(1, self.budget - self.sink_size - self.local_size)

    @classmethod
    def from_env(cls) -> "PariskvConfig":
        return cls(
            budget=int(os.environ.get("KVCOMP_PARISKV_BUDGET", "2048")),
            final_topk=int(os.environ.get("KVCOMP_PARISKV_TOPK", "0")),
            sink_size=int(os.environ.get("KVCOMP_PARISKV_SINK", "4")),
            local_size=int(os.environ.get("KVCOMP_PARISKV_LOCAL", "64")),
            update_interval=int(os.environ.get("KVCOMP_PARISKV_UPDATE_INTERVAL", "128")),
            full_attn_threshold=int(os.environ.get("KVCOMP_PARISKV_FULL_ATTN", "2000")),
        )


_ACTIVE: Optional[PariskvConfig] = None


def set_active(cfg: PariskvConfig) -> None:
    global _ACTIVE
    _ACTIVE = cfg


def get_active() -> Optional[PariskvConfig]:
    return _ACTIVE
