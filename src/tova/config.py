"""TOVAConfig -- single source of truth for the standalone TOVA backend.

TOVA (Oren et al., "Transformers are Multi-State RNNs", EMNLP 2024,
arXiv:2401.06104; official code github.com/schwartz-lab-NLP/TOVA, Apache-2.0).
Decode-time attention-based KV EVICTION to a fixed multi-state size C.

The ONLY native knob is the multi-state / cache size (README example:
``multi_state_size = 512``; ``TOVACache(multi_state_size)``,
baselines/TOVA/README.md:29-31 -> tova_cache.py:9). It is the TOTAL number of
resident tokens per layer, and -- critically -- the SAME kept-index set is used
for every KV head (tova_cache.py:47 expands one ranking over ``num_kv_heads``).
TOVA has NO attention-sink pin and NO recent-window pin; retention is purely the
top-C attention rule. So our shared budget axis B maps 1:1:

    cache_size = C = B   (KVCOMP_TOVA_BUDGET)

and the achieved attended tokens PER KV HEAD == C (the shared set), with a +1
transient each step (the newest token joins the resident set before the eviction
that follows the attention, tova_cache.py:41 fires at num_keys == C+1). B on the
64..2048 grid.

Env (read ONLY by :meth:`TOVAConfig.from_env`):
  KVCOMP_TOVA_BUDGET=2048      multi-state size C (total resident tokens/layer,
                              shared across KV heads).
  KVCOMP_TOVA_DENSE_LAYERS=    comma list of fully-dense (never-evicted) layers
                              (default none: the official patches EVERY attention
                              layer, tova_cache reduces on every layer_idx). Kept
                              only for an ablation; leave empty for faithful TOVA.
"""
from __future__ import annotations

import dataclasses
import os
from typing import Optional, Tuple


@dataclasses.dataclass(frozen=True)
class TOVAConfig:
    budget: int = 2048                 # multi-state size C (== native cache_size)
    dense_layers: Tuple[int, ...] = ()  # ablation only; empty == faithful TOVA

    def __post_init__(self) -> None:
        if self.budget < 1:
            raise ValueError(f"budget (cache_size) must be >= 1, got {self.budget}")

    @property
    def cache_size(self) -> int:
        """Native TOVACache.cache_size alias (total resident tokens per layer)."""
        return self.budget

    @classmethod
    def from_env(cls) -> "TOVAConfig":
        dl = os.environ.get("KVCOMP_TOVA_DENSE_LAYERS", "")
        dense = tuple(int(x) for x in dl.split(",") if x.strip() != "")
        return cls(
            budget=int(os.environ.get("KVCOMP_TOVA_BUDGET", "2048")),
            dense_layers=dense,
        )


_ACTIVE: Optional[TOVAConfig] = None


def set_active(cfg: TOVAConfig) -> None:
    global _ACTIVE
    _ACTIVE = cfg


def get_active() -> Optional[TOVAConfig]:
    return _ACTIVE
