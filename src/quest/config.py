"""QuestConfig -- the single source of truth for the standalone Quest backend.

Quest (Tang et al. 2024, "Quest: Query-Aware Sparsity for Efficient Long-Context
LLM Inference", arXiv:2406.10774) is decode-time, query-aware page selection over
the FULL retained KV cache (nothing is evicted).  This config carries the four
Quest knobs plus the leading-dense-layer count, loaded once at plugin
registration from the env vars the benchmarker already sets.

Env vars (read ONLY by :meth:`QuestConfig.from_env`):
  KVCOMP_QUEST_BUDGET=256        token budget B (Quest's native knob); selects
                                 K = min(max(min_pages, min(seq_len,B)//page),
                                 n_pages) pages per (layer, QUERY head).
  KVCOMP_QUEST_BUDGET_PAGES=8    fixed K pages/query-head (overrides BUDGET;
                                 B = page * budget_pages).  Empty => unset.
  KVCOMP_QUEST_PAGE=16           page size P (Quest default; must equal the
                                 engine --block-size for the per-block envelope
                                 cache to be a 1:1 physical-block <-> page map).
  KVCOMP_QUEST_MIN_PAGES=3       Quest's hard top-K floor (quest_attention.py:56
                                 ``max(3, ...)``).
  KVCOMP_QUEST_DENSE_LAYERS=2    leading decoder layers that run DENSE
                                 (quest_attention.py:84 ``layer_id < 2``).
"""
from __future__ import annotations

import dataclasses
import os
from typing import Optional


@dataclasses.dataclass(frozen=True)
class QuestConfig:
    budget: int = 256
    budget_pages: Optional[int] = None
    page: int = 16
    min_pages: int = 3
    dense_layers: int = 2

    def __post_init__(self) -> None:
        if self.budget < 1:
            raise ValueError(f"budget must be >= 1, got {self.budget}")
        if self.budget_pages is not None and self.budget_pages < 1:
            raise ValueError(f"budget_pages must be >= 1, got {self.budget_pages}")
        if self.page < 1:
            raise ValueError(f"page must be >= 1, got {self.page}")
        if self.min_pages < 1:
            raise ValueError(f"min_pages must be >= 1, got {self.min_pages}")
        if self.dense_layers < 0:
            raise ValueError(f"dense_layers must be >= 0, got {self.dense_layers}")

    @classmethod
    def from_env(cls) -> "QuestConfig":
        bp = os.environ.get("KVCOMP_QUEST_BUDGET_PAGES", "")
        return cls(
            budget=int(os.environ.get("KVCOMP_QUEST_BUDGET", "256")),
            budget_pages=int(bp) if bp else None,
            page=int(os.environ.get("KVCOMP_QUEST_PAGE", "16")),
            min_pages=int(os.environ.get("KVCOMP_QUEST_MIN_PAGES", "3")),
            dense_layers=int(os.environ.get("KVCOMP_QUEST_DENSE_LAYERS", "2")),
        )


# --------------------------------------------------------------------------- #
# Active config: set ONCE by register(), read by the attention impl.  Kept here #
# (not in register.py) so attn.py can import it without a register<->attn cycle.#
# --------------------------------------------------------------------------- #
_ACTIVE: Optional[QuestConfig] = None


def set_active(cfg: QuestConfig) -> None:
    global _ACTIVE
    _ACTIVE = cfg


def get_active() -> Optional[QuestConfig]:
    return _ACTIVE
