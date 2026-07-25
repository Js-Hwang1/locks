"""LazyEvictConfig -- single source of truth for the standalone LazyEviction backend.

LazyEviction (Zhang et al., "LazyEviction: Lagged KV Eviction with Attention
Pattern Observation for Efficient Long Reasoning", arXiv:2506.15969; official code
github.com/Halo-949/LazyEviction @051d663). Decode-time eviction: track a per-
(query-head, token) recurrence statistic (Maximum Recurrence Interval, MRI); every
``window`` decode steps -- once the resident cache exceeds ``budget`` -- keep the
``budget`` tokens with the highest MRI-centric importance, always retaining the
``window`` most recent. Prefill is untouched (dense). See ours_doc/
LAZYEVICTION_VALIDITY_2026-07-23.md.

PUBLISHED REASONING CONFIG (the exact source of the paper's numbers), from
eval_qwen.sh + evaluation.py of the official repo. There is ONE decode code path
(``Window_LAZY``); the reported numbers come from it. The three knobs are:
  * budget      = max_kv_capacity  (total kept tokens per query-head after eviction)
  * window (W)  = obs_size = decoding_recent_size  -- BOTH the eviction cadence AND
                  the always-kept recent window. NOTE: evaluation.py:99-100 OVERRIDES
                  config.obs_size = decoding_recent_size, so the class default
                  obs_size=3 (kv_utils.py:31,109) is NEVER used in the eval path.
                  Published Qwen values: gsm8k 101, math 175, AIME 363.
  * alpha       = softmax-attention importance threshold. Published Qwen: 1e-4
                  (Llama: 5e-4).
Published Qwen budget: max_kv_capacity=1492 (eval_qwen.sh) with attn=sdpa.

Env vars (read ONLY by :meth:`LazyEvictConfig.from_env`):
  KVCOMP_LAZYEVICT_BUDGET=2048   max_kv_capacity: total kept tokens per query-head.
  KVCOMP_LAZYEVICT_WINDOW=0      obs_size/W (absolute). 0 => derive from
                                 WINDOW_RATIO*budget. Published Qwen-AIME W=363.
  KVCOMP_LAZYEVICT_WINDOW_RATIO=0.243297   W = max(1, round(ratio*budget)) when
                                 WINDOW is unset. Default = 363/1492 (the PUBLISHED
                                 Qwen-AIME W/capacity ratio) so the aggressive shared
                                 grid 64..2048 stays feasible (W < budget). This
                                 ratio mapping is a HARNESS convenience, NOT an
                                 official knob: to reproduce a published cell set
                                 KVCOMP_LAZYEVICT_WINDOW to the paper's absolute W.
  KVCOMP_LAZYEVICT_ALPHA=1e-4    importance threshold (TempCache.alpha). Published
                                 Qwen value; Llama used 5e-4.
"""
from __future__ import annotations

import dataclasses
import os
from typing import Optional

# Published Qwen-AIME (eval_qwen.sh comments): decoding_recent_size=363 with
# max_kv_capacity=1492 -> W/capacity = 0.243297. Used ONLY to derive an absolute
# window on the shared grid when KVCOMP_LAZYEVICT_WINDOW is left unset.
_PUB_AIME_WINDOW_RATIO = 363.0 / 1492.0


@dataclasses.dataclass(frozen=True)
class LazyEvictConfig:
    budget: int = 2048             # max_kv_capacity: kept tokens per query-head
    window: int = 0                # obs_size = W (absolute); 0 => derive from ratio
    window_ratio: float = _PUB_AIME_WINDOW_RATIO
    alpha: float = 1e-4            # TempCache.alpha (softmax-attn importance thresh)

    def __post_init__(self) -> None:
        if self.budget < 2:
            raise ValueError(f"budget ({self.budget}) must be >= 2")
        w = self.resolved_window
        if not (1 <= w < self.budget):
            raise ValueError(
                f"window/obs_size ({w}) must satisfy 1 <= W < budget ({self.budget}); "
                f"LazyEviction keeps (budget - W) freely-selected + W recent tokens, "
                f"so W must be strictly less than budget. For budgets <= the published "
                f"absolute W (363 for Qwen-AIME) the published W does not fit -- this "
                f"is an OUT-OF-REGIME operating point (set WINDOW_RATIO or a smaller "
                f"absolute WINDOW).")

    @property
    def resolved_window(self) -> int:
        """The absolute obs_size/W actually used (explicit override, else ratio)."""
        if self.window > 0:
            return self.window
        return max(1, round(self.window_ratio * self.budget))

    @classmethod
    def from_env(cls) -> "LazyEvictConfig":
        return cls(
            budget=int(os.environ.get("KVCOMP_LAZYEVICT_BUDGET", "2048")),
            window=int(os.environ.get("KVCOMP_LAZYEVICT_WINDOW", "0")),
            window_ratio=float(os.environ.get("KVCOMP_LAZYEVICT_WINDOW_RATIO",
                                              str(_PUB_AIME_WINDOW_RATIO))),
            alpha=float(os.environ.get("KVCOMP_LAZYEVICT_ALPHA", "1e-4")),
        )


_ACTIVE: Optional[LazyEvictConfig] = None


def set_active(cfg: LazyEvictConfig) -> None:
    global _ACTIVE
    _ACTIVE = cfg


def get_active() -> Optional[LazyEvictConfig]:
    return _ACTIVE
