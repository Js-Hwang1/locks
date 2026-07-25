"""LSEConfig -- single source of truth for the exact-LSE page-selection backend.

Exact per-page log-sum-exp selection over exact q.k logits (no summary). page=16
for apples-to-apples with Quest; the SINK page and RECENT page are always kept and
COUNTED in the budget (budget 64 tokens = 4 pages = sink + recent + 2 LSE-selected).
See ours_doc/LSE_SPEC.md.

Env (from_env): KVCOMP_LSE_BUDGET (token budget B), KVCOMP_LSE_PAGE=16,
KVCOMP_LSE_SINK_PAGES=1, KVCOMP_LSE_RECENT_PAGES=1, KVCOMP_LSE_DENSE_LAYERS=2.
"""
from __future__ import annotations

import dataclasses
import os
from typing import Optional


@dataclasses.dataclass(frozen=True)
class LSEConfig:
    budget: int = 256
    page: int = 16
    sink_pages: int = 1
    recent_pages: int = 1
    dense_layers: int = 0
    # GQA middle-page selection granularity:
    #   qhead — each query head picks its OWN top-b middle pages (per-query-head,
    #           the exact-LSE ceiling; default).
    #   nrm   — the G query heads of a KV group are combined into ONE per-(kv-head,
    #           page) score  C[p] = sum_g exp(S[g,p] - max_p S[g,p])  and share the
    #           SAME top-b middle pages (matches LOCKS's nrm kv-shared GQA, so
    #           lse+nrm vs locks isolates the score approximation).
    combine: str = "nrm"

    def __post_init__(self) -> None:
        if self.budget < self.page:
            raise ValueError(f"budget ({self.budget}) must be >= page ({self.page})")
        if self.page < 1 or self.sink_pages < 0 or self.recent_pages < 0:
            raise ValueError("bad page/sink/recent config")
        if self.combine not in ("qhead", "nrm"):
            raise ValueError(f"combine must be 'qhead' or 'nrm', got {self.combine!r}")

    def n_pages_total(self) -> int:
        return max(1, self.budget // self.page)

    def n_select(self, avail_middle: int) -> int:
        """How many MIDDLE pages to pick by LSE (budget minus sink+recent), clamped
        to what is available."""
        n = self.n_pages_total() - self.sink_pages - self.recent_pages
        return max(0, min(n, avail_middle))

    # dense_layers and combine are NOT configurable. They are the definition of
    # the oracle, not knobs on it:
    #   dense_layers=0 -- every layer is selected on. The old env default of 2
    #     ran layers 0-1 as FullKV, inflating the arm toward the dense line and
    #     producing cells at frac 0.9375 where samsum/trec/triviaqa read EXACTLY
    #     FullKV. LOCKS selects on every layer, so the oracle must too or the
    #     comparison is not matched.
    #   combine=nrm    -- the kv-shared GQA combine LOCKS rides, so lse-vs-locks
    #     isolates the SCORE. qhead would silently change what is being compared.
    # An override would only ever re-introduce those bugs, so setting the env
    # var is a hard error rather than a silently ignored no-op: a stale script
    # that still exports it must fail loudly, not appear to take effect.
    _FROZEN = {"KVCOMP_LSE_DENSE_LAYERS": "dense_layers",
               "KVCOMP_LSE_COMBINE": "combine"}

    @classmethod
    def from_env(cls) -> "LSEConfig":
        for var, field in cls._FROZEN.items():
            if var in os.environ:
                raise RuntimeError(
                    f"{var} is set, but '{field}' is FROZEN: it is part of the "
                    f"definition of the exact-LSE oracle, not a tunable. "
                    f"dense_layers=0 and combine=nrm are the sole definition "
                    f"(src/lse/config.py). Unset {var} and re-run.")
        return cls(
            budget=int(os.environ.get("KVCOMP_LSE_BUDGET", "256")),
            page=int(os.environ.get("KVCOMP_LSE_PAGE", "16")),
            sink_pages=int(os.environ.get("KVCOMP_LSE_SINK_PAGES", "1")),
            recent_pages=int(os.environ.get("KVCOMP_LSE_RECENT_PAGES", "1")),
        )


_ACTIVE: Optional[LSEConfig] = None


def set_active(cfg: LSEConfig) -> None:
    global _ACTIVE
    _ACTIVE = cfg


def get_active() -> Optional[LSEConfig]:
    return _ACTIVE
