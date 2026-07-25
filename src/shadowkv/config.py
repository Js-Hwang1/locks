"""ShadowkvConfig -- single source of truth for the standalone ShadowKV backend.

OFFICIAL KNOBS (baselines/ShadowKV @ e51904c, models/kv_cache.py:111-137 and the
eval command in test/eval_acc.py:19):
    rank        = 160     SVD rank of the PRE-RoPE key cache (per sequence)
    chunk_size  = 8       landmark/retrieval granularity C
    local_chunk = 4       always-exact trailing chunks
    outlier_chunk         ShadowKVCache (accuracy class, :136): hardcoded 48
                          ShadowKVCache_CPU (:398): (sparse_budget // 1024) * 24
                          The two AGREE at the paper default sparse_budget=2048
                          (2 * 24 = 48), so we take the budget-scaled form as the
                          general rule and it reproduces the accuracy class at the
                          paper's operating point.
    sparse_budget = 2048  RECONSTRUCTED tokens retrieved per (layer, kv-head)

BUDGET FAIRNESS (our shared axis B = TOTAL attended tokens per KV-head/step)
---------------------------------------------------------------------------
ShadowKV attends MORE than `sparse_budget`: its always-on local window and its
outlier chunks sit OUTSIDE the budget knob.  At the paper default the true
attended count is 2048 + 48*8 + 32 = 2464 tokens/KV-head, i.e. 20% above the
nominal 2048.  Reporting ShadowKV at "B=2048" using sparse_budget=2048 would
therefore give it a ~20% budget advantage over Quest/ChunkKV/ParisKV/LOCKS.

We follow the repo convention (src/pariskv/config.py, src/chunkkv): B is the
ACHIEVED attended tokens per KV-head.  `sparse_budget` is solved DOWN from B:

    largest sb, multiple of chunk_size, with
        prefill_local + outlier_chunk(sb)*chunk_size + sb  <=  B

so achieved <= B always, and the achieved count is logged per run
(decode.get_workload) on the shared axis.  Set KVCOMP_SHADOWKV_SPARSE_BUDGET to
pin `sparse_budget` directly (paper-faithful mode, achieved > B) for the
apples-to-ShadowKV's-own-paper anchor run.

Env (from_env): KVCOMP_SHADOWKV_BUDGET (shared axis B), and overrides
KVCOMP_SHADOWKV_{SPARSE_BUDGET,RANK,CHUNK,LOCAL_CHUNK,OUTLIER_CHUNK,HF_ID}.
"""
from __future__ import annotations

import dataclasses
import os
from typing import Optional


@dataclasses.dataclass(frozen=True)
class ShadowkvConfig:
    budget: int = 2048             # shared axis B = achieved attended tokens/KV-head
    sparse_budget: int = 0         # 0 => solve down from budget; else pin (paper mode)
    rank: int = 160                # official --rank
    chunk_size: int = 8            # official --chunk_size
    local_chunk: int = 4           # kv_cache.py:135
    # PAPER-FAITHFUL DEFAULT (paper 5.1: "the number of outliers to 48").
    # ShadowKV ships TWO cache classes: the ACCURACY class (kv_cache.py:136,
    # what eval_acc.py instantiates and every published accuracy number comes
    # from) HARDCODES 48; the EFFICIENT/throughput class (kv_cache.py:398)
    # scales it as (sparse_budget//1024)*24. Defaulting to the scaled form
    # gives ZERO outliers at B<=1024 -- which is the paper's own ablation
    # (7.8: RULER 74.05 with 0 outliers vs 86.88 with 48) published under the
    # ShadowKV name. Set 0 explicitly to opt back into the scaled form.
    outlier_chunk: int = 48        # accuracy class (kv_cache.py:136)
    hf_id: str = ""                # model dir/id, for the RoPE inv_freq (un-RoPE)

    def __post_init__(self) -> None:
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        if self.rank < 1:
            raise ValueError("rank must be >= 1")
        if self.budget < 1 and self.sparse_budget < 1:
            raise ValueError("need budget >= 1 or sparse_budget >= 1")

    # ---- official derived quantities -------------------------------------- #
    def n_outlier_chunks(self, sparse_budget: int) -> int:
        """kv_cache.py:398 -- int((sparse_budget // 1024) * 24)."""
        if self.outlier_chunk > 0:
            return self.outlier_chunk
        return int((sparse_budget // 1024) * 24)

    def prefill_local(self, seq_len: int) -> int:
        """kv_cache.py:237+243 -- chunks = L//C - local_chunk;
        prefill_local = L - chunks*C = local_chunk*C + (L mod C)."""
        chunks = seq_len // self.chunk_size - self.local_chunk
        return seq_len - max(0, chunks) * self.chunk_size

    def resolve_sparse_budget(self, seq_len: int) -> int:
        """Largest multiple of chunk_size whose TOTAL attended count fits B.

        total(sb) = prefill_local + n_outlier_chunks(sb)*C + sb  <=  B
        Returns 0 when even sb=chunk_size cannot fit (caller then runs dense)."""
        if self.sparse_budget > 0:                 # pinned (paper-faithful mode)
            return self.sparse_budget
        local = self.prefill_local(seq_len)
        c = self.chunk_size
        sb = ((self.budget - local) // c) * c
        while sb >= c:
            if local + self.n_outlier_chunks(sb) * c + sb <= self.budget:
                return sb
            sb -= c
        return 0

    @classmethod
    def from_env(cls) -> "ShadowkvConfig":
        return cls(
            budget=int(os.environ.get("KVCOMP_SHADOWKV_BUDGET", "2048")),
            sparse_budget=int(os.environ.get("KVCOMP_SHADOWKV_SPARSE_BUDGET", "0")),
            rank=int(os.environ.get("KVCOMP_SHADOWKV_RANK", "160")),
            chunk_size=int(os.environ.get("KVCOMP_SHADOWKV_CHUNK", "8")),
            local_chunk=int(os.environ.get("KVCOMP_SHADOWKV_LOCAL_CHUNK", "4")),
            # ACCURACY class default (kv_cache.py:136, paper 5.1 "48 outliers").
            # "0" would select the THROUGHPUT class rule (sparse_budget//1024)*24,
            # which yields ZERO outliers below sparse_budget 1024, i.e. the
            # paper's own Table 15 ablation (RULER 74.05 vs 86.88, below Quest).
            outlier_chunk=int(os.environ.get("KVCOMP_SHADOWKV_OUTLIER_CHUNK", "48")),
            hf_id=os.environ.get("KVCOMP_SHADOWKV_HF_ID", ""),
        )


_ACTIVE: Optional[ShadowkvConfig] = None


def set_active(cfg: ShadowkvConfig) -> None:
    global _ACTIVE
    _ACTIVE = cfg


def get_active() -> Optional[ShadowkvConfig]:
    return _ACTIVE
