"""TriattnConfig -- single source of truth for the standalone TriAttention backend.

TriAttention (Mao et al., "TriAttention: Efficient Long Reasoning with
Trigonometric KV Compression", arXiv 2604.04921; code
github.com/WeianMao/triattention @81552bb, Apache-2.0). Faithful reimplementation
of the SELECTION SCORING in baselines/TriAttention: the trigonometric-series key
score computed from precomputed per-(layer, KV-head) pre-RoPE query "centers"
(q_mean_complex, q_abs_mean) against the post-RoPE cache keys (K_rot), decoded
through our vLLM sparse token attention (src/sparse_kernels.qh_decode). Prefill
stays dense; selection runs at decode. NO custom CUDA (the repo ships none for the
accuracy path), NO reliance on its bespoke vLLM runtime plugin -- only its
deterministic trigonometric scorer, parity-gated bitwise against the shipped repo
references triattention.vllm.core.scoring.compute_scores_pytorch AND
triattention.methods.pruning_utils.score_keys_for_round (see test_parity.py).
Mirrors src/pariskv / src/quest / src/shadowkv backend contract.

GRANULARITY: PER-TOKEN (the native code selects individual token positions via
torch.topk over seq_len, compressor.py:_select_topk / methods/triattention.py:
compute_keep_indices -- NOT block/page structured; ~16x the DOF of our page-16
baselines). CALIBRATION: one-time PER MODEL, input-independent (scripts/calibrate.py
runs a single forward pass on plain text, captures per-head pre-RoPE query means;
docs/calibration.md: domain-agnostic). QUERY-AWARE: uses the CALIBRATED mean query
center, not the live decode query (query-distribution-aware, query-agnostic at
runtime). NATIVE MODE: periodic per-(layer, KV-head) EVICTION every divide_length
steps once cache >= budget; we retain the full cache and re-apply the trig score
every update_interval steps (retention >= eviction in fidelity to the score).

The native knob is kv_budget (TOTAL retained = protected recent window + freely
selected). Our shared budget axis B maps to
  final_topk = max(1, B - sink - local)
so ACHIEVED attended tokens/KV-head = sink + local + buffer + final_topk ~= B
(buffer = tokens generated since the last re-selection; logged per run). Native
window_size=128 (recent-protect) is exposed as `local`; we default it to 64 (as
src/pariskv) so the small-B cells {64,128} are reachable, and log achieved reads.

Env (from_env): KVCOMP_TRIATT_BUDGET (achieved-budget target; sets final_topk),
KVCOMP_TRIATT_TOPK (explicit final_topk override, wins over BUDGET),
KVCOMP_TRIATT_SINK (0), KVCOMP_TRIATT_LOCAL (64), KVCOMP_TRIATT_UPDATE_INTERVAL
(128 = native divide_length), KVCOMP_TRIATT_FULL_ATTN (0 => dense while S<=budget),
KVCOMP_TRIATT_STATS (path to the calibrated per-model stats .pt; REQUIRED),
KVCOMP_TRIATT_HF_ID (model dir/id, for the RoPE inv_freq basis),
KVCOMP_TRIATT_OFFSET_MAX (65536), KVCOMP_TRIATT_AGG (mean), KVCOMP_TRIATT_NORM (1),
KVCOMP_TRIATT_DISABLE_MLR (0), KVCOMP_TRIATT_DISABLE_TRIG (0).
"""
from __future__ import annotations

import dataclasses
import os
from typing import Optional


@dataclasses.dataclass(frozen=True)
class TriattnConfig:
    budget: int = 2048             # achieved-budget target on our shared axis
    final_topk: int = 0            # 0 => derive from budget; else explicit override
    sink_size: int = 0             # TriAttention has no attention-sink pin (native)
    local_size: int = 64           # recent-protect window (native window_size=128)
    update_interval: int = 128     # native divide_length (re-selection cadence)
    full_attn_threshold: int = 0   # extra floor; dense while S <= budget always
    stats_path: str = ""           # calibrated per-model stats .pt (REQUIRED)
    hf_id: str = ""                # model dir/id for the RoPE inv_freq basis
    offset_max_length: int = 65536
    aggregation: str = "mean"      # over the geometric offset grid (native default)
    normalize: bool = True         # z-score per head (native sparse_normalize_scores)
    disable_mlr: bool = False      # drop the (q_abs_mean - |q_mean|) magnitude term
    disable_trig: bool = False     # drop the position-dependent trig term

    def __post_init__(self) -> None:
        if self.sink_size < 0 or self.local_size < 0:
            raise ValueError("sink_size / local_size must be >= 0")
        if self.update_interval < 1:
            raise ValueError("update_interval must be >= 1")
        if self.budget < 1 and self.final_topk < 1:
            raise ValueError("need budget >= 1 or final_topk >= 1")
        if self.aggregation not in ("mean", "max"):
            raise ValueError("aggregation must be 'mean' or 'max'")

    @property
    def topk(self) -> int:
        """Freely-selected retrieval tokens per (layer, KV-head) per re-selection."""
        if self.final_topk > 0:
            return self.final_topk
        return max(1, self.budget - self.sink_size - self.local_size)

    @classmethod
    def from_env(cls) -> "TriattnConfig":
        return cls(
            budget=int(os.environ.get("KVCOMP_TRIATT_BUDGET", "2048")),
            final_topk=int(os.environ.get("KVCOMP_TRIATT_TOPK", "0")),
            sink_size=int(os.environ.get("KVCOMP_TRIATT_SINK", "0")),
            local_size=int(os.environ.get("KVCOMP_TRIATT_LOCAL", "64")),
            update_interval=int(os.environ.get("KVCOMP_TRIATT_UPDATE_INTERVAL", "128")),
            full_attn_threshold=int(os.environ.get("KVCOMP_TRIATT_FULL_ATTN", "0")),
            stats_path=os.environ.get("KVCOMP_TRIATT_STATS", ""),
            hf_id=os.environ.get("KVCOMP_TRIATT_HF_ID", ""),
            offset_max_length=int(os.environ.get("KVCOMP_TRIATT_OFFSET_MAX", "65536")),
            aggregation=os.environ.get("KVCOMP_TRIATT_AGG", "mean"),
            normalize=os.environ.get("KVCOMP_TRIATT_NORM", "1") != "0",
            disable_mlr=os.environ.get("KVCOMP_TRIATT_DISABLE_MLR", "0") == "1",
            disable_trig=os.environ.get("KVCOMP_TRIATT_DISABLE_TRIG", "0") == "1",
        )


_ACTIVE: Optional[TriattnConfig] = None


def set_active(cfg: TriattnConfig) -> None:
    global _ACTIVE
    _ACTIVE = cfg


def get_active() -> Optional[TriattnConfig]:
    return _ACTIVE
