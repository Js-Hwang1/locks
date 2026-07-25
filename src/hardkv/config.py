"""HardkvConfig -- single source of truth for the standalone HARD-KV backend.

HARD-KV (Yang et al., "HARD-KV: Head-Adaptive Regularization for Decoding-time
KV Compression", arXiv:2606.28831, ICML 2026 poster). Faithful pure-torch
reimplementation of the head-adaptive Top-p SELECTION in
baselines/HARDInfer/src/artifacts/nanovllm_HARD/cache_mngr/{vanilla_topp,
snapKV_topp,RKV_topp}.py, decoded through our vLLM sparse token attention
(src/sparse_kernels.qh_decode). Prefill stays dense (TTFT parity); selection is
recomputed only at decode-time refresh steps. NO custom CUDA, NO nano-vLLM
engine, NO flashinfer top_p (we reimplement its nucleus semantics in torch and
parity-gate it -- see src/hardkv/test_parity.py).

METHOD (per (layer, kv-head), per-TOKEN; commit a52026a):
  score s[t] = mean_w softmax_t( max_g (q_{w,g}.k_t)/sqrt(d) )   over the last
              `obs_window` decode queries w and the GQA group g (compute_
              attention_scores pooling="max", utils.py:456-489; softmax.mean(-2)
              vanilla_topp.py:77-85). snapkv metric adds a max_pool1d(kernel)
              over t + a per-kv-head temperature (Logits Calibration,
              search.py:gradient_descent_T) fit so top-p keeps ~anchor_p mass.
  keep = UNION( top-p(s, p_attn),            # adaptive per-head nucleus
                top-k(s, layer_budget),      # fixed budget FLOOR
                sink[:sink_size],            # attention sink
                window[-window_size:] )      # local window
         truncated to the top `upper_budget` by s if it overshoots the cap
         (num_blocks_head = min(., upper_budget), *_rewrite.py:164-166).
  vanilla_topp.py:104-113 is the union; layer_budget is a FLOOR (top-p can keep
  MORE), upper_budget the CAP. Granularity is per-TOKEN (config kvcache_block_
  size=1; segment_packbits mask is one bit / token / kv-head).

BUDGET AXIS (our shared fixed-B grid):
  --budget B => layer_budget = max(1, B - sink - window)  (floor top-k),
                upper_budget = B                          (hard cap; achieved<=B)
  so achieved reads/kv-head <= B, comparable to Quest/SnapKV/ParisKV. The NATIVE
  paper mode (floor 1024, cap 2048, adaptive-above-floor) is reached by setting
  KVCOMP_HARDKV_LAYER_BUDGET + KVCOMP_HARDKV_UPPER_BUDGET explicitly; achieved is
  logged either way (decode.get_workload).

Env (from_env):
  KVCOMP_HARDKV_BUDGET (B; sets layer_budget floor + upper cap on the shared axis)
  KVCOMP_HARDKV_LAYER_BUDGET / _UPPER_BUDGET (explicit floor/cap; win over BUDGET)
  KVCOMP_HARDKV_P (top-p anchor, default 0.90)
  KVCOMP_HARDKV_METRIC ({vanilla,snapkv}; default vanilla)
  KVCOMP_HARDKV_OBS_WINDOW (scoring observation-window queries, default 32)
  KVCOMP_HARDKV_WINDOW (local force-keep tokens, default 32)
  KVCOMP_HARDKV_SINK (attention-sink tokens, default 1)
  KVCOMP_HARDKV_KERNEL (snapkv max-pool kernel, default 7)
  KVCOMP_HARDKV_STEPS (refresh period = steps_between_cache_compressions, 128)
  KVCOMP_HARDKV_FULL_ATTN (dense-fallback threshold; short seqs stay dense)
"""
from __future__ import annotations

import dataclasses
import os
from typing import Optional


@dataclasses.dataclass(frozen=True)
class HardkvConfig:
    budget: int = 2048             # shared-axis B; sets floor + cap unless overridden
    layer_budget: int = 0          # explicit top-k FLOOR (0 => derive from budget)
    upper_budget: int = 0          # explicit CAP (0 => derive from budget)
    p_attn: float = 0.90
    metric: str = "vanilla"        # {vanilla, snapkv}
    obs_window: int = 32           # observation-window queries used for scoring
    window_size: int = 32          # local force-keep tokens (recent window)
    sink_size: int = 1
    kernel_size: int = 7           # snapkv max-pool kernel
    steps: int = 128               # refresh period (steps_between_cache_compressions)
    full_attn_threshold: int = 0   # seqs below floor stay dense (0 => auto = cap+64)

    def __post_init__(self) -> None:
        if self.metric not in ("vanilla", "snapkv"):
            raise ValueError(f"metric must be vanilla|snapkv, got {self.metric!r}")
        for name in ("sink_size", "window_size", "obs_window"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.steps < 1:
            raise ValueError("steps must be >= 1")
        if self.budget < 1 and self.layer_budget < 1:
            raise ValueError("need budget >= 1 or layer_budget >= 1")

    @property
    def floor(self) -> int:
        """top-k FLOOR count (selected tokens forced in beyond sink+window)."""
        if self.layer_budget > 0:
            return self.layer_budget
        return max(1, self.budget - self.sink_size - self.window_size)

    @property
    def cap(self) -> int:
        """upper_budget CAP on total kept tokens per (layer, kv-head)."""
        if self.upper_budget > 0:
            return self.upper_budget
        return max(self.floor + self.sink_size + self.window_size, self.budget)

    @property
    def dense_floor(self) -> int:
        """Sequences shorter than this attend dense (their compressor no-op:
        vanilla_topp.py:55 `if kv_cache_len < self.budget: return uncompressed`)."""
        if self.full_attn_threshold > 0:
            return self.full_attn_threshold
        return self.cap + 64

    @classmethod
    def from_env(cls) -> "HardkvConfig":
        return cls(
            budget=int(os.environ.get("KVCOMP_HARDKV_BUDGET", "2048")),
            layer_budget=int(os.environ.get("KVCOMP_HARDKV_LAYER_BUDGET", "0")),
            upper_budget=int(os.environ.get("KVCOMP_HARDKV_UPPER_BUDGET", "0")),
            p_attn=float(os.environ.get("KVCOMP_HARDKV_P", "0.90")),
            metric=os.environ.get("KVCOMP_HARDKV_METRIC", "vanilla"),
            obs_window=int(os.environ.get("KVCOMP_HARDKV_OBS_WINDOW", "32")),
            window_size=int(os.environ.get("KVCOMP_HARDKV_WINDOW", "32")),
            sink_size=int(os.environ.get("KVCOMP_HARDKV_SINK", "1")),
            kernel_size=int(os.environ.get("KVCOMP_HARDKV_KERNEL", "7")),
            steps=int(os.environ.get("KVCOMP_HARDKV_STEPS", "128")),
            full_attn_threshold=int(os.environ.get("KVCOMP_HARDKV_FULL_ATTN", "0")),
        )


_ACTIVE: Optional[HardkvConfig] = None


def set_active(cfg: HardkvConfig) -> None:
    global _ACTIVE
    _ACTIVE = cfg


def get_active() -> Optional[HardkvConfig]:
    return _ACTIVE
