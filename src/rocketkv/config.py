"""RocketKVConfig -- single source of truth for the standalone RocketKV backend.

RocketKV (Behnam et al., ICML 2025, arXiv:2502.14051; code github.com/NVlabs/
RocketKV @ 63637c8). TWO-STAGE, training-free, decode-time:

  Stage 1 "SnapKV++"  : coarse-grain PERMANENT eviction of the input prompt.
      Official: baselines/RocketKV/pipeline/inf_stream_llm/inf_llm/attention/
      rocket.py:161-191. Differs from stock SnapKV in exactly two ways --
      (a) scores are SUMMED OVER THE GQA GROUP (rocket.py:182) so the kept set
          is PER KV HEAD, not per query head (paper 3.3, "we follow the Ada-KV
          work to perform token selection on a per-group basis");
      (b) MAX-pooling with a much larger kernel (63, rocket.py:183 + paper 3.3
          "we empirically set the kernel size to 63"), vs SnapKV's avgpool/5.
      Keeps `prompt_budget` prompt tokens per KV head (window_size=32 of them
      are the trailing observation window).

  Stage 2 "HSA"       : fine-grain DYNAMIC top-k over the stage-1 survivors,
      every decode step, with TWO dimensionality reductions (rocket.py:198-273,
      paper 3.4 + Algorithm 1):
      (seq)  keys are grouped into contiguous `chunk_size`-token chunks; a
             per-chunk elementwise max/min envelope is the auxiliary storage;
      (head) only the k1 head dimensions with the largest |q| (summed over the
             GQA group) are read (SparQ-style).
      The approximate score is CONSTANT within a chunk, so the top-k2 token set
      is exactly the top ceil(k2/chunk_size) CHUNKS (see reference.py).

Budget knob (paper 3.6 "Adaptive Compression Decomposition", transcribed in
reference.rocket_params from infllm_utils.py:137-156): ONE token budget t is
split across the two stages by an adaptive exponent r = min(0.2+0.06*log2(c),
0.8) where c = max_seq_len/t. Stage 1 keeps c^r fewer tokens; stage 2 selects
k2 = t//2. Per paper 3.6 the token budget counts DECODE TRAFFIC (both the
top-k-estimation reads of step 2 and the attention reads of step 3), NOT
residency -- which is why we map our shared per-(layer,kv-head) READS axis B
directly onto t and log the achieved reads separately (see decode.get_workload).

Env (from_env): KVCOMP_ROCKETKV_BUDGET (= the paper's token_budget t),
KVCOMP_ROCKETKV_MAXNEW (per-record generation allowance; the runner stamps it
from the benchmark records -- it enters prompt_budget), KVCOMP_ROCKETKV_WINDOW
(32; SCBench uses 128), KVCOMP_ROCKETKV_KERNEL (63), KVCOMP_ROCKETKV_R
(override for the adaptive split r; the official rocket_r0.3/0.5/0.7 variants),
KVCOMP_ROCKETKV_DENSE_LAYERS.
"""
from __future__ import annotations

import dataclasses
import os
from typing import Optional, Tuple


@dataclasses.dataclass(frozen=True)
class RocketKVConfig:
    budget: int = 2048            # the paper's token_budget t (our shared B)
    max_new_tokens: int = 0       # per-record generation allowance (runner-stamped)
    window_size: int = 32         # rocket observation window (infllm_utils.py:142)
    kernel_size: int = 63         # stage-1 maxpool kernel (infllm_utils.py:141)
    r_override: Optional[float] = None   # rocket_r0.3/0.5/0.7 variants
    dense_layers: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        # infllm_utils.py:137
        if self.budget < 16:
            raise ValueError(f"RocketKV token_budget ({self.budget}) must be >= 16")
        if self.budget <= self.window_size:
            raise ValueError(f"budget ({self.budget}) must exceed window_size "
                             f"({self.window_size})")

    @classmethod
    def from_env(cls) -> "RocketKVConfig":
        dl = os.environ.get("KVCOMP_ROCKETKV_DENSE_LAYERS", "")
        dense = tuple(int(x) for x in dl.split(",") if x.strip() != "")
        r = os.environ.get("KVCOMP_ROCKETKV_R", "")
        return cls(
            budget=int(os.environ.get("KVCOMP_ROCKETKV_BUDGET", "2048")),
            max_new_tokens=int(os.environ.get("KVCOMP_ROCKETKV_MAXNEW", "0")),
            window_size=int(os.environ.get("KVCOMP_ROCKETKV_WINDOW", "32")),
            kernel_size=int(os.environ.get("KVCOMP_ROCKETKV_KERNEL", "63")),
            r_override=float(r) if r.strip() else None,
            dense_layers=dense,
        )


_ACTIVE: Optional[RocketKVConfig] = None


def set_active(cfg: RocketKVConfig) -> None:
    global _ACTIVE
    _ACTIVE = cfg


def get_active() -> Optional[RocketKVConfig]:
    return _ACTIVE
