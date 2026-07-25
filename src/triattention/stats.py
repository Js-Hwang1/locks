"""Calibrated-statistics holder for the TriAttention scorer (data-independent).

Loads the per-model calibration .pt produced by the OFFICIAL
baselines/TriAttention/scripts/calibrate.py (its "R-KV" on-disk format: a flat
`stats["layerLL_headHH"] = {q_mean_real, q_mean_imag, q_abs_mean}` dict of
per-(layer, attention-head) pre-RoPE query frequency means, plus metadata with
head_dim / rope_style / sampled_heads) and prepares the per-(layer, KV-head)
tensors the scorer needs.

GQA mapping is byte-faithful to the official loader
triattention/vllm/core/utils.py::_convert_rkv_stats (lines 383-416): the
gqa_ratio attention heads that share a KV head are AVERAGED
(reshape[num_kv, gqa, fc].mean(1)) for q_mean_real, q_mean_imag and q_abs_mean.

The RoPE basis (omega = inv_freq, and the constant freq_scale_sq =
attention_scaling**2) is derived from the model's HF config exactly as the
official compressor does (compressor.py::_init_rope via common/rope_utils.build_rotary
-> transformers ROPE_INIT_FUNCTIONS), so Llama-3.1's llama3 inv_freq scaling is
applied. For both target models attention_scaling == 1.0 => freq_scale_sq == 1.0,
matching compute_frequency_scaling at position 0.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch


@dataclass
class LayerStats:
    q_mean_real: torch.Tensor   # [n_kv, freq_count]  (GQA-averaged; scorer/parity path)
    q_mean_imag: torch.Tensor   # [n_kv, freq_count]
    q_mean_abs: torch.Tensor    # [n_kv, freq_count] = |q_mean_complex|
    q_abs_mean: torch.Tensor    # [n_kv, freq_count] = mean|q_complex|
    # FIX-6: per-attention-head centers [n_kv, gqa, freq_count] for the official
    # per_head_pruning GQA aggregation (score each group head, max-over-group).
    q_mean_real_ph: Optional[torch.Tensor] = None
    q_mean_imag_ph: Optional[torch.Tensor] = None
    q_mean_abs_ph: Optional[torch.Tensor] = None
    q_abs_mean_ph: Optional[torch.Tensor] = None


class TriattnStats:
    """Per-model calibrated stats + RoPE basis, loaded once, shared across
    sequences/layers (all state is data-independent)."""

    def __init__(self, stats_path: str, hf_id: str, num_kv_heads: int,
                 offset_max_length: int, device: torch.device,
                 dtype: torch.dtype = torch.float32):
        if not stats_path or not os.path.exists(stats_path):
            raise FileNotFoundError(
                f"TriAttention stats file not found: {stats_path!r}. "
                f"Run baselines/TriAttention/scripts/calibrate.py once per model "
                f"and point KVCOMP_TRIATT_STATS at the .pt.")
        self.device = device
        self.dtype = dtype
        payload = torch.load(stats_path, map_location="cpu")
        meta = payload["metadata"]
        raw = payload["stats"]

        # infer geometry from the flat layerLL_headHH keys
        layers, heads = set(), set()
        for k in raw:
            if k.startswith("layer") and "_head" in k:
                l, h = k.split("_")
                layers.add(int(l[5:]))
                heads.add(int(h[4:]))
        self.num_layers = len(layers)
        self.num_attention_heads = len(heads)
        self.num_kv_heads = int(num_kv_heads)
        if self.num_attention_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_attention_heads={self.num_attention_heads} not divisible by "
                f"num_kv_heads={self.num_kv_heads}")
        self.gqa_ratio = self.num_attention_heads // self.num_kv_heads
        self.head_dim = int(meta.get("head_dim", 128))
        self.rope_style = str(meta.get("rope_style", "half"))
        self.freq_count = self.head_dim // 2

        # ---- per-(layer, kv-head) stats: AVERAGE the gqa_ratio attention heads ----
        self.layer_stats: Dict[int, LayerStats] = {}
        head_order = sorted(heads)
        for layer in sorted(layers):
            qmr, qmi, qam = [], [], []
            for head in head_order:              # attention-head order 0..H-1
                e = raw.get(f"layer{layer:02d}_head{head:02d}")
                if e is None:
                    raise ValueError(f"missing calibration entry layer{layer:02d}_head{head:02d}")
                qmr.append(e["q_mean_real"].to(torch.float32).flatten())
                qmi.append(e["q_mean_imag"].to(torch.float32).flatten())
                qam.append(e["q_abs_mean"].to(torch.float32).flatten())
            qmr = torch.stack(qmr, 0)            # [H, fc]
            qmi = torch.stack(qmi, 0)
            qam = torch.stack(qam, 0)
            fc = qmr.shape[-1]
            g = self.gqa_ratio
            # per-attention-head [n_kv, gqa, fc] (FIX-6: official per_head_pruning
            # scores each group head and takes MAX over the group; triattention.py:415).
            qmr_ph = qmr.reshape(self.num_kv_heads, g, fc)
            qmi_ph = qmi.reshape(self.num_kv_heads, g, fc)
            qam_ph = qam.reshape(self.num_kv_heads, g, fc)
            qmabs_ph = torch.sqrt(qmr_ph * qmr_ph + qmi_ph * qmi_ph + 1e-8)
            # GQA-averaged [n_kv, fc] (kept for the scorer parity test + non-GQA path).
            qmr_a = qmr_ph.mean(1); qmi_a = qmi_ph.mean(1); qam_a = qam_ph.mean(1)
            qmabs_a = torch.sqrt(qmr_a * qmr_a + qmi_a * qmi_a + 1e-8)   # scoring.py:264
            self.layer_stats[layer] = LayerStats(
                q_mean_real=qmr_a.to(device, dtype).contiguous(),
                q_mean_imag=qmi_a.to(device, dtype).contiguous(),
                q_mean_abs=qmabs_a.to(device, dtype).contiguous(),
                q_abs_mean=qam_a.to(device, dtype).contiguous(),
                q_mean_real_ph=qmr_ph.to(device, dtype).contiguous(),
                q_mean_imag_ph=qmi_ph.to(device, dtype).contiguous(),
                q_mean_abs_ph=qmabs_ph.to(device, dtype).contiguous(),
                q_abs_mean_ph=qam_ph.to(device, dtype).contiguous(),
            )

        # ---- RoPE basis (omega, freq_scale_sq) from the model config ----
        omega, attn_scaling = _rope_inv_freq(hf_id, self.head_dim, device)
        self.omega = omega[: self.freq_count].to(device, dtype).contiguous()   # [fc]
        self.attention_scaling = float(attn_scaling)
        # constant per-freq scaling == attention_scaling**2 (compute_frequency_scaling
        # at position 0); [fc] so the scorer folds it per frequency like the official.
        self.freq_scale_sq = torch.full((self.freq_count,), float(attn_scaling) ** 2,
                                        device=device, dtype=dtype)             # [fc]

        # ---- geometric offset grid [1, 2, 4, ..., <= offset_max_length] ----
        offs, v = [], 1
        while v <= max(1, int(offset_max_length)):
            offs.append(float(v)); v *= 2
        self.offsets = torch.tensor(offs, device=device, dtype=torch.float32)  # [n_off]

    def stats_for_layer(self, layer_idx: int) -> LayerStats:
        li = int(layer_idx)
        if li in self.layer_stats:
            return self.layer_stats[li]
        keys = sorted(self.layer_stats)                      # tolerate index drift
        return self.layer_stats[keys[li % len(keys)]]


def _rope_inv_freq(hf_id: str, head_dim: int,
                   device: torch.device) -> Tuple[torch.Tensor, float]:
    """Model inv_freq + attention_scaling, replicating transformers' RoPE init
    exactly (default base for Qwen3; llama3 piecewise-frequency scaling for
    Llama-3.1). Version-robust: computed directly from the config's rope_theta /
    rope_scaling rather than via ROPE_INIT_FUNCTIONS (which moved across
    transformers releases). Matches the official compressor's build_rotary basis."""
    import math
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(hf_id, trust_remote_code=True)
    rs = getattr(cfg, "rope_scaling", None) or {}
    # transformers 5.x nests rope_theta INSIDE rope_scaling (top-level attr is gone);
    # older configs keep it top-level. Read both, in that order.
    theta = rs.get("rope_theta")
    if theta is None:
        theta = getattr(cfg, "rope_theta", None)
    theta = float(theta if theta is not None else 10000.0)
    dim = int(getattr(cfg, "head_dim", head_dim) or head_dim)
    idx = torch.arange(0, dim, 2, dtype=torch.float32, device=device)
    inv_freq = 1.0 / (theta ** (idx / dim))                      # default RoPE base
    attn_scaling = 1.0

    rtype = rs.get("rope_type") or rs.get("type")
    if rtype == "llama3":                                        # Llama-3.1 (_compute_llama3_parameters)
        factor = float(rs["factor"])
        low_freq_factor = float(rs["low_freq_factor"])
        high_freq_factor = float(rs["high_freq_factor"])
        old_ctx = float(rs["original_max_position_embeddings"])
        low_wl = old_ctx / low_freq_factor
        high_wl = old_ctx / high_freq_factor
        wavelen = 2 * math.pi / inv_freq
        inv_llama = torch.where(wavelen > low_wl, inv_freq / factor, inv_freq)
        smooth = (old_ctx / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
        smoothed = (1 - smooth) * inv_llama / factor + smooth * inv_llama
        is_medium = (~(wavelen < high_wl)) & (~(wavelen > low_wl))
        inv_freq = torch.where(is_medium, smoothed, inv_llama)
    return inv_freq, attn_scaling
