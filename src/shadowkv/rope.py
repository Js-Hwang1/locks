"""RoPE inversion for the ShadowKV backend.

WHY THIS EXISTS.  ShadowKV's central empirical claim (paper Sec. 3.1, "Pre-RoPE
Key Cache is Low-Rank") is that the PRE-RoPE key cache is low-rank while the
post-RoPE one is not, and its SVD is taken on the pre-RoPE keys
(models/base.py:131 `get_svd(key_states)` runs BEFORE :132 apply_rotary_pos_emb;
the official comment reads "svd unrope key and save").

Our vLLM paged KV cache stores POST-RoPE keys, and the attention backend never
sees the pre-RoPE tensor.  RoPE is an orthogonal, position-indexed rotation, so
we recover the pre-RoPE keys exactly by rotating by the negative angle.  Taking
the SVD on post-RoPE keys instead would badly DEFLATE ShadowKV (that is precisely
the configuration its paper reports as high-rank), so this inversion is required
for faithfulness, not an optimization.

MODEL-NATIVE ROPE (2026-07-22).  Earlier this file hardcoded Llama/Neox RoPE:
full-head_dim rotation, half-split (Neox) pairing, and `rope_theta` with llama3
scaling.  That is CORRECT for Llama-3.1 and WRONG for GLM-4, which vLLM runs with
partial rotary (`partial_rotary_factor=0.5`, only head_dim/2 dims rotate), the
INTERLEAVED (GPT-J) pairing (`is_neox_style = not original_rope = False`), and
`rope_theta = 10000 * rope_ratio` (chatglm.py:100-114 in the vLLM stack).  Running
the Llama inverse on GLM would un-RoPE with the wrong angle, extent and pairing,
silently corrupting the SVD and thus the selection, WITHOUT crashing or tripping
the activation gate.  This module now builds a RopeSpec that reproduces exactly
what vLLM's `get_rope` constructs for the model being served, so the inverse
matches the rotation that actually produced the paged post-RoPE keys.  The tie to
the engine is asserted by ``src/shadowkv/test_rope_native.py`` (un-RoPE inverts
vLLM's own rotary forward) and the low-rank gate on real keys.

Rotary block (the first ``rotary_dim`` channels; the rest pass through unchanged):
  Neox (is_neox_style=True), half h = rotary_dim//2, angle a = pos * inv_freq:
      y[:h] = x[:h]*cos - x[h:]*sin ;  y[h:] = x[h:]*cos + x[:h]*sin
  Interleaved (is_neox_style=False), pairs (x[2i], x[2i+1]):
      y[2i]   = x[2i]*cos - x[2i+1]*sin ;  y[2i+1] = x[2i+1]*cos + x[2i]*sin
  Inverse in both is the same expression with sin -> -sin.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Optional

import torch


def _base_inv_freq(rotary_dim: int, theta: float, device, dtype=torch.float64):
    """Plain RoPE frequencies over the ROTARY dims (matches vLLM's
    RotaryEmbedding: 1/theta**(arange(0,rotary_dim,2)/rotary_dim))."""
    i = torch.arange(0, rotary_dim, 2, device=device, dtype=dtype)
    return 1.0 / (theta ** (i / rotary_dim))


def llama3_inv_freq(rotary_dim: int, theta: float, scaling: Optional[dict],
                    device, dtype=torch.float64) -> torch.Tensor:
    """inv_freq (rotary_dim//2,), reproducing HF's llama3 rope-scaling branch."""
    inv = _base_inv_freq(rotary_dim, theta, device, dtype)
    if not scaling:
        return inv
    rtype = str(scaling.get("rope_type") or scaling.get("type") or "default")
    if rtype != "llama3":
        # default / linear / dynamic: only "default" is exercised by our models;
        # anything else must be added deliberately rather than silently mishandled.
        if rtype == "default":
            return inv
        raise NotImplementedError(f"rope_type {rtype!r} not supported by shadowkv.rope")
    factor = float(scaling["factor"])
    low_f = float(scaling["low_freq_factor"])
    high_f = float(scaling["high_freq_factor"])
    old_ctx = float(scaling["original_max_position_embeddings"])

    low_wavelen = old_ctx / low_f
    high_wavelen = old_ctx / high_f
    wavelen = 2.0 * math.pi / inv

    inv_llama = torch.where(wavelen > low_wavelen, inv / factor, inv)
    smooth = (old_ctx / wavelen - low_f) / (high_f - low_f)
    smoothed = (1.0 - smooth) * inv_llama / factor + smooth * inv_llama
    is_medium = (wavelen >= high_wavelen) & (wavelen <= low_wavelen)
    return torch.where(is_medium, smoothed, inv_llama)


@dataclass
class RopeSpec:
    """Everything the (un)rotation needs, resolved from the model config to match
    vLLM's ``get_rope``.  ``inv_freq`` has ``rotary_dim//2`` entries; only the
    first ``rotary_dim`` channels of a key are rotated, the rest pass through."""
    inv_freq: torch.Tensor
    rotary_dim: int
    is_neox_style: bool
    family: str = ""            # "llama" | "glm" (provenance, for the manifest)


def _load_cfg(hf_id: str) -> dict:
    p = os.path.join(hf_id, "config.json")
    if os.path.isfile(p):
        return json.load(open(p, encoding="utf-8"))
    from transformers import AutoConfig
    return AutoConfig.from_pretrained(hf_id, trust_remote_code=True).to_dict()


def _is_glm(cfg: dict) -> bool:
    mt = str(cfg.get("model_type", "")).lower()
    # ChatGLM4 carries model_type "chatglm"; "original_rope"/"rope_ratio" are the
    # GLM-family rotary knobs and appear on no Llama/Qwen config.
    return ("chatglm" in mt or "glm" in mt
            or "rope_ratio" in cfg or "original_rope" in cfg)


def rope_spec_for_model(hf_id: str, device) -> RopeSpec:
    """Build the RopeSpec that reproduces vLLM's rotary for this model.

    GLM branch mirrors the vLLM stack's chatglm.py:100-114 EXACTLY:
      rope_theta = 10000 * rope_ratio ; partial_rotary_factor = 0.5 ;
      is_neox_style = not original_rope.
    Everything else is the generic Neox path (Llama-3.1: full rotary, llama3
    scaling), which is bit-identical to the pre-2026-07-22 behaviour.
    """
    cfg = _load_cfg(hf_id)
    head_dim = int(cfg.get("head_dim")
                   or cfg.get("kv_channels")
                   or cfg["hidden_size"] // cfg["num_attention_heads"])
    if _is_glm(cfg):
        rope_ratio = float(cfg.get("rope_ratio", 1.0))
        base = 10000.0 * rope_ratio
        rotary_dim = int(head_dim * 0.5)                     # partial_rotary_factor
        is_neox = not bool(cfg.get("original_rope", True))   # GLM-4-9B: True -> interleaved
        inv = _base_inv_freq(rotary_dim, base, device)
        return RopeSpec(inv, rotary_dim, is_neox, "glm")
    # generic Neox (Llama / Qwen): full rotary at rope_theta, optional llama3 scale
    theta = float(cfg.get("rope_theta", 10000.0))
    inv = llama3_inv_freq(head_dim, theta, cfg.get("rope_scaling"), device)
    return RopeSpec(inv, head_dim, True, "llama")


def cos_sin(inv_freq: torch.Tensor, positions: torch.Tensor):
    """(cos, sin) of shape (len(positions), rotary_dim//2), float32."""
    ang = positions.to(inv_freq.dtype).unsqueeze(-1) * inv_freq.unsqueeze(0)
    return ang.cos().float(), ang.sin().float()


def _rot_neox(rot: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
              sign: float) -> torch.Tensor:
    """Neox half-split rotation of the rotary block (..., L, rotary_dim)."""
    h = rot.shape[-1] // 2
    x1, x2 = rot[..., :h].float(), rot[..., h:].float()
    s = sign * sin
    return torch.cat([x1 * cos - x2 * s, x2 * cos + x1 * s], dim=-1)


def _rot_interleaved(rot: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                     sign: float) -> torch.Tensor:
    """GPT-J interleaved rotation of the rotary block: pairs (x[2i], x[2i+1]).
    Matches vLLM's is_neox_style=False and GLM's modeling_chatglm reshape(...,2)."""
    x1, x2 = rot[..., 0::2].float(), rot[..., 1::2].float()
    s = sign * sin
    o1 = x1 * cos - x2 * s
    o2 = x2 * cos + x1 * s
    out = torch.empty_like(rot, dtype=o1.dtype)
    out[..., 0::2] = o1
    out[..., 1::2] = o2
    return out


def _rope(x: torch.Tensor, spec: RopeSpec, positions: torch.Tensor,
          sign: float) -> torch.Tensor:
    rd = spec.rotary_dim
    rot, passthrough = x[..., :rd], x[..., rd:]
    c, s = cos_sin(spec.inv_freq, positions)
    rot2 = (_rot_neox(rot, c, s, sign) if spec.is_neox_style
            else _rot_interleaved(rot, c, s, sign))
    return torch.cat([rot2, passthrough.float()], dim=-1).to(x.dtype)


def apply_rope(x: torch.Tensor, spec: RopeSpec,
               positions: torch.Tensor) -> torch.Tensor:
    """Post-RoPE keys from pre-RoPE keys. x (..., L, head_dim); positions (L,)."""
    return _rope(x, spec, positions, +1.0)


def unapply_rope(y: torch.Tensor, spec: RopeSpec,
                 positions: torch.Tensor) -> torch.Tensor:
    """Pre-RoPE keys from post-RoPE keys (exact inverse of apply_rope)."""
    return _rope(y, spec, positions, -1.0)
