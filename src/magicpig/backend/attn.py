"""MagicPIGAttentionImpl -- FlashAttentionImpl + genuinely-sparse MagicPIG decode.

Only a plain pure single-token decode step (max_query_len == 1) on a standard
causal decoder layer NOT in ``cfg.dense_layers`` runs the MagicPIG sampled path;
every other path (prefill, mixed/chunked batch, the fully-dense layers, cascade,
encoder, sliding window, quantized cache, ...) inherits stock FlashAttention
unchanged (this is a FlashAttentionImpl subclass, matching the src/quest and
src/locks fairness contract -- both use stock FA for everything but sparse decode).

There is NO redundant dense pass: for a sparse decode step we read the
(already-written) paged KV cache, build/reuse the frozen offload state, and attend
sink+local densely + the LSH-sampled offload middle.  Mirrors src/quest/backend/
attn.py; see ours_doc/MAGICPIG_SPEC.md for method provenance.
"""
from __future__ import annotations

import re
from typing import Dict

import torch

from vllm.utils.torch_utils import is_quantized_kv_cache
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

from ..config import get_active
from ..decode import _SeqState, get_hash_func, magicpig_sparse_decode

_ANNOUNCED = False


def _layer_index(layer) -> int:
    name = getattr(layer, "layer_name", "") or ""
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else (1 << 30)


class MagicPIGAttentionImpl(FlashAttentionImpl):
    """FlashAttentionImpl + MagicPIG LSH-sampled pure-decode attention.

    One impl instance per attention layer, so the per-sequence frozen-offload
    state (``self._state``) and SimHash projection (``self._hf``) are per-layer."""

    _state: Dict[int, _SeqState] | None = None
    _layer_idx: int | None = None
    _hf: torch.Tensor | None = None

    def forward(self, layer, query, key, value, kv_cache, attn_metadata,
                output=None, output_scale=None, output_block_scale=None):
        m = attn_metadata
        cfg = get_active()

        if cfg is None or m is None:
            return super().forward(layer, query, key, value, kv_cache, m, output,
                                   output_scale=output_scale,
                                   output_block_scale=output_block_scale)

        if self._layer_idx is None:
            self._layer_idx = _layer_index(layer)

        if (output is None
                or m.max_query_len != 1
                or kv_cache.numel() == 0
                or self._layer_idx in cfg.dense_layers
                or getattr(m, "use_cascade", False)
                or m.causal is not True
                or self.attn_type != AttentionType.DECODER
                or self.sliding_window != (-1, -1)
                or self.alibi_slopes is not None
                or self.sinks is not None
                or getattr(self, "dcp_world_size", 1) > 1
                or is_quantized_kv_cache(self.kv_cache_dtype)):
            return super().forward(layer, query, key, value, kv_cache, m, output,
                                   output_scale=output_scale,
                                   output_block_scale=output_block_scale)

        # --- pure single-token decode on a sparse layer: NO dense pass. -------
        if self._state is None:
            self._state = {}
        if self._hf is None:
            self._hf = get_hash_func(query.shape[-1], cfg, query.device)
        out3 = (output if output.dim() == 3
                else output.view(output.shape[0], self.num_heads, -1))
        magicpig_sparse_decode(self._state, query, kv_cache, m.block_table,
                               m.seq_lens, out3, self.scale, cfg, self._hf)

        global _ANNOUNCED
        if not _ANNOUNCED:
            _ANNOUNCED = True
            print(f"[magicpig] sparse decode ACTIVE (K={cfg.K} L={cfg.L} "
                  f"sink={cfg.num_sink} local={cfg.num_local} "
                  f"dense_layers={list(cfg.dense_layers)})", flush=True)
        return output
