"""ChunkKVAttentionImpl -- FlashAttentionImpl + genuinely-sparse ChunkKV decode.

Prefill/mixed runs stock FA but seeds each sequence's observation window with
its trailing prompt queries; pure decode on a non-dense layer freezes the
ChunkKV-selected chunks at the first step and attends kept-chunks + generated.
Everything else inherits stock FA (same contract as src/snapkv).
"""
from __future__ import annotations

import re
from typing import Dict

import torch

from vllm.utils.torch_utils import is_quantized_kv_cache
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

from ..config import get_active
from ..decode import ChunkKVSeqState, chunkkv_seed_window, chunkkv_sparse_decode

_ANNOUNCED = False


def _layer_index(layer) -> int:
    name = getattr(layer, "layer_name", "") or ""
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else (1 << 30)


class ChunkKVAttentionImpl(FlashAttentionImpl):
    _state: Dict[int, ChunkKVSeqState] | None = None
    _layer_idx: int | None = None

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

        common_sparse = (
            output is not None
            and kv_cache.numel() != 0
            and self._layer_idx not in cfg.dense_layers
            and m.causal is True
            and self.attn_type == AttentionType.DECODER
            and self.sliding_window == (-1, -1)
            and self.alibi_slopes is None
            and self.sinks is None
            and getattr(self, "dcp_world_size", 1) <= 1
            and not getattr(m, "use_cascade", False)
            and not is_quantized_kv_cache(self.kv_cache_dtype))

        if m.max_query_len != 1:
            if common_sparse:
                if self._state is None:
                    self._state = {}
                chunkkv_seed_window(self._state, query, m, cfg)
            return super().forward(layer, query, key, value, kv_cache, m, output,
                                   output_scale=output_scale,
                                   output_block_scale=output_block_scale)

        if not common_sparse:
            return super().forward(layer, query, key, value, kv_cache, m, output,
                                   output_scale=output_scale,
                                   output_block_scale=output_block_scale)

        if self._state is None:
            self._state = {}
        out3 = (output if output.dim() == 3
                else output.view(output.shape[0], self.num_heads, -1))
        chunkkv_sparse_decode(self._state, query, kv_cache, m, out3, self.scale, cfg)

        global _ANNOUNCED
        if not _ANNOUNCED:
            _ANNOUNCED = True
            print(f"[chunkkv] sparse decode ACTIVE (budget={cfg.budget} "
                  f"chunk={cfg.chunk_length} window={cfg.window_size} "
                  f"kernel={cfg.kernel_size})", flush=True)
        return output
