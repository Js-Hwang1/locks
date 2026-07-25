"""PariskvAttentionImpl -- FlashAttentionImpl + genuinely-sparse ParisKV decode.

Prefill / mixed / cascade / non-decoder paths inherit stock FlashAttention (this
is a FlashAttentionImpl subclass, same contract as src/snapkv, src/kvzip). Pure
single-token decode on EVERY decoder layer (ParisKV keeps no layers dense) runs
the faithful ParisKV selection over a per-(layer, sequence) retrieval index built
lazily from the paged cache at the first decode step. There is NO redundant dense
pass on a sparse step: we read the paged KV directly and attend only the selected
tokens via the per-q-head sparse token kernel.
"""
from __future__ import annotations

import re
from typing import Dict

import torch

from vllm.utils.torch_utils import is_quantized_kv_cache
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

from ..config import get_active
from ..encode import Encoder
from ..decode import SeqIndex, pariskv_sparse_decode

_ANNOUNCED = False


def _layer_index(layer) -> int:
    name = getattr(layer, "layer_name", "") or ""
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else (1 << 30)


class PariskvAttentionImpl(FlashAttentionImpl):
    _state: Dict[int, SeqIndex] | None = None
    _enc: Encoder | None = None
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
            and m.causal is True
            and self.attn_type == AttentionType.DECODER
            and self.sliding_window == (-1, -1)
            and self.alibi_slopes is None
            and self.sinks is None
            and getattr(self, "dcp_world_size", 1) <= 1
            and not getattr(m, "use_cascade", False)
            and not is_quantized_kv_cache(self.kv_cache_dtype))

        # prefill / mixed / non-sparse -> stock dense FlashAttention (TTFT parity).
        if m.max_query_len != 1 or not common_sparse:
            return super().forward(layer, query, key, value, kv_cache, m, output,
                                   output_scale=output_scale,
                                   output_block_scale=output_block_scale)

        if self._state is None:
            self._state = {}
        if self._enc is None:
            self._enc = Encoder(query.device)
        out3 = (output if output.dim() == 3
                else output.view(output.shape[0], self.num_heads, -1))
        pariskv_sparse_decode(self._state, self._enc, query, kv_cache, m, out3,
                              self.scale, cfg, self._layer_idx)

        global _ANNOUNCED
        if not _ANNOUNCED:
            _ANNOUNCED = True
            print(f"[pariskv] sparse decode ACTIVE (budget={cfg.budget} "
                  f"final_topk={cfg.topk} sink={cfg.sink_size} local={cfg.local_size} "
                  f"update_interval={cfg.update_interval})", flush=True)
        return output
