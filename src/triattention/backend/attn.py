"""TriattnAttentionImpl -- FlashAttentionImpl + genuinely-sparse TriAttention decode.

Prefill / mixed / cascade / non-decoder paths inherit stock FlashAttention (this is
a FlashAttentionImpl subclass, same contract as src/pariskv / src/snapkv). Pure
single-token decode on every decoder layer runs the faithful TriAttention
trigonometric selection over the paged K_rot cache, reading only the selected tokens
via the per-q-head sparse token kernel. The calibrated per-model stats are loaded
once (lazily) from KVCOMP_TRIATT_STATS and shared across layers/sequences.
"""
from __future__ import annotations

import atexit
import re
import types
from typing import Dict

import torch

from vllm.utils.torch_utils import is_quantized_kv_cache
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

from ..config import get_active
from ..stats import TriattnStats
from ..decode import SeqSel, triattn_sparse_decode

_ANNOUNCED = False
_STATS: TriattnStats | None = None

# SPARSE-ACTIVATION ACCOUNTING (mirror src/quest, src/rkv). A TriAttention cell is
# only a TriAttention result if EVERY eligible decode step took the sparse path.
# At the reasoning runner's max_num_seqs>1, a decode row co-scheduled with a prefill
# chunk makes max_query_len!=1 and the naive gate serves the WHOLE step dense
# (FullKV) under a triattention tag. We count decode steps served sparse vs dense
# and BATCH-SPLIT such mixed steps. eligible = decode-containing steps on a live
# cache; sparse = those served sparse (pure decode, or a batch-split's decode rows).
_ACT = {"eligible": 0, "sparse": 0, "dense_reasons": {}}


def get_activation():
    """{sparse, dense, frac, dense_reasons} over eligible decode steps.
    frac < 1.0 INVALIDATES the cell; None if no eligible decode step ran."""
    e = _ACT["eligible"]
    if e == 0:
        return None
    return {"sparse": _ACT["sparse"], "dense": e - _ACT["sparse"],
            "frac": _ACT["sparse"] / e,
            "dense_reasons": dict(_ACT["dense_reasons"])}


@atexit.register
def _activation_report():
    a = get_activation()
    if a is None:
        return
    verdict = "OK" if a["frac"] >= 1.0 else "INVALID -- NOT A TRIATTENTION RESULT"
    print(f"[triattention] SPARSE ACTIVATION {a['sparse']}/{_ACT['eligible']} "
          f"eligible decode steps = {100 * a['frac']:.2f}%  [{verdict}]", flush=True)
    if a["dense_reasons"]:
        print(f"[triattention]   decode rows served DENSE by gate: {a['dense_reasons']}",
              flush=True)


def _layer_index(layer) -> int:
    name = getattr(layer, "layer_name", "") or ""
    mm = re.search(r"layers\.(\d+)\.", name)
    return int(mm.group(1)) if mm else (1 << 30)


class TriattnAttentionImpl(FlashAttentionImpl):
    _state: Dict[int, SeqSel] | None = None
    _layer_idx: int | None = None

    def _ensure_stats(self, kv_cache, query, cfg):
        global _STATS
        if _STATS is None:
            n_kv = kv_cache.unbind(1)[0].shape[2]
            _STATS = TriattnStats(cfg.stats_path, cfg.hf_id, n_kv,
                                  cfg.offset_max_length, query.device,
                                  dtype=torch.float32)
        if self._state is None:
            self._state = {}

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

        _gates = (
            ("output_is_None", output is None),
            ("max_query_len!=1", m.max_query_len != 1),
            ("kv_cache_empty", kv_cache.numel() == 0),
            ("not_causal", m.causal is not True),
            ("attn_type!=DECODER", self.attn_type != AttentionType.DECODER),
            ("sliding_window", self.sliding_window != (-1, -1)),
            ("alibi", self.alibi_slopes is not None),
            ("sinks", self.sinks is not None),
            ("dcp>1", getattr(self, "dcp_world_size", 1) > 1),
            ("use_cascade", bool(getattr(m, "use_cascade", False))),
            ("quantized_kv", bool(is_quantized_kv_cache(self.kv_cache_dtype))),
        )
        _hit = any(v for _, v in _gates)
        _countable = kv_cache.numel() != 0 and output is not None
        if _countable and not _hit:
            _ACT["eligible"] += 1
            _ACT["sparse"] += 1
        elif _countable:
            qsl = getattr(m, "query_start_loc", None)
            n_dec = 0
            if qsl is not None:
                try:
                    n_dec = int((torch.diff(qsl) == 1).sum())
                except Exception:                       # noqa: BLE001
                    n_dec = 0
            if n_dec:
                _ACT["eligible"] += 1
                key_r = ",".join(n for n, v in _gates if v)
                _ACT["dense_reasons"][key_r] = \
                    _ACT["dense_reasons"].get(key_r, 0) + 1

        # BATCH-SPLIT: when max_query_len!=1 is the SOLE tripped gate (mixed
        # chunked-prefill step), dense for prefill rows, TriAttention decode for
        # the decode rows.
        _other = [n for n, v in _gates if v and n != "max_query_len!=1"]
        if (_hit and not _other and _countable
                and not torch.cuda.is_current_stream_capturing()):
            self._ensure_stats(kv_cache, query, cfg)
            return self._forward_batchsplit(layer, query, key, value, kv_cache, m,
                                            output, cfg, output_scale,
                                            output_block_scale)

        # prefill / mixed / non-sparse -> stock dense FlashAttention (TTFT parity).
        if _hit:
            return super().forward(layer, query, key, value, kv_cache, m, output,
                                   output_scale=output_scale,
                                   output_block_scale=output_block_scale)

        self._ensure_stats(kv_cache, query, cfg)
        out3 = (output if output.dim() == 3
                else output.view(output.shape[0], self.num_heads, -1))
        triattn_sparse_decode(self._state, _STATS, query, kv_cache, m, out3,
                              self.scale, cfg, self._layer_idx)

        global _ANNOUNCED
        if not _ANNOUNCED:
            _ANNOUNCED = True
            print(f"[triattention] sparse decode ACTIVE (budget={cfg.budget} "
                  f"final_topk={cfg.topk} sink={cfg.sink_size} local={cfg.local_size} "
                  f"update_interval={cfg.update_interval} agg={cfg.aggregation} "
                  f"norm={cfg.normalize} stats={cfg.stats_path})", flush=True)
        return output

    # ------------------------------------------------------------------ #
    def _forward_batchsplit(self, layer, query, key, value, kv_cache, m,
                            output, cfg, output_scale, output_block_scale):
        """Mixed (prefill-chunk + decode) step: dense whole batch, then recompute
        the decode rows through the SAME triattn_sparse_decode on a compacted
        sub-batch (prune=False; prune the FULL batch here). Bit-identical to
        max_num_seqs=1 per decode row. Ported from src/rkv/backend/attn.py."""
        assert not torch.cuda.is_current_stream_capturing(), \
            "triattention: batch-split forward under CUDA-graph capture"
        super().forward(layer, query, key, value, kv_cache, m, output,
                        output_scale=output_scale,
                        output_block_scale=output_block_scale)
        n_req = m.seq_lens.shape[0]
        qsl_cpu = m.query_start_loc[:n_req + 1].cpu()
        sl_cpu = m.seq_lens[:n_req].cpu()
        ql = (qsl_cpu[1:n_req + 1] - qsl_cpu[:n_req]).tolist()
        sl = sl_cpu[:n_req].tolist()
        q0s = qsl_cpu[:n_req].tolist()
        dec_rows = [r for r in range(n_req) if ql[r] == 1 and sl[r] > 0]
        if not dec_rows:
            return output
        dev = query.device
        H = self.num_heads
        nt = m.num_actual_tokens
        q3 = query[:nt] if query.dim() == 3 else query[:nt].view(nt, H, -1)
        out3 = output[:nt] if output.dim() == 3 else output[:nt].view(nt, H, -1)
        rows_dev = torch.tensor(dec_rows, dtype=torch.long, device=dev)
        tok_dev = torch.tensor([q0s[r] for r in dec_rows], dtype=torch.long,
                               device=dev)
        q_dec = q3.index_select(0, tok_dev)
        out_dec = torch.empty_like(q_dec)
        sub_m = types.SimpleNamespace(
            seq_lens=m.seq_lens.index_select(0, rows_dev),
            block_table=m.block_table.index_select(0, rows_dev))
        triattn_sparse_decode(self._state, _STATS, q_dec, kv_cache, sub_m, out_dec,
                              self.scale, cfg, self._layer_idx, prune=False)
        out3.index_copy_(0, tok_dev, out_dec.to(out3.dtype))
        active = {int(m.block_table[r, 0]) for r in range(n_req)}
        for kk in [kk for kk in self._state if kk not in active]:
            del self._state[kk]
        _ACT["dense_reasons"]["max_query_len!=1"] = max(
            0, _ACT["dense_reasons"].get("max_query_len!=1", 0) - 1)
        if not _ACT["dense_reasons"].get("max_query_len!=1"):
            _ACT["dense_reasons"].pop("max_query_len!=1", None)
        _ACT["sparse"] += 1

        global _ANNOUNCED
        if not _ANNOUNCED:
            _ANNOUNCED = True
            print(f"[triattention] sparse decode ACTIVE via BATCH-SPLIT "
                  f"(n_dec={len(dec_rows)}/{n_req} budget={cfg.budget})", flush=True)
        return output
