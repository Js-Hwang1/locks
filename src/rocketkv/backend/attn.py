"""RocketKVAttentionImpl -- FlashAttentionImpl + genuinely-sparse RocketKV decode.

Prefill/mixed runs stock FA but seeds each sequence's observation window with its
trailing prompt queries; pure decode on a non-dense layer runs stage 1 once
(permanent SnapKV++ eviction) and stage 2 (HSA top-k) every step. Everything else
inherits stock FA (same contract as src/snapkv, src/chunkkv).

A MIXED chunked-prefill step (another sequence's prefill chunk co-scheduled with
this sequence's decode row) does NOT bail to dense any more: it seeds the prefill
rows and then re-runs the decode rows through the SAME sparse path (BATCH-SPLIT,
ported from src/quest and src/shadowkv). Bailing the whole step served those rows
as FullKV under the rocketkv tag.
"""
from __future__ import annotations

import atexit
import re
from typing import Dict

import torch

from vllm.utils.torch_utils import is_quantized_kv_cache
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

from ..config import get_active
from ..decode import (RocketKVSeqState, rocketkv_seed_window,
                      rocketkv_sparse_decode)

_ANNOUNCED = False


# ---------------------------------------------------------------------------- #
# SPARSE-ACTIVATION ACCOUNTING (always on; cheap python ints, no device sync).
# Mirrors src/quest/backend/attn.py.
#
# A rocketkv cell is only a RocketKV result if EVERY eligible decode row actually
# took the sparse path. Under vLLM V1 chunked prefill with max_num_seqs > 1 a
# decode row is co-scheduled with another sequence's prefill chunk, so
# max_query_len is the chunk size rather than 1; the old gate then routed the
# WHOLE step to dense FlashAttention and the cell scored like FullKV under a
# rocketkv tag. frac < 1.0 INVALIDATES the cell.
# ---------------------------------------------------------------------------- #
_ACT = {"eligible": 0, "sparse": 0, "dense_fallback_reasons": {}}


def get_activation():
    """{eligible, sparse, frac, dense_fallback_reasons} over eligible decode
    steps. frac < 1.0 INVALIDATES the cell."""
    e = _ACT["eligible"]
    if e == 0:
        return None
    return {"eligible": e, "sparse": _ACT["sparse"],
            "frac": _ACT["sparse"] / e,
            "dense_fallback_reasons": dict(_ACT["dense_fallback_reasons"])}


@atexit.register
def _activation_report():
    a = get_activation()
    if a is None:
        return
    verdict = "OK" if a["frac"] >= 1.0 else "INVALID -- NOT A ROCKETKV RESULT"
    print(f"[rocketkv] SPARSE ACTIVATION {a['sparse']}/{a['eligible']} eligible "
          f"decode steps = {100 * a['frac']:.2f}%  [{verdict}]", flush=True)
    if a["dense_fallback_reasons"]:
        print(f"[rocketkv]   decode rows served DENSE by gate: "
              f"{a['dense_fallback_reasons']}", flush=True)


def _layer_index(layer) -> int:
    name = getattr(layer, "layer_name", "") or ""
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else (1 << 30)


class RocketKVAttentionImpl(FlashAttentionImpl):
    _state: Dict[int, RocketKVSeqState] | None = None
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

        # ITEMIZED gates (was a single collapsed `common_sparse` boolean, which
        # made it impossible to say WHICH predicate sent a step to dense).
        _gates = (
            ("output_is_None", output is None),
            ("max_query_len!=1", m.max_query_len != 1),
            ("kv_cache_empty", kv_cache.numel() == 0),
            ("dense_layer", self._layer_idx in cfg.dense_layers),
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
        # Count DECODE ROWS (query_len == 1), not steps: in a mixed chunked-prefill
        # batch a decode row rides along with a prefill chunk, and it is exactly
        # those rows that get silently served dense.
        _countable = (self._layer_idx not in cfg.dense_layers
                      and kv_cache.numel() != 0 and output is not None)
        _n_dec = None
        if _countable and not _hit:
            _ACT["eligible"] += 1
            _ACT["sparse"] += 1
        elif _countable:
            qsl = getattr(m, "query_start_loc", None)
            _n_dec = 0
            if qsl is not None:
                try:
                    _n_dec = int((torch.diff(qsl) == 1).sum())
                except Exception:                       # noqa: BLE001
                    _n_dec = 0
            if _n_dec:                                  # decode rows served DENSE
                _ACT["eligible"] += 1
                k = ",".join(n for n, v in _gates if v)
                _ACT["dense_fallback_reasons"][k] = \
                    _ACT["dense_fallback_reasons"].get(k, 0) + 1

        # BATCH-SPLIT: when `max_query_len!=1` is the SOLE tripped gate this is a
        # mixed chunked-prefill step whose decode rows are perfectly serviceable.
        # `_n_dec` is reused from the accounting above, so a PURE-prefill step
        # (no decode row) skips the split entirely instead of paying its
        # per-layer D2H syncs to discover there is nothing to do.
        _other = [n for n, v in _gates if v and n != "max_query_len!=1"]
        if (_hit and not _other and _countable and _n_dec
                and not torch.cuda.is_current_stream_capturing()):
            return self._forward_batchsplit(layer, query, key, value, kv_cache, m,
                                            output, cfg, output_scale,
                                            output_block_scale)

        if _hit:
            # A step that is not a pure sparse decode still has to seed the
            # observation window of its prefill rows -- stage 1 cannot run
            # without them. PURE-prefill steps land here (max_query_len != 1 and
            # _n_dec == 0), as does anything tripping a second gate.
            if (self._layer_idx not in cfg.dense_layers and output is not None
                    and kv_cache.numel() != 0 and m.max_query_len != 1
                    and m.causal is True
                    and self.attn_type == AttentionType.DECODER
                    and not torch.cuda.is_current_stream_capturing()):
                if self._state is None:
                    self._state = {}
                rocketkv_seed_window(self._state, query, m, cfg)
            return super().forward(layer, query, key, value, kv_cache, m, output,
                                   output_scale=output_scale,
                                   output_block_scale=output_block_scale)

        if self._state is None:
            self._state = {}
        out3 = (output if output.dim() == 3
                else output.view(output.shape[0], self.num_heads, -1))
        rocketkv_sparse_decode(self._state, query, kv_cache, m.block_table,
                               m.seq_lens, out3, self.scale, cfg)

        global _ANNOUNCED
        if not _ANNOUNCED:
            _ANNOUNCED = True
            print(f"[rocketkv] two-stage sparse decode ACTIVE "
                  f"(token_budget={cfg.budget} max_new={cfg.max_new_tokens} "
                  f"window={cfg.window_size} kernel={cfg.kernel_size} "
                  f"r={cfg.r_override or 'adaptive'})", flush=True)
        return output

    # ------------------------------------------------------------------ #
    def _forward_batchsplit(self, layer, query, key, value, kv_cache, m,
                            output, cfg, output_scale, output_block_scale):
        """Mixed (prefill-chunk + decode) step: dense for the prefill rows,
        RocketKV for the decode rows. Mechanism ported from
        src/quest/backend/attn.py::_forward_batchsplit and
        src/shadowkv/backend/attn.py::_forward_batchsplit.

        Three RocketKV-specific hazards handled here:
          * the observation window of the PREFILL rows must still be seeded --
            this step is the only place their trailing queries are visible, and
            stage 1 cannot run without them;
          * the TRUE prompt length of every prefill row is recorded (inside
            rocketkv_seed_window) so a row whose first sparse step is delayed
            cannot infer prompt_len = S-1 and freeze generated tokens into the
            stage-1 kept set;
          * state eviction is scoped to the FULL batch (`evict_active`), so the
            decode-only sub-batch cannot evict a live prefill row's window.
        """
        assert not torch.cuda.is_current_stream_capturing(), \
            "rocketkv: batch-split forward under CUDA-graph capture"
        if self._state is None:
            self._state = {}
        # seed BEFORE the dense pass, exactly as the old max_query_len!=1 branch
        # did (super().forward does not modify `query`, so the order is cosmetic;
        # keeping it identical keeps prefill behaviour bit-for-bit unchanged).
        rocketkv_seed_window(self._state, query, m, cfg)
        super().forward(layer, query, key, value, kv_cache, m, output,
                        output_scale=output_scale,
                        output_block_scale=output_block_scale)
        n_req = m.seq_lens.shape[0]
        qsl_cpu = m.query_start_loc[:n_req + 1].cpu()
        sl = m.seq_lens[:n_req].cpu().tolist()
        ql = (qsl_cpu[1:n_req + 1] - qsl_cpu[:n_req]).tolist()
        q0s = qsl_cpu[:n_req].tolist()
        dec_rows = [r for r in range(n_req) if ql[r] == 1 and sl[r] > 0]
        if not dec_rows:
            return output
        dev = query.device
        H = self.num_heads
        nt = m.num_actual_tokens
        q3 = query[:nt] if query.dim() == 3 else query[:nt].view(nt, H, -1)
        out3 = output[:nt] if output.dim() == 3 else output[:nt].view(nt, H, -1)
        # step-constant index tensors, cached on the metadata so the L layers of
        # one step do not each pay a blocking H2D.
        _bs = getattr(m, "_rocketkv_bs_idx", None)
        if _bs is None:
            _bs = {"rows": torch.tensor(dec_rows, dtype=torch.long, device=dev),
                   "tok": torch.tensor([q0s[r] for r in dec_rows],
                                       dtype=torch.long, device=dev)}
            m._rocketkv_bs_idx = _bs
        rows_dev, tok_dev = _bs["rows"], _bs["tok"]
        q_dec = q3.index_select(0, tok_dev)
        out_dec = torch.empty_like(q_dec)
        full_active = {int(m.block_table[r, 0]) for r in range(n_req)}
        rocketkv_sparse_decode(self._state, q_dec, kv_cache,
                               m.block_table.index_select(0, rows_dev),
                               m.seq_lens.index_select(0, rows_dev),
                               out_dec, self.scale, cfg,
                               evict_active=full_active)
        out3.index_copy_(0, tok_dev, out_dec.to(out3.dtype))
        # these rows ran SPARSE; undo the fallback the counter recorded above
        k = "max_query_len!=1"
        if _ACT["dense_fallback_reasons"].get(k):
            _ACT["dense_fallback_reasons"][k] -= 1
            if not _ACT["dense_fallback_reasons"][k]:
                _ACT["dense_fallback_reasons"].pop(k)
        _ACT["sparse"] += 1

        global _ANNOUNCED
        if not _ANNOUNCED:
            _ANNOUNCED = True
            print(f"[rocketkv] two-stage sparse decode ACTIVE via BATCH-SPLIT "
                  f"(n_dec={len(dec_rows)}/{n_req} token_budget={cfg.budget} "
                  f"max_new={cfg.max_new_tokens} window={cfg.window_size} "
                  f"kernel={cfg.kernel_size} "
                  f"r={cfg.r_override or 'adaptive'})", flush=True)
        return output
