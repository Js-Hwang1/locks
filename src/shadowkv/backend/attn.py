"""ShadowkvAttentionImpl -- FlashAttentionImpl + faithful ShadowKV sparse decode.

Prefill / mixed / cascade / non-decoder paths inherit stock FlashAttention (same
contract as src/pariskv, src/snapkv, src/kvzip), so TTFT is untouched.  Pure
single-token decode on every decoder layer runs the ShadowKV approximation:
exact-key landmark retrieval + low-rank reconstruction of the selected chunks.
There is NO redundant dense pass on a sparse step.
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
from ..decode import SeqState, record_prompt_len, shadowkv_sparse_decode
from ..rope import rope_spec_for_model

_ANNOUNCED = False


# ---------------------------------------------------------------------------- #
# SPARSE-ACTIVATION ACCOUNTING. Mirrors src/quest/backend/attn.py.
# NOTE: this is deliberately SEPARATE from decode.get_workload()'s
# `dense_step_frac`, which counts only the short-context degenerate branch INSIDE
# shadowkv_sparse_decode. Steps that bail at the gate above never reach that
# function, so `dense_step_frac` would read 0.0 while the cell was contaminated.
# Do not conflate the two.
# ---------------------------------------------------------------------------- #
_ACT = {"eligible": 0, "sparse": 0, "dense_fallback_reasons": {}}


def get_activation():
    """{eligible, sparse, frac, dense_fallback_reasons}. frac < 1.0 INVALIDATES
    the cell -- part of it was served as FullKV under the shadowkv tag."""
    e = _ACT["eligible"]
    if e == 0:
        return None
    return {"eligible": e, "sparse": _ACT["sparse"], "frac": _ACT["sparse"] / e,
            "dense_fallback_reasons": dict(_ACT["dense_fallback_reasons"])}


@atexit.register
def _activation_report():
    a = get_activation()
    if a is None:
        return
    v = "OK" if a["frac"] >= 1.0 else "INVALID -- NOT A SHADOWKV RESULT"
    print(f"[shadowkv] SPARSE ACTIVATION {a['sparse']}/{a['eligible']} eligible "
          f"decode steps = {100 * a['frac']:.2f}%  [{v}]", flush=True)
    if a["dense_fallback_reasons"]:
        print(f"[shadowkv]   decode rows served DENSE by gate: "
              f"{a['dense_fallback_reasons']}", flush=True)


def _layer_index(layer) -> int:
    name = getattr(layer, "layer_name", "") or ""
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else (1 << 30)


class ShadowkvAttentionImpl(FlashAttentionImpl):
    _state: Dict[int, SeqState] | None = None
    _layer_idx: int | None = None
    _rope = None            # rope.RopeSpec, resolved from the served model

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
        # Count DECODE ROWS, not steps: under chunked prefill with mns>1 a decode
        # row rides along with another sequence's prefill chunk and is exactly
        # what gets silently served dense. A cell whose activation is not 100%
        # is NOT a ShadowKV result.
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
                k = ",".join(n for n, v in _gates if v)
                _ACT["dense_fallback_reasons"][k] = \
                    _ACT["dense_fallback_reasons"].get(k, 0) + 1

        _other = [n for n, v in _gates if v and n != "max_query_len!=1"]
        if (_hit and not _other and _countable
                and not torch.cuda.is_current_stream_capturing()):
            return self._forward_batchsplit(layer, query, key, value, kv_cache, m,
                                            output, cfg, output_scale,
                                            output_block_scale)

        if _hit:
            return super().forward(layer, query, key, value, kv_cache, m, output,
                                   output_scale=output_scale,
                                   output_block_scale=output_block_scale)

        if self._state is None:
            self._state = {}
        if self._rope is None:
            assert cfg.hf_id, ("shadowkv needs KVCOMP_SHADOWKV_HF_ID to recover "
                               "the RoPE frequencies (SVD is on PRE-RoPE keys)")
            self._rope = rope_spec_for_model(cfg.hf_id, query.device)
        out3 = (output if output.dim() == 3
                else output.view(output.shape[0], self.num_heads, -1))
        R_ = m.seq_lens.shape[0]
        _active = {int(m.block_table[r, 0]) for r in range(R_)}
        shadowkv_sparse_decode(self._state, query, kv_cache, m.block_table,
                               m.seq_lens, out3, self.scale, cfg,
                               self._layer_idx, self._rope,
                               evict_active=_active)

        global _ANNOUNCED
        if not _ANNOUNCED:
            _ANNOUNCED = True
            print(f"[shadowkv] sparse decode ACTIVE (budget={cfg.budget} "
                  f"rank={cfg.rank} chunk={cfg.chunk_size} "
                  f"local_chunk={cfg.local_chunk})", flush=True)
        return output


    # ------------------------------------------------------------------ #
    def _forward_batchsplit(self, layer, query, key, value, kv_cache, m,
                            output, cfg, output_scale, output_block_scale):
        """Mixed (prefill-chunk + decode) step: dense for the prefill rows,
        ShadowKV for the decode rows. Mechanism ported from
        src/quest/backend/attn.py::_forward_batchsplit (itself from src/lse).

        Two ShadowKV-specific hazards handled here, which Quest does not have:
          * state eviction is scoped to the FULL batch (`evict_active`), so a
            decode-only sub-batch cannot evict a prefill row's live state;
          * the TRUE prompt length of every row is recorded BEFORE the split, so
            a row whose first sparse step is delayed cannot infer prompt_len =
            S-1 and fold generated tokens into the SVD basis / landmarks.
        """
        assert not torch.cuda.is_current_stream_capturing(), \
            "shadowkv: batch-split forward under CUDA-graph capture"
        super().forward(layer, query, key, value, kv_cache, m, output,
                        output_scale=output_scale,
                        output_block_scale=output_block_scale)
        n_req = m.seq_lens.shape[0]
        qsl = m.query_start_loc[:n_req + 1].cpu()
        sl = m.seq_lens[:n_req].cpu().tolist()
        ql = (qsl[1:n_req + 1] - qsl[:n_req]).tolist()
        q0s = qsl[:n_req].tolist()
        # record the true prompt length for PREFILL rows now: a row still in
        # prefill has generated nothing, so its current seq_len IS its prompt.
        for r in range(n_req):
            if ql[r] != 1 and sl[r] > 0:
                record_prompt_len(int(m.block_table[r, 0]), int(sl[r]))
        dec_rows = [r for r in range(n_req) if ql[r] == 1 and sl[r] > 0]
        if not dec_rows:
            return output
        dev = query.device
        H = self.num_heads
        nt = m.num_actual_tokens
        q3 = query[:nt] if query.dim() == 3 else query[:nt].view(nt, H, -1)
        out3 = output[:nt] if output.dim() == 3 else output[:nt].view(nt, H, -1)
        _bs = getattr(m, "_shadowkv_bs_idx", None)
        if _bs is None:
            _bs = {"rows": torch.tensor(dec_rows, dtype=torch.long, device=dev),
                   "tok": torch.tensor([q0s[r] for r in dec_rows],
                                       dtype=torch.long, device=dev)}
            m._shadowkv_bs_idx = _bs
        rows_dev, tok_dev = _bs["rows"], _bs["tok"]
        if self._state is None:
            self._state = {}
        if self._rope is None:
            assert cfg.hf_id, ("shadowkv needs KVCOMP_SHADOWKV_HF_ID to recover "
                               "the RoPE frequencies (SVD is on PRE-RoPE keys)")
            self._rope = rope_spec_for_model(cfg.hf_id, query.device)
        q_dec = q3.index_select(0, tok_dev)
        out_dec = torch.empty_like(q_dec)
        full_active = {int(m.block_table[r, 0]) for r in range(n_req)}
        shadowkv_sparse_decode(self._state, q_dec, kv_cache,
                               m.block_table.index_select(0, rows_dev),
                               m.seq_lens.index_select(0, rows_dev),
                               out_dec, self.scale, cfg, self._layer_idx,
                               self._rope, evict_active=full_active)
        out3.index_copy_(0, tok_dev, out_dec.to(out3.dtype))
        # these rows ran SPARSE; undo the fallback the counter recorded above
        k = "max_query_len!=1"
        if _ACT["dense_fallback_reasons"].get(k):
            _ACT["dense_fallback_reasons"][k] -= 1
            if not _ACT["dense_fallback_reasons"][k]:
                _ACT["dense_fallback_reasons"].pop(k)
        _ACT["sparse"] += 1
        return output
