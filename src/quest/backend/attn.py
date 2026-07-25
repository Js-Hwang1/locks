"""QuestAttentionImpl -- FlashAttentionImpl + genuinely-sparse Quest decode.

Only a plain pure single-token decode step (max_query_len == 1) on a standard
causal decoder layer whose index >= dense_layers runs the Quest sparse path;
every other path (prefill, mixed/chunked batch, the first ``dense_layers``
decoder layers, cascade, encoder, sliding window, quantized cache, ...) inherits
stock FlashAttention unchanged (this is a FlashAttentionImpl subclass).  This
mirrors the official Quest, which keeps prefill and the first two decoder layers
dense (quest_attention.py:84 ``q_len > 1 or layer_id < 2``).

There is NO redundant dense pass: for a sparse decode step we do NOT call the
FlashAttention forward at all -- we read the (already-written) paged KV cache,
select per-query-head pages, and attend only those.  The KV cache write happens
in the separate ``do_kv_cache_update`` op that vLLM runs BEFORE this forward
(``forward_includes_kv_cache_update = False``); we override it only to invalidate
the frozen-page envelope cache for any physical block that was written.
"""
from __future__ import annotations

import atexit
import os
import re

import torch

from vllm.utils.torch_utils import is_quantized_kv_cache
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

from ..config import get_active
from ..decode import QuestEnvelopeCache, quest_sparse_decode

_ANNOUNCED = False
_DIAG = bool(os.environ.get("KVCOMP_QUEST_DIAG"))
_DIAG_SEEN: set[str] = set()

# ---------------------------------------------------------------------------- #
# SPARSE-ACTIVATION ACCOUNTING (always on; cheap python ints, no device sync).
#
# A Quest cell is only a Quest result if EVERY eligible decode step actually took
# the sparse path. Under vLLM V1 chunked prefill with max_num_seqs > 1, a decode
# step is co-scheduled with another sequence's prefill chunk, so max_query_len is
# the chunk size rather than 1, and the gate silently routes the whole step to
# dense FlashAttention -- the cell then scores like FullKV under a quest tag.
# This counts eligible decode steps (non-leading layers) and how many were sparse,
# so the runner can REFUSE any cell whose activation is not 100%.
# ---------------------------------------------------------------------------- #
_ACT = {"eligible": 0, "sparse": 0, "dense_fallback_reasons": {}}


def get_activation():
    """{eligible, sparse, frac, dense_fallback_reasons} over eligible decode
    steps (layer_idx >= dense_layers). frac < 1.0 INVALIDATES the cell."""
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
    verdict = "OK" if a["frac"] >= 1.0 else "INVALID -- NOT A QUEST RESULT"
    print(f"[quest] SPARSE ACTIVATION {a['sparse']}/{a['eligible']} eligible "
          f"decode steps = {100 * a['frac']:.2f}%  [{verdict}]", flush=True)
    if a["dense_fallback_reasons"]:
        print(f"[quest]   decode rows served DENSE by gate: "
              f"{a['dense_fallback_reasons']}", flush=True)


def _layer_index(layer) -> int:
    """Decoder layer index from vLLM's layer_name (e.g.
    'model.layers.5.self_attn.attn').  Large sentinel if unparseable (so it is
    NOT mistaken for a leading dense layer)."""
    name = getattr(layer, "layer_name", "") or ""
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else (1 << 30)


class QuestAttentionImpl(FlashAttentionImpl):
    """FlashAttentionImpl + Quest pure-decode page selection.

    One impl instance is constructed per attention layer, so the frozen-page
    envelope cache (``self._env``) is naturally per-layer state."""

    # per-layer state (created lazily; the impl is one-per-layer)
    _env: QuestEnvelopeCache | None = None
    _layer_idx: int | None = None

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        """Write KV normally, then invalidate the envelope cache for every
        physical block that was touched (a frozen page's envelope is valid only
        while nothing is written to its block).  This runs BEFORE forward(), for
        prefill and decode alike, so it correctly catches decode finalization and
        block recycling."""
        super().do_kv_cache_update(layer, key, value, kv_cache, slot_mapping)
        if self._env is not None and slot_mapping.numel() and kv_cache.numel():
            block_size = kv_cache.shape[2]
            touched = torch.div(slot_mapping, block_size, rounding_mode="floor")
            self._env.invalidate(touched.unique())

    def forward(self, layer, query, key, value, kv_cache, attn_metadata,
                output=None, output_scale=None, output_block_scale=None):
        m = attn_metadata
        cfg = get_active()

        # Delegate everything that is not a plain pure-decode step on a standard
        # causal decoder layer (index >= dense_layers) with an unquantized
        # resident cache to stock FlashAttention (dense).  Prefill / mixed steps,
        # the leading dense layers, profiling, etc. all take this branch.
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
            ("leading_dense_layer", self._layer_idx < cfg.dense_layers),
            ("use_cascade", bool(getattr(m, "use_cascade", False))),
            ("not_causal", m.causal is not True),
            ("attn_type!=DECODER", self.attn_type != AttentionType.DECODER),
            ("sliding_window", self.sliding_window != (-1, -1)),
            ("alibi", self.alibi_slopes is not None),
            ("sinks", self.sinks is not None),
            ("dcp>1", getattr(self, "dcp_world_size", 1) > 1),
            ("quantized_kv", bool(is_quantized_kv_cache(self.kv_cache_dtype))),
        )
        _hit = any(v for _, v in _gates)
        # Count DECODE ROWS (query_len == 1), not steps: in a mixed chunked-prefill
        # batch a decode row rides along with a prefill chunk, and it is exactly
        # those rows that get silently served dense. Derived from query_start_loc,
        # which is stable across vLLM V1 versions. Only computed on a fallback for
        # a non-leading layer with a live cache -- in a correct run (max_num_seqs=1)
        # that is prefill-only, so the sync cost is bounded and off the decode path.
        _countable = (self._layer_idx >= cfg.dense_layers
                      and kv_cache.numel() != 0 and output is not None)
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
            if n_dec:                                   # decode rows served DENSE
                _ACT["eligible"] += 1
                key = ",".join(n for n, v in _gates if v)
                _ACT["dense_fallback_reasons"][key] = \
                    _ACT["dense_fallback_reasons"].get(key, 0) + 1

        # BATCH-SPLIT: when `max_query_len!=1` is the SOLE tripped gate, this is a
        # mixed chunked-prefill step whose decode rows are perfectly serviceable --
        # bailing the whole step served them as FullKV and silently inflated the
        # tag (measured: 89.23% activation at b=64, 210/1950 rows dense). Split
        # instead: dense for the prefill rows, Quest selection for the decode rows.
        # Every OTHER gate still delegates, unchanged.
        _other = [n for n, v in _gates if v and n != "max_query_len!=1"]
        if (_hit and not _other and _countable
                and not torch.cuda.is_current_stream_capturing()):
            if self._env is None:
                self._env = QuestEnvelopeCache()
            return self._forward_batchsplit(layer, query, key, value, kv_cache, m,
                                            output, cfg, output_scale,
                                            output_block_scale)

        if _hit:
            # KVCOMP_QUEST_DIAG=1: name the predicate that sent this layer/step to
            # dense. Diagnosis only -- selection and outputs are untouched, and the
            # branch taken is identical with the flag on or off. Needed because a
            # silent dense fallback scores like FullKV under a quest tag.
            if _DIAG:
                global _DIAG_SEEN
                key = ",".join(n for n, v in _gates if v)
                if key not in _DIAG_SEEN:
                    _DIAG_SEEN.add(key)
                    print(f"[quest][diag] DENSE fallback: {key} "
                          f"(layer_idx={self._layer_idx} "
                          f"layer_name={getattr(layer, 'layer_name', '?')!r} "
                          f"max_query_len={getattr(m, 'max_query_len', '?')} "
                          f"attn_type={self.attn_type} "
                          f"sliding_window={self.sliding_window})", flush=True)
            return super().forward(layer, query, key, value, kv_cache, m, output,
                                   output_scale=output_scale,
                                   output_block_scale=output_block_scale)

        # --- pure single-token decode on a sparse layer: NO dense pass. -------
        if self._env is None:
            self._env = QuestEnvelopeCache()
        out3 = (output if output.dim() == 3
                else output.view(output.shape[0], self.num_heads, -1))
        quest_sparse_decode(self._env, query, kv_cache, m.block_table,
                            m.seq_lens, out3, self.scale, cfg)

        global _ANNOUNCED
        if not _ANNOUNCED:
            _ANNOUNCED = True
            bp = (f"{cfg.budget_pages}pg" if cfg.budget_pages is not None
                  else f"{cfg.budget}tok")
            print(f"[quest] sparse decode ACTIVE (budget={bp} page={cfg.page} "
                  f"min_pages={cfg.min_pages} dense_layers={cfg.dense_layers})",
                  flush=True)
        return output

    # ------------------------------------------------------------------ #
    def _forward_batchsplit(self, layer, query, key, value, kv_cache, m,
                            output, cfg, output_scale, output_block_scale):
        """BATCH-SPLIT forward for mixed (prefill-chunk + decode) steps.

        Mechanism ported verbatim from src/lse/backend/attn.py::
        _forward_batchsplit (itself ported from the LOCKS fast path), NOT
        reinvented:

          * stock FA runs over the WHOLE batch first -- exactly right for the
            prefill rows, which need dense causal attention over their chunk
            plus resident prefix;
          * the decode rows are then recomputed on a compacted sub-batch through
            the SAME ``quest_sparse_decode`` the pure-decode path calls, and
            written over their slots.

        Overwriting is what keeps this bit-identical to max_num_seqs=1: the
        sub-batch sees identical q / block_table / seq_lens, so the envelope
        selection and the sparse decode are the same functions of the same
        inputs. Nothing about Quest's page-max bound or its 2 leading dense
        layers changes -- only WHICH rows reach the sparse path.
        """
        assert not torch.cuda.is_current_stream_capturing(), \
            "quest: batch-split forward under CUDA-graph capture"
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
        # step-constant index tensors, cached on the metadata so the L layers of
        # one step do not each pay a blocking H2D.
        _bs = getattr(m, "_quest_bs_idx", None)
        if _bs is None:
            _bs = {"rows": torch.tensor(dec_rows, dtype=torch.long, device=dev),
                   "tok": torch.tensor([q0s[r] for r in dec_rows],
                                       dtype=torch.long, device=dev)}
            m._quest_bs_idx = _bs
        rows_dev, tok_dev = _bs["rows"], _bs["tok"]
        q_dec = q3.index_select(0, tok_dev)
        out_dec = torch.empty_like(q_dec)
        quest_sparse_decode(self._env, q_dec, kv_cache,
                            m.block_table.index_select(0, rows_dev),
                            m.seq_lens.index_select(0, rows_dev),
                            out_dec, self.scale, cfg)
        out3.index_copy_(0, tok_dev, out_dec.to(out3.dtype))
        # these rows are SPARSE now; the caller already counted the step as a
        # fallback, so undo that and record the truth.
        _ACT["dense_fallback_reasons"]["max_query_len!=1"] = max(
            0, _ACT["dense_fallback_reasons"].get("max_query_len!=1", 0) - 1)
        if not _ACT["dense_fallback_reasons"].get("max_query_len!=1"):
            _ACT["dense_fallback_reasons"].pop("max_query_len!=1", None)
        _ACT["sparse"] += 1

        global _ANNOUNCED
        if not _ANNOUNCED:
            _ANNOUNCED = True
            bp = (f"{cfg.budget_pages}pg" if cfg.budget_pages is not None
                  else f"{cfg.budget}tok")
            print(f"[quest] sparse decode ACTIVE via BATCH-SPLIT "
                  f"(n_dec={len(dec_rows)}/{n_req} budget={bp} page={cfg.page} "
                  f"min_pages={cfg.min_pages} dense_layers={cfg.dense_layers})",
                  flush=True)
        return output
