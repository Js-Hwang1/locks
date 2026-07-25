"""KVzipAttentionImpl -- FlashAttentionImpl + genuinely-sparse KVzip decode.

Prefill/mixed runs stock FA (KVzip is query-agnostic: the kept-set is precomputed
by the torch reconstruction scorer, not from the prefill). Pure decode on a non-
dense layer attends only the frozen KVzip-kept context positions (loaded from
kept_store for the active record) + the query tail (question + generated). Same
contract as src/quest/backend/attn.py (FlashAttentionImpl subclass).

WHY THIS PORT IS max_num_seqs == 1 ONLY (read before raising it)
---------------------------------------------------------------
KVzip is EVICTION-based and query-agnostic: the kept-set is a property of the
RECORD, computed once by the offline scorer and loaded from disk by the runner
just before that record's generate().  ``kept_store`` therefore holds exactly
ONE (kept, ctx_len) pair at a time, and this backend has no way to map a batch
ROW back to the record it belongs to -- vLLM's attention metadata carries no
request identity, and the only per-row handle it does carry (block_table[r, 0])
is a physical block id that vLLM RECYCLES across requests.  With two rows in a
decode batch, both would read record 0's kept-set at record 0's ctx_len, which
is silent cross-record corruption, not a fallback.  So:

  * a decode batch with more than one row while a kept-set is active is a HARD
    ERROR (assert), never a best-effort read;
  * a decode step with NO kept-set active is an itemized DENSE GATE (counted as
    a dense fallback so the activation gate fails the cell), never a silent
    full-attention pass dressed up as sparse.

Raising this port to max_num_seqs > 1 requires a real row->record binding (see
``kept_store`` for the proposed mechanism); the batch-split path below is
already in place for when it lands.
"""
from __future__ import annotations

import atexit
import os
import re

import torch

from vllm.utils.torch_utils import is_quantized_kv_cache
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

from .. import kept_store
from ..config import get_active
from ..decode import kvzip_sparse_decode

_ANNOUNCED = False
_DIAG = bool(os.environ.get("KVCOMP_KVZIP_DIAG"))
_DIAG_SEEN: set[str] = set()

# ---------------------------------------------------------------------------- #
# SPARSE-ACTIVATION ACCOUNTING (always on; cheap python ints, no device sync).
#
# A KVzip cell is only a KVzip result if EVERY eligible decode row actually took
# the sparse path.  Two ways a row can be served FullKV under the kvzip tag:
#
#   (1) vLLM V1 chunked prefill with max_num_seqs > 1 co-schedules a decode row
#       with another sequence's prefill chunk, so max_query_len is the chunk size
#       rather than 1 and the whole step bails to dense FlashAttention (measured
#       on the sibling Quest port: 89.23% activation at b=64).  Handled by
#       _forward_batchsplit below, mirroring src/quest/backend/attn.py and
#       src/shadowkv/backend/attn.py.
#   (2) the runner never registered a kept-set for this record, so the decode
#       had nothing to select with.  This used to be a SILENT dense fallback
#       inside decode.py ("if no kept-set is active ... falls back to dense"),
#       indistinguishable from a FullKV run in the output and invisible to any
#       counter.  It is now the itemized gate `no_kept_set`, so the cell's
#       activation drops below 1.0 and benchmarks/run.py rejects it.
#
# Counts DECODE ROWS via torch.diff(query_start_loc) == 1, not steps.
# ---------------------------------------------------------------------------- #
_ACT = {"eligible": 0, "sparse": 0, "dense_fallback_reasons": {}}


def get_activation():
    """{eligible, sparse, frac, dense_fallback_reasons} over eligible decode
    steps. frac < 1.0 INVALIDATES the cell -- part of it ran FullKV."""
    e = _ACT["eligible"]
    if e == 0:
        return None
    return {"eligible": e, "sparse": _ACT["sparse"], "frac": _ACT["sparse"] / e,
            "dense_fallback_reasons": dict(_ACT["dense_fallback_reasons"])}


def reset_activation() -> None:
    """Zero the counters. The 2-phase runner reuses ONE engine across every
    budget in --budgets, so without this every B{n} manifest after the first
    would carry the previous cells' counts as well."""
    _ACT["eligible"] = 0
    _ACT["sparse"] = 0
    _ACT["dense_fallback_reasons"] = {}


@atexit.register
def _activation_report():
    a = get_activation()
    if a is None:
        return
    v = "OK" if a["frac"] >= 1.0 else "INVALID -- NOT A KVZIP RESULT"
    print(f"[kvzip] SPARSE ACTIVATION {a['sparse']}/{a['eligible']} eligible "
          f"decode steps = {100 * a['frac']:.2f}%  [{v}]", flush=True)
    if a["dense_fallback_reasons"]:
        print(f"[kvzip]   decode rows served DENSE by gate: "
              f"{a['dense_fallback_reasons']}", flush=True)


def _layer_index(layer) -> int:
    name = getattr(layer, "layer_name", "") or ""
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else (1 << 30)


class KVzipAttentionImpl(FlashAttentionImpl):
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

        active = kept_store.get_active()
        # ITEMIZED gates (was a single collapsed `common_sparse` boolean, which
        # made it impossible to say WHICH predicate sent a step to dense).
        _gates = (
            ("output_is_None", output is None),
            ("max_query_len!=1", m.max_query_len != 1),
            ("kv_cache_empty", kv_cache.numel() == 0),
            ("dense_layer", self._layer_idx in cfg.dense_layers),
            ("no_kept_set", active is None),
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
        # Only count steps that COULD have been sparse: a live cache, a real
        # output buffer, and a compressible layer.  The pre-KV-cache profiling
        # run and the configured dense layers are not evidence either way.
        _countable = (kv_cache.numel() != 0 and output is not None
                      and self._layer_idx not in cfg.dense_layers)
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
                k = ",".join(n for n, v in _gates if v)
                _ACT["dense_fallback_reasons"][k] = \
                    _ACT["dense_fallback_reasons"].get(k, 0) + 1

        # BATCH-SPLIT: when `max_query_len!=1` is the SOLE tripped gate, this is a
        # mixed chunked-prefill step whose decode rows are perfectly serviceable --
        # bailing the whole step serves them as FullKV and silently inflates the
        # tag.  Split instead: dense for the prefill rows, KVzip for the decode
        # rows.  Every OTHER gate still delegates, unchanged.
        _other = [n for n, v in _gates if v and n != "max_query_len!=1"]
        if (_hit and not _other and _countable
                and not torch.cuda.is_current_stream_capturing()):
            return self._forward_batchsplit(layer, query, key, value, kv_cache, m,
                                            output, cfg, output_scale,
                                            output_block_scale)

        if _hit:
            if _DIAG:
                k = ",".join(n for n, v in _gates if v)
                if k not in _DIAG_SEEN:
                    _DIAG_SEEN.add(k)
                    print(f"[kvzip][diag] DENSE fallback: {k} "
                          f"(layer_idx={self._layer_idx} "
                          f"max_query_len={getattr(m, 'max_query_len', '?')})",
                          flush=True)
            return super().forward(layer, query, key, value, kv_cache, m, output,
                                   output_scale=output_scale,
                                   output_block_scale=output_block_scale)

        out3 = (output if output.dim() == 3
                else output.view(output.shape[0], self.num_heads, -1))
        kvzip_sparse_decode(query, kv_cache, m.block_table, m.seq_lens, out3,
                            self.scale, self._layer_idx)

        global _ANNOUNCED
        if not _ANNOUNCED:
            _ANNOUNCED = True
            print(f"[kvzip] sparse decode ACTIVE (budget={cfg.budget} "
                  f"n_sink={cfg.n_sink})", flush=True)
        return output

    # ------------------------------------------------------------------ #
    def _forward_batchsplit(self, layer, query, key, value, kv_cache, m,
                            output, cfg, output_scale, output_block_scale):
        """Mixed (prefill-chunk + decode) step: dense for the prefill rows,
        KVzip for the decode rows.  Mechanism ported from
        src/quest/backend/attn.py::_forward_batchsplit (itself from src/lse),
        NOT reinvented.

        stock FA runs over the WHOLE batch first -- exactly right for the prefill
        rows -- and the decode rows are then recomputed on a compacted sub-batch
        through the SAME kvzip_sparse_decode the pure-decode path calls and
        written over their slots.  Overwriting is what keeps this bit-identical
        to max_num_seqs == 1: the sub-batch sees identical q / block_table /
        seq_lens, so the kept-set gather is the same function of the same inputs.

        KVzip-specific: the sub-batch may contain AT MOST ONE decode row, because
        kept_store binds one record at a time and nothing here can tell two rows
        apart (see the module docstring).  More than one is a hard error.
        """
        assert not torch.cuda.is_current_stream_capturing(), \
            "kvzip: batch-split forward under CUDA-graph capture"
        super().forward(layer, query, key, value, kv_cache, m, output,
                        output_scale=output_scale,
                        output_block_scale=output_block_scale)
        n_req = m.seq_lens.shape[0]
        qsl = m.query_start_loc[:n_req + 1].cpu()
        sl = m.seq_lens[:n_req].cpu().tolist()
        ql = (qsl[1:n_req + 1] - qsl[:n_req]).tolist()
        q0s = qsl[:n_req].tolist()
        dec_rows = [r for r in range(n_req) if ql[r] == 1 and sl[r] > 0]
        if not dec_rows:
            return output
        assert len(dec_rows) == 1, (
            f"kvzip: {len(dec_rows)} decode rows in one step, but kept_store "
            f"binds ONE record at a time and this backend cannot map a batch row "
            f"back to its record -- serving them all from the active kept-set "
            f"would be silent cross-record corruption. Run with max_num_seqs=1 "
            f"(runner_common.configure_env already forces it).")
        dev = query.device
        H = self.num_heads
        nt = m.num_actual_tokens
        q3 = query[:nt] if query.dim() == 3 else query[:nt].view(nt, H, -1)
        out3 = output[:nt] if output.dim() == 3 else output[:nt].view(nt, H, -1)
        # step-constant index tensors, cached on the metadata so the L layers of
        # one step do not each pay a blocking H2D.
        _bs = getattr(m, "_kvzip_bs_idx", None)
        if _bs is None:
            _bs = {"rows": torch.tensor(dec_rows, dtype=torch.long, device=dev),
                   "tok": torch.tensor([q0s[r] for r in dec_rows],
                                       dtype=torch.long, device=dev)}
            m._kvzip_bs_idx = _bs
        rows_dev, tok_dev = _bs["rows"], _bs["tok"]
        q_dec = q3.index_select(0, tok_dev)
        out_dec = torch.empty_like(q_dec)
        kvzip_sparse_decode(q_dec, kv_cache,
                            m.block_table.index_select(0, rows_dev),
                            m.seq_lens.index_select(0, rows_dev),
                            out_dec, self.scale, self._layer_idx)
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
            print(f"[kvzip] sparse decode ACTIVE via BATCH-SPLIT "
                  f"(n_dec={len(dec_rows)}/{n_req} budget={cfg.budget} "
                  f"n_sink={cfg.n_sink})", flush=True)
        return output
