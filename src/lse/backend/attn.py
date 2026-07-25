"""LSEAttentionImpl -- FlashAttentionImpl + exact log-sum-exp page selection.

Only a plain pure single-token decode on a non-dense causal decoder layer runs the
exact-LSE path; everything else inherits stock FlashAttention. Stateless: each
decode step recomputes the exact q.k logits and per-page LSE from the resident KV
cache (no envelope / summary), so there is nothing to cache or seed. Mirrors
src/quest's contract. See ours_doc/LSE_SPEC.md.

BATCH-SPLIT (2026-07-22): ``max_query_len != 1`` is a step-TYPE split only for
PURE prefill. Under vLLM V1 chunked prefill with max_num_seqs > 1 a genuine
DECODE row is co-scheduled with another sequence's prefill chunk, max_query_len
becomes the chunk size, and bailing the whole step to stock FA served those decode
rows as FullKV under the lse tag -- i.e. the cell silently measures a blend of
exact-LSE and FullKV and looks near-lossless. Ported verbatim in mechanism from
``src/locks/backend/attn.py::_forward_fast_batchsplit`` (proven there): stock FA
over the whole batch (right for the prefill rows), then the decode rows compacted
via ``query_start_loc`` and recomputed through the identical exact-LSE chain, then
scattered back with ``index_copy_``.
"""
from __future__ import annotations

import re

import torch

from vllm.utils.torch_utils import is_quantized_kv_cache
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

from ..config import get_active
from ..decode import _HAS_KERNEL, lse_sparse_decode

_ANNOUNCED = False


def _layer_index(layer) -> int:
    name = getattr(layer, "layer_name", "") or ""
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else (1 << 30)


# ---------------------------------------------------------------------------- #
# SPARSE-ACTIVATION ACCOUNTING (always on; python ints, no device sync on the
# sparse path).  Identical contract / field names to src/locks/backend/attn.py so
# an lse cell is auditable exactly like an locks cell: frac < 1.0 means part of
# the cell was served as FullKV and the score is INFLATED.
#
# Counted over DECODE ROWS (query_len == 1), not steps, so a partially-dense cell
# is quantified rather than merely suspected.  A row is counted once per layer per
# step (the same convention locks uses), so the denominator is rows x layers.
# ---------------------------------------------------------------------------- #
_ACT = {"decode_rows_sparse": 0, "decode_rows_dense": 0, "dense_reasons": {}}


def get_activation():
    """{sparse, dense, frac, dense_reasons} over DECODE ROWS.  frac < 1.0 means
    part of the cell was served as FullKV and the number is INFLATED."""
    s = _ACT["decode_rows_sparse"]
    d = _ACT["decode_rows_dense"]
    if s + d == 0:
        return None
    return {"sparse": s, "dense": d, "frac": s / (s + d),
            "dense_reasons": dict(_ACT["dense_reasons"]),
            "kernel_path": bool(_HAS_KERNEL)}


def _lse_activation_report():
    a = get_activation()
    if a is None:
        return
    ok = a["frac"] >= 1.0
    print(f"[lse] SPARSE ACTIVATION {a['sparse']}/{a['sparse'] + a['dense']} "
          f"decode rows = {100 * a['frac']:.2f}%  "
          f"[{'OK' if ok else 'INVALID -- part of this cell is FullKV'}]",
          flush=True)
    if a["dense_reasons"]:
        print(f"[lse]   decode rows served DENSE by gate: {a['dense_reasons']}",
              flush=True)


__import__("atexit").register(_lse_activation_report)


class LSEAttentionImpl(FlashAttentionImpl):
    _layer_idx: int | None = None

    def forward(self, layer, query, key, value, kv_cache, attn_metadata,
                output=None, output_scale=None, output_block_scale=None):
        m = attn_metadata
        cfg = get_active()
        if self._layer_idx is None:
            self._layer_idx = _layer_index(layer)

        # Delegate everything that is not a plain pure-decode step on a standard
        # causal decoder layer with an unquantized resident cache to stock FA.
        # Named disjuncts (mirrors locks) so a dense decode row is attributable.
        _reasons = (
            ("no_cfg", cfg is None),
            ("no_metadata", m is None),
            ("output_is_None", output is None),
            ("dense_layer", cfg is not None
             and self._layer_idx < cfg.dense_layers),
            ("max_query_len!=1", m is not None and m.max_query_len != 1),
            ("kv_cache_empty", kv_cache.numel() == 0),
            ("use_cascade", bool(getattr(m, "use_cascade", False))),
            ("not_causal", m is not None and m.causal is not True),
            ("attn_type!=DECODER", self.attn_type != AttentionType.DECODER),
            ("sliding_window", self.sliding_window != (-1, -1)),
            ("alibi", self.alibi_slopes is not None),
            ("sinks", self.sinks is not None),
            ("dcp>1", getattr(self, "dcp_world_size", 1) > 1),
            ("quantized_kv", bool(is_quantized_kv_cache(self.kv_cache_dtype))),
        )
        if any(v for _, v in _reasons):
            # BATCH-SPLIT: take it ONLY when `max_query_len != 1` is the SOLE
            # tripped condition; every other disjunct still delegates.
            _only_mql = (
                m is not None and cfg is not None and output is not None
                and kv_cache.numel() != 0 and m.max_query_len != 1
                and all(not v for n, v in _reasons if n != "max_query_len!=1")
                and not torch.cuda.is_current_stream_capturing())
            if _only_mql:
                return self._forward_batchsplit(
                    layer, query, key, value, kv_cache, m, output, cfg,
                    output_scale, output_block_scale)
            # Count DECODE ROWS this delegation sends to stock FA (rows with
            # query_len == 1).  Pure prefill steps contribute 0 and are correctly
            # not counted as a loss.
            if m is not None and kv_cache.numel() != 0 and output is not None:
                qsl = getattr(m, "query_start_loc", None)
                if qsl is not None:
                    n_dec = int((torch.diff(qsl) == 1).sum())
                    if n_dec:
                        _ACT["decode_rows_dense"] += n_dec
                        rk = ",".join(n for n, v in _reasons if v)
                        _ACT["dense_reasons"][rk] = \
                            _ACT["dense_reasons"].get(rk, 0) + n_dec
            return super().forward(layer, query, key, value, kv_cache, m, output,
                                   output_scale=output_scale,
                                   output_block_scale=output_block_scale)

        out3 = (output if output.dim() == 3
                else output.view(output.shape[0], self.num_heads, -1))
        _ACT["decode_rows_sparse"] += m.seq_lens.shape[0]
        lse_sparse_decode(query, kv_cache, m, out3, self.scale, cfg)

        global _ANNOUNCED
        if not _ANNOUNCED:
            _ANNOUNCED = True
            print(f"[lse] exact-LSE decode ACTIVE (budget={cfg.budget} page={cfg.page} "
                  f"sink={cfg.sink_pages} recent={cfg.recent_pages} "
                  f"combine={cfg.combine} dense_layers={cfg.dense_layers} "
                  f"kernel={'triton' if _HAS_KERNEL else 'eager-torch'})", flush=True)
        return output

    # ------------------------------------------------------------------ #
    def _forward_batchsplit(self, layer, query, key, value, kv_cache, m,
                            output, cfg, output_scale, output_block_scale):
        """BATCH-SPLIT forward for mixed (prefill-chunk + decode) steps.

        Mechanism ported from src/locks/backend/attn.py::_forward_fast_batchsplit:

          * the stock-FA pass runs over the WHOLE batch first -- exactly right for
            the prefill rows, which need dense causal attention over their chunk
            plus resident prefix;
          * the decode rows are then recomputed on a compacted sub-batch through
            the SAME ``lse_sparse_decode`` the pure-decode path calls, and written
            over their slots.

        Overwriting is what keeps the two paths bit-identical: the sub-batch sees
        identical q / block_table / seq_lens, so selection and the sparse decode
        are the same functions of the same inputs as at max_num_seqs=1.

        Eager by construction: vLLM full-graph-captures only uniform decode
        buckets, and the caller asserts we are not capturing.
        """
        assert not torch.cuda.is_current_stream_capturing(), \
            "lse: batch-split forward under CUDA-graph capture"
        # 1. dense pass for every row (prefill rows are final after this).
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
        # index tensors are step constants; cache them on the step metadata so the
        # L layers of a step do not each pay a blocking H2D (same trick as locks).
        _bs = getattr(m, "_lse_bs_idx", None)
        if _bs is None:
            _bs = {
                "rows": torch.tensor(dec_rows, dtype=torch.long, device=dev),
                "tok": torch.tensor([q0s[r] for r in dec_rows],
                                    dtype=torch.long, device=dev),
            }
            m._lse_bs_idx = _bs
        rows_dev, tok_dev = _bs["rows"], _bs["tok"]
        n_dec = len(dec_rows)
        q_dec = q3.index_select(0, tok_dev)
        out_dec = torch.empty_like(q_dec)
        sub = _SubMeta(m.block_table.index_select(0, rows_dev),
                       m.seq_lens.index_select(0, rows_dev))
        lse_sparse_decode(q_dec, kv_cache, sub, out_dec, self.scale, cfg)
        out3.index_copy_(0, tok_dev, out_dec.to(out3.dtype))
        _ACT["decode_rows_sparse"] += n_dec

        global _ANNOUNCED
        if not _ANNOUNCED:
            _ANNOUNCED = True
            print(f"[lse] exact-LSE decode ACTIVE via BATCH-SPLIT "
                  f"(n_dec={n_dec}/{n_req} budget={cfg.budget} page={cfg.page} "
                  f"sink={cfg.sink_pages} recent={cfg.recent_pages} "
                  f"combine={cfg.combine} dense_layers={cfg.dense_layers} "
                  f"kernel={'triton' if _HAS_KERNEL else 'eager-torch'})", flush=True)
        return output


class _SubMeta:
    """The two metadata fields ``lse_sparse_decode`` reads, for a compacted
    decode sub-batch.  Deliberately minimal: if the decode ever grows a third
    metadata dependency this raises AttributeError rather than silently
    reading the FULL-batch value."""
    __slots__ = ("block_table", "seq_lens")

    def __init__(self, block_table, seq_lens):
        self.block_table = block_table
        self.seq_lens = seq_lens
