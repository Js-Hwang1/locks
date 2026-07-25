"""coprobe -- TEMPORARY read-only step-SHAPE probe (CO-lane coverage, 2026-07-22).

Loaded ONLY by the node-local /tmp/kvcomp_vllm24/sitecustomize.py shim, which
is itself inert unless LOCKS_PROBE_STEPSHAPE=1.

WHY IT EXISTS.  The engine already prints

    "[locks] ROPE-ABSORBING lane INACTIVE for X/Y sparse decode rows"

but X lumps together the TWO reasons a decode row lands in an nt>1 step:

  MIXED -- the row rode along with another sequence's chunked-prefill chunk
           (an artifact of chunked-prefill SCHEDULING), versus
  MULTI -- several sequences were simply decoding together in one step
           (the fundamental serving case, which cannot be designed away).

This wrapper classifies every sparse decode row into SINGLE (nt==1, the
CO/FIX-C lane is live) | MULTI | MIXED using ONLY host-side metadata the
builder has already materialised (m.max_query_len, m.seq_lens.shape,
m.locks_qsl_cpu / m.locks_sl_cpu), i.e. no device sync, no tensor touched, no
behaviour changed.  Counts are per LAYER CALL, the SAME unit as the engine's
own counter, so
        MULTI + MIXED  ==  the engine's X          (instrument gate)
        SINGLE+MULTI+MIXED == the engine's Y
Both identities are printed at exit; if they do not hold the probe is wrong and
its numbers must be discarded.
"""
from __future__ import annotations

import atexit
import json
import os

_S = {
    "patched": False,
    "errors": 0,
    "err_msg": "",
    "rows": {"single": 0, "multi": 0, "mixed": 0},          # per layer call
    "steps": {"single": 0, "multi": 0, "mixed": 0, "prefill_only": 0},
    "step_rows": {"single": 0, "multi": 0, "mixed": 0},     # per step
    "hist_multi_nreq": {},      # pure-decode steps:   decode rows -> steps
    "hist_mixed_ndec": {},      # mixed steps:         decode rows -> steps
    "hist_mixed_npre": {},      # mixed steps:         prefill rows -> steps
    "hist_mixed_pretok": {},    # mixed steps: prefill TOKENS (bucketed) -> steps
    "mixed_pre_rows_continuation": 0,   # prefill rows with prior ctx (a CHUNK)
    "mixed_pre_rows_fresh": 0,          # prefill rows starting at ctx 0
    "prefill_tokens_in_mixed": 0,
    "layer_calls": 0,
}


def _bump(d, k):
    k = str(k)
    d[k] = d.get(k, 0) + 1


def _classify(m):
    """(class, n_dec, n_pre, pre_tok, n_cont) from HOST metadata only."""
    n_req = int(m.seq_lens.shape[0])
    if int(m.max_query_len) == 1:
        return ("single" if n_req == 1 else "multi"), n_req, 0, 0, 0
    qsl = getattr(m, "locks_qsl_cpu", None)
    if qsl is None:
        # builder stashes the host view ONLY when the mixed step carries decode
        # rows, so "no view" == pure prefill step.
        return "prefill_only", 0, n_req, 0, 0
    ql = (qsl[1:n_req + 1] - qsl[:n_req]).tolist()
    sl = getattr(m, "locks_sl_cpu", None)
    sls = sl[:n_req].tolist() if sl is not None else [0] * n_req
    n_dec = sum(1 for q in ql if q == 1)
    n_pre = sum(1 for q in ql if q > 1)
    pre_tok = sum(q for q in ql if q > 1)
    n_cont = sum(1 for r in range(n_req) if ql[r] > 1 and sls[r] - ql[r] > 0)
    if n_dec == 0:
        return "prefill_only", 0, n_pre, pre_tok, n_cont
    return "mixed", n_dec, n_pre, pre_tok, n_cont


def _report():
    r, st = _S["rows"], _S["steps"]
    tot = r["single"] + r["multi"] + r["mixed"]
    print("[probe] ================ STEP-SHAPE / CO-LANE COVERAGE ============",
          flush=True)
    print(f"[probe] layer_calls={_S['layer_calls']} errors={_S['errors']} "
          f"{_S['err_msg']}", flush=True)
    print(f"[probe] DECODE ROWS (layer-summed = engine units) total={tot}",
          flush=True)
    for k in ("single", "multi", "mixed"):
        pct = (100.0 * r[k] / tot) if tot else 0.0
        print(f"[probe]   {k:<7} {r[k]:>10}  {pct:6.2f}%", flush=True)
    print(f"[probe] GATE: engine stock_proj must equal multi+mixed = "
          f"{r['multi'] + r['mixed']} ; engine sparse total must equal {tot}",
          flush=True)
    print(f"[probe] STEPS single={st['single']} multi={st['multi']} "
          f"mixed={st['mixed']} prefill_only={st['prefill_only']}", flush=True)
    print(f"[probe] STEP-UNIT decode rows {_S['step_rows']}", flush=True)
    print(f"[probe] hist pure-decode rows/step : {_S['hist_multi_nreq']}",
          flush=True)
    print(f"[probe] hist mixed decode rows/step: {_S['hist_mixed_ndec']}",
          flush=True)
    print(f"[probe] hist mixed prefill rows/step: {_S['hist_mixed_npre']}",
          flush=True)
    print(f"[probe] hist mixed prefill tokens/step: {_S['hist_mixed_pretok']}",
          flush=True)
    print(f"[probe] mixed prefill rows: continuation(chunk)="
          f"{_S['mixed_pre_rows_continuation']} fresh="
          f"{_S['mixed_pre_rows_fresh']} tokens={_S['prefill_tokens_in_mixed']}",
          flush=True)
    out = os.environ.get("LOCKS_PROBE_OUT")
    if out:
        try:
            with open(out, "w") as fh:
                json.dump(_S, fh, indent=1)
            print(f"[probe] wrote {out}", flush=True)
        except Exception as e:                                  # noqa: BLE001
            print(f"[probe] WRITE FAIL {e}", flush=True)


def install(mod=None):
    """Wrap LocksAttentionImpl.forward with a counting shim (no behaviour)."""
    if _S["patched"]:
        return
    _S["patched"] = True
    if mod is None:
        import locks.backend.attn as mod                        # noqa: PLC0415
    impl = mod.LocksAttentionImpl
    orig = impl.forward

    def forward(self, layer, query, key, value, kv_cache, attn_metadata,
                output=None, output_scale=None, output_block_scale=None):
        try:
            m = attn_metadata
            if (m is not None and output is not None and kv_cache.numel() != 0
                    and getattr(m, "locks", None) is not None):
                cls = getattr(m, "_probe_cls", None)
                if cls is None:
                    cls, n_dec, n_pre, pre_tok, n_cont = _classify(m)
                    m._probe_cls = cls
                    m._probe_ndec = n_dec
                    _S["steps"][cls] += 1
                    if cls in _S["step_rows"]:
                        _S["step_rows"][cls] += n_dec
                    if cls == "multi":
                        _bump(_S["hist_multi_nreq"], n_dec)
                    elif cls == "mixed":
                        _bump(_S["hist_mixed_ndec"], n_dec)
                        _bump(_S["hist_mixed_npre"], n_pre)
                        _bump(_S["hist_mixed_pretok"],
                              1 << int(pre_tok).bit_length())
                        _S["prefill_tokens_in_mixed"] += int(pre_tok)
                        _S["mixed_pre_rows_continuation"] += int(n_cont)
                        _S["mixed_pre_rows_fresh"] += int(n_pre - n_cont)
                else:
                    n_dec = m._probe_ndec
                if cls in _S["rows"]:
                    _S["rows"][cls] += n_dec
                _S["layer_calls"] += 1
        except Exception as e:                                  # noqa: BLE001
            _S["errors"] += 1
            if not _S["err_msg"]:
                _S["err_msg"] = f"{type(e).__name__}: {e}"
        return orig(self, layer, query, key, value, kv_cache, attn_metadata,
                    output, output_scale=output_scale,
                    output_block_scale=output_block_scale)

    impl.forward = forward
    atexit.register(_report)
    print("[probe] step-shape probe INSTALLED on LocksAttentionImpl.forward",
          flush=True)
