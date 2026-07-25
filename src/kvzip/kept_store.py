"""Global ACTIVE KVzip kept-set for the vLLM decode.

KVzip scores query-agnostically via context reconstruction (stage 1, the torch
scorer src/kvzip/reference.py) -> top-B context positions per (layer, kv-head).
Those kept-sets are saved to disk per RULER record. Stage 2 runs vLLM with
max_num_seqs=1 (one record active), and the runner sets THIS record's kept-set
active before each generate; KVzipAttentionImpl reads it per layer during decode.

WHY max_num_seqs == 1 IS A HARD CONSTRAINT, AND WHAT WOULD LIFT IT
------------------------------------------------------------------
This module holds ONE (kept, ctx_len) pair.  Serving a two-row decode batch from
it gives row 1 row 0's selection at row 0's context frame -- silent cross-record
corruption, which is why src/kvzip/decode.py asserts R == 1 rather than doing its
best.  Making the store per-request needs a row -> record binding, and the two
handles that look available are both wrong:

  * ``block_table[r, 0]`` (what src/shadowkv keys its per-sequence state on) is a
    PHYSICAL block id, and vLLM recycles physical blocks across requests: a short
    sequence can inherit a finished long one's entry, so a `setdefault`-style
    cache on it silently serves the wrong state.
  * prompt/context length is not unique -- RULER records at one length differ by
    a handful of tokens at most, and the decode only sees S = ctx+question+
    generated anyway, from which ctx_len is not recoverable.

The binding that WOULD work, and is the recommended implementation when this is
approved: vLLM V1's ``GPUModelRunner.input_batch.req_ids`` is a list aligned with
the attention-metadata row index (verified present on vllm 0.24.0).  Patch
``GPUModelRunner.execute_model`` in backend/register.py to publish
``input_batch.req_ids[:num_reqs]`` into a module global before the forward, have
the runner register kept-sets keyed by the vLLM request id it submits, and index
this store by ``req_ids[r]`` inside the decode.  That is a real change to how the
runner submits work (it must batch records into one generate() call and learn the
ids), so it is NOT done here -- it is proposed, with the guard rails above in
place so the unsupported configuration crashes instead of lying.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import torch

# {"kept": {layer_idx: [LongTensor per kv-head]}, "ctx_len": int}
# Ragged: GLOBAL top-k eviction gives each (layer, kv-head) a VARIABLE kept count.
_ACTIVE: Optional[dict] = None


def set_active(kept: Dict[int, list], ctx_len: int) -> None:
    global _ACTIVE
    assert int(ctx_len) > 0, f"kvzip: ctx_len must be positive, got {ctx_len}"
    assert kept, "kvzip: empty kept-set (no layers) -- nothing to select with"
    _ACTIVE = {"kept": {int(l): kept[l] for l in kept}, "ctx_len": int(ctx_len)}


def get_active() -> Optional[dict]:
    return _ACTIVE


def clear_active() -> None:
    global _ACTIVE
    _ACTIVE = None


def save_kept(path, kept: Dict[int, list], ctx_len: int, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kept": {int(l): [t.to(torch.int32).cpu() for t in kept[l]] for l in kept},
                "ctx_len": int(ctx_len), "meta": meta}, path)


def load_kept(path):
    d = torch.load(path, map_location="cpu")
    return d["kept"], int(d["ctx_len"]), d.get("meta", {})
