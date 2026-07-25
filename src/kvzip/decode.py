"""KVzip sparse decode over the vLLM paged KV cache using a PRECOMPUTED kept-set.

The kept-set is produced by the torch reconstruction scorer (src/kvzip/reference.py,
stage 1) followed by GLOBAL top-k eviction across all (layer, kv-head, position)
pairs -- faithful to the official KVzip `--level pair` threshold (KVScore._threshold
flattens the score over layers AND heads) -- so each (layer, kv-head) keeps a
VARIABLE number of context positions (retrieval heads keep more) while the MEAN is
exactly the nominal budget B.  The runner (src/kvzip/kept_store) makes it active.
This stage only DECODES: per query head, attend to its kv-head's kept context
positions + the query tail [ctx_len:S) (question + all generated tokens).

Active format (ragged): {"kept": {layer_idx: [LongTensor per kv-head]}, "ctx_len": int}.

NO FALLBACKS (repo rule: a kernel asserts its precondition or does not exist).
This function used to serve full attention when no kept-set was active or when
ctx_len >= S, which is a FullKV result wearing the kvzip tag and is invisible to
every counter.  Those conditions are now:
  * no kept-set active            -> gated OUT in backend/attn.py as the itemized
                                     `no_kept_set` dense fallback, so it lands in
                                     the activation block and fails the run gate;
  * more than one decode row      -> hard assert (one global kept-set cannot be
                                     bound to two records);
  * ctx_len not in [1, S)         -> hard assert (the active kept-set does not
                                     belong to this row).

BUDGET ACCOUNTING (``get_workload``).  KVzip's nominal budget B counts CONTEXT
tokens per (layer, KV-head).  The decode additionally reads the tail
[ctx_len, S) -- the question tokens plus every token generated so far -- because
the method keeps the query and the generated turn intact (official KVzip
`_get_valid` right-pads the retain mask with ones).  That tail is real KV traffic
and is NOT part of B, so achieved reads per (layer, KV-head) = kept_ctx + tail
and OVERSHOOT nominal by (S - ctx_len).  The counters below make the overshoot a
measured number in the manifest instead of a footnote.
"""
from __future__ import annotations

import torch

from . import kept_store

try:                                    # fused Triton token attention (GPU)
    from sparse_kernels.qh_decode import sparse_qh_token_decode_batched
    _HAS_KERNEL = True
except Exception:                       # noqa: BLE001 (CPU tests / no triton)
    _HAS_KERNEL = False


# ---------------------------------------------------------------------------- #
# ACHIEVED-BUDGET ACCOUNTING. Summed over (decode row, kv-head, layer) so the
# manifest can STATE achieved-vs-nominal instead of assuming it. Python ints.
# ---------------------------------------------------------------------------- #
_WL = {"units": 0, "ctx_kept": 0, "tail": 0}


def get_workload():
    """{units, reads_per_kv_head_mean, ctx_kept_per_kv_head_mean,
    tail_per_kv_head_mean}. `units` = (decode row, kv-head, layer) triples.
    reads_per_kv_head_mean is the ACHIEVED axis; ctx_kept_per_kv_head_mean is
    the quantity that should equal the nominal budget B."""
    u = _WL["units"]
    if u == 0:
        return None
    return {"units": u,
            "reads_per_kv_head_mean": round((_WL["ctx_kept"] + _WL["tail"]) / u, 3),
            "ctx_kept_per_kv_head_mean": round(_WL["ctx_kept"] / u, 3),
            "tail_per_kv_head_mean": round(_WL["tail"] / u, 3)}


def reset_workload() -> None:
    _WL["units"] = 0
    _WL["ctx_kept"] = 0
    _WL["tail"] = 0


def _gather_qh(cache: torch.Tensor, blocks: torch.Tensor, pos: torch.Tensor,
               kv_of_h: torch.Tensor, block_size: int) -> torch.Tensor:
    """cache (nb, block, n_kv, d); pos (n_qh, L) logical -> (n_qh, L, d)."""
    blk = blocks[pos // block_size]
    off = pos % block_size
    h = kv_of_h.view(-1, 1)
    return cache[blk, off, h]


@torch.no_grad()
def kvzip_sparse_decode(query: torch.Tensor, kv_cache: torch.Tensor,
                        block_table: torch.Tensor, seq_lens: torch.Tensor,
                        output: torch.Tensor, scale: float,
                        layer_idx: int) -> None:
    active = kept_store.get_active()
    assert active is not None, (
        "kvzip: sparse decode called with NO kept-set active. The caller must "
        "gate this out (backend/attn.py gate `no_kept_set`) -- decoding here "
        "would silently serve FullKV under the kvzip tag.")
    key_cache, value_cache = kv_cache.unbind(1)          # (nb, block, n_kv, d)
    nb, block_size, n_kv, d = key_cache.shape
    R = seq_lens.shape[0]
    assert R == 1, (
        f"kvzip: {R} rows in a sparse decode, but kept_store binds ONE record at "
        f"a time and this backend cannot map a batch row back to its record. "
        f"Serving row>0 from the active kept-set is cross-record corruption. "
        f"Run with max_num_seqs=1.")
    n_qh = query.shape[1]
    groups = n_qh // n_kv
    dev = query.device
    kv_of_h = (torch.arange(n_qh, device=dev) // groups).tolist()
    seq_list = seq_lens[:R].tolist()

    kept_ctx = active["kept"].get(int(layer_idx))        # list[nKV] OR None
    ctx_len = int(active["ctx_len"])
    assert kept_ctx is not None, (
        f"kvzip: layer {layer_idx} has no kept-set in the active record "
        f"(layers present: {sorted(active['kept'])[:4]}...). A layer the scorer "
        f"skipped must be listed in KVCOMP_KVZIP_DENSE_LAYERS so it is gated to "
        f"stock FA, not decoded against a missing selection.")

    # --- build per-row, per-q-head kept token lists (ragged) --- #
    kept_rows = []                                       # per row: list of n_qh
    for r in range(R):
        S = seq_list[r]
        assert 0 < ctx_len < S, (
            f"kvzip: active kept-set has ctx_len={ctx_len} but this row has "
            f"seq_len={S}. The kept-set does not belong to this record (the "
            f"runner must call kept_store.set_active for THIS record before "
            f"generate, and clear_active after).")
        tail = torch.arange(ctx_len, S, device=dev)
        per_kv = []
        for kv in range(n_kv):
            kc = kept_ctx[kv].to(dev).long()
            assert int(kc.numel()) == 0 or int(kc.max()) < ctx_len, (
                "kvzip: kept index >= ctx_len -- the kept-set was built against "
                "a different context frame than the prompt being decoded.")
            per_kv.append(torch.cat([kc, tail]))
            _WL["units"] += 1
            _WL["ctx_kept"] += int(kc.numel())
            _WL["tail"] += int(tail.numel())
        kept_rows.append([per_kv[kv_of_h[h]] for h in range(n_qh)])

    if _HAS_KERNEL and query.is_cuda:
        cap = max(t.numel() for row in kept_rows for t in row)
        tok = torch.zeros(R, n_qh, cap, device=dev, dtype=torch.int32)
        cnt = torch.zeros(R, n_qh, device=dev, dtype=torch.int32)
        for r, row in enumerate(kept_rows):
            for h, t in enumerate(row):
                tok[r, h, :t.numel()] = t.to(torch.int32)
                cnt[r, h] = t.numel()
        sparse_qh_token_decode_batched(query[:R, :n_qh].contiguous(), key_cache,
                                       value_cache, block_table[:R].to(torch.int32),
                                       tok, cnt, scale, output[:R, :n_qh])
    else:
        kv_of_h_t = torch.tensor(kv_of_h, device=dev)
        for r in range(R):
            blocks = block_table[r].to(torch.long)
            row = kept_rows[r]
            for h, t in enumerate(row):
                Kk = _gather_qh(key_cache, blocks, t.unsqueeze(0),
                                kv_of_h_t[h:h + 1], block_size).float()[0]   # (L, d)
                Vk = _gather_qh(value_cache, blocks, t.unsqueeze(0),
                                kv_of_h_t[h:h + 1], block_size).float()[0]
                logits = torch.einsum("d,ld->l", query[r, h].float(), Kk) * scale
                probs = torch.softmax(logits, dim=-1)
                output[r, h].copy_(torch.einsum("l,ld->d", probs, Vk).to(output.dtype))
