"""ParisKV sparse decode over the vLLM paged KV cache.

Per sequence, per layer, we build the ParisKV retrieval index lazily at the first
pure-decode step by reading the prompt keys from the paged cache (prefill stays
dense, TTFT parity) and encoding the retrieval zone [sink, P-local). Every decode
step we mean-pool the group query to one vector per KV-head, run the faithful
ParisKV selection (src/pariskv/select.py) over the index, and attend
  sink [0,sink) + selected(final_topk) + local+buffer [local_start, S)
through our per-q-head sparse token kernel (sparse_qh_token_decode_batched). The
dynamic update (polar_cache._update_polar_index) re-encodes generated tokens that
leave the local window into the index every update_interval steps (rare for RULER;
a few times for long-generation LongBench tasks). If the sequence is short (S <
max(full_attn, sink+local+2*final_topk)) or the retrieval zone is empty, the step
falls back to DENSE attention over the whole cache -- faithful to
polar_cache.compute's use_full_attention branch; the dense-step fraction is logged.

State keyed by the sequence's first two physical blocks (mirrors src/snapkv). One
index per (layer, sequence); the impl is one-per-layer so the state dict is
per-layer. Achieved attended tokens/kv-head + dense fraction accumulate at
layer 0 and are read by runner_common.base_manifest (like MagicPIG).
"""
from __future__ import annotations

import os
from typing import Dict, Optional

import torch

# One-shot real-K/Q dump for the end-to-end selection-parity audit (off unless
# KVCOMP_PARISKV_DUMP is set; never fires during a normal sweep).
_DUMP_DONE = False

from .config import PariskvConfig
from .encode import Encoder
from .select import select

try:
    from sparse_kernels.qh_decode import sparse_qh_token_decode_batched
    _HAS_KERNEL = True
except Exception:                       # noqa: BLE001 (CPU tests / no triton)
    _HAS_KERNEL = False


# --------------------------------------------------------------------------- #
# Achieved-budget accounting (read by runner_common.base_manifest)             #
# --------------------------------------------------------------------------- #
_WL = {"attended_sparse": 0, "n_sparse": 0, "n_dense": 0, "topk_sum": 0}


def reset_workload() -> None:
    for k in _WL:
        _WL[k] = 0


def get_workload() -> Optional[dict]:
    n = _WL["n_sparse"] + _WL["n_dense"]
    if n == 0:
        return None
    return {
        "attended_per_head_mean": round(_WL["attended_sparse"] / max(1, _WL["n_sparse"]), 2),
        "selected_per_head_mean": round(_WL["topk_sum"] / max(1, _WL["n_sparse"]), 2),
        "dense_step_frac": round(_WL["n_dense"] / n, 5),
        "decode_steps": n,
        "_note": "attended_per_head_mean = sink+local+buffer+selected over SPARSE "
                 "steps; dense steps attend the full cache (counted in dense_step_frac).",
    }


# --------------------------------------------------------------------------- #
# Per-(layer, sequence) retrieval index                                        #
# --------------------------------------------------------------------------- #
class SeqIndex:
    __slots__ = ("fb1", "prompt_len", "encoded_end", "codebook", "weight",
                 "code4", "counts")

    def __init__(self, fb1: int):
        self.fb1 = fb1
        self.prompt_len: Optional[int] = None
        self.encoded_end: int = 0          # retrieval index covers [sink, encoded_end)
        self.codebook = None               # [n_kv, B, L] uint8
        self.weight = None                 # [n_kv, B, L] bf16
        self.code4 = None                  # [n_kv, B, L, m//2] uint8
        self.counts = None                 # [n_kv, B, 256] int32


def _gather_keys(key_cache: torch.Tensor, blocks: torch.Tensor, a: int, b: int,
                 block_size: int) -> torch.Tensor:
    """Read logical positions [a, b) from the paged cache -> [n_kv, b-a, d]."""
    pos = torch.arange(a, b, device=key_cache.device)
    blk = blocks[pos // block_size]
    off = pos % block_size
    return key_cache[blk, off].permute(1, 0, 2).contiguous()   # (n_kv, L, d)


@torch.no_grad()
def _ensure_index(st: SeqIndex, enc: Encoder, key_cache: torch.Tensor,
                  blocks: torch.Tensor, block_size: int, sink: int,
                  desired_end: int) -> None:
    """Grow the retrieval index so it covers [sink, desired_end): encode the new
    tokens [encoded_end, desired_end) (first build starts at encoded_end==sink)."""
    start = max(sink, st.encoded_end)
    if desired_end <= start:
        return
    keys = _gather_keys(key_cache, blocks, start, desired_end, block_size)
    cb, w, c4, cnt = enc.encode_keys(keys)
    if st.codebook is None:
        st.codebook, st.weight, st.code4, st.counts = cb, w, c4, cnt
    else:
        st.codebook = torch.cat([st.codebook, cb], dim=2)
        st.weight = torch.cat([st.weight, w], dim=2)
        st.code4 = torch.cat([st.code4, c4], dim=2)
        st.counts = st.counts + cnt
    st.encoded_end = desired_end


@torch.no_grad()
def pariskv_sparse_decode(state: Dict[int, SeqIndex], enc: Encoder,
                          query: torch.Tensor, kv_cache: torch.Tensor, m,
                          output: torch.Tensor, scale: float,
                          cfg: PariskvConfig, layer_idx: int) -> None:
    key_cache, value_cache = kv_cache.unbind(1)            # (nb, block, n_kv, d)
    nb, block_size, n_kv, d = key_cache.shape
    R = m.seq_lens.shape[0]
    n_qh = query.shape[1]
    groups = n_qh // n_kv
    dev = query.device
    block_table = m.block_table
    seq_list = m.seq_lens[:R].tolist()

    sink = cfg.sink_size
    local = cfg.local_size
    interval = cfg.update_interval
    final_topk = cfg.topk
    dense_threshold = max(cfg.full_attn_threshold, sink + local + 2 * final_topk)

    tok_rows = []            # per row: (n_kv, setlen) int64 absolute token positions
    for r in range(R):
        S = int(seq_list[r])
        blocks = block_table[r].to(torch.long)
        fb0 = int(blocks[0]); fb1 = int(blocks[1]) if blocks.numel() > 1 else -1
        st = state.get(fb0)
        if st is None or st.fb1 != fb1 or (st.prompt_len is not None and st.prompt_len >= S):
            st = SeqIndex(fb1)
            st.prompt_len = S - 1                          # first pure-decode: current tok generated
            st.encoded_end = sink
            state[fb0] = st
        P = st.prompt_len
        g = S - P
        k = g // interval
        local_start = min(max(sink, P + k * interval - local), S)

        # dense fallback (polar_cache.compute use_full_attention): short sequence
        # or empty retrieval zone -> attend the whole cache. Decided BEFORE building
        # any sparse tensors so tiny/padding rows never build an index or arange.
        use_dense = S < dense_threshold
        L = 0
        if not use_dense:
            _ensure_index(st, enc, key_cache, blocks, block_size, sink, local_start)
            L = st.encoded_end - sink                      # retrieval zone length
            if L <= 0:
                use_dense = True
        if use_dense:
            allpos = torch.arange(S, device=dev, dtype=torch.long)
            tok_rows.append(allpos.unsqueeze(0).expand(n_kv, S))
            if layer_idx == 0:
                _WL["n_dense"] += 1
            continue

        sink_pos = torch.arange(0, min(sink, S), device=dev, dtype=torch.long)
        local_pos = torch.arange(local_start, S, device=dev, dtype=torch.long)

        # --- mean-pool the group query, encode, select (per kv-head) ---
        q_avg = query[r].view(n_kv, groups, d).mean(dim=1)             # [n_kv, d]

        # one-shot real-K/Q dump for the e2e selection-parity audit (env-guarded)
        global _DUMP_DONE
        _dp = os.environ.get("KVCOMP_PARISKV_DUMP")
        if _dp and not _DUMP_DONE and r == 0 and \
                layer_idx == int(os.environ.get("KVCOMP_PARISKV_DUMP_LAYER", "16")):
            keys_raw = _gather_keys(key_cache, blocks, sink, st.encoded_end, block_size)
            torch.save({"keys": keys_raw.detach().cpu(), "q_avg": q_avg.detach().cpu(),
                        "sink": sink, "final_topk": final_topk, "layer": layer_idx,
                        "L": int(st.encoded_end - sink), "S": int(S)}, _dp)
            _DUMP_DONE = True
            print(f"[pariskv] DUMPED real K/Q layer={layer_idx} L={st.encoded_end-sink} "
                  f"-> {_dp}", flush=True)

        q_blocks, q_norm = enc.encode_query(q_avg)
        sel = select(q_blocks, q_norm, enc.v_omega, st.codebook, st.weight,
                     st.code4, st.counts, enc.centers, final_topk)     # [n_kv, k] in [0,L)
        sel_abs = sel + sink                                           # absolute positions
        ksel = sel_abs.shape[1]

        sink_e = sink_pos.unsqueeze(0).expand(n_kv, sink_pos.shape[0])
        local_e = local_pos.unsqueeze(0).expand(n_kv, local_pos.shape[0])
        kv_set = torch.cat([sink_e, sel_abs, local_e], dim=1)         # [n_kv, setlen]
        tok_rows.append(kv_set)
        if layer_idx == 0:
            _WL["n_sparse"] += 1
            _WL["attended_sparse"] += kv_set.shape[1]
            _WL["topk_sum"] += ksel

    # --- batch all rows into one token-kernel launch ---
    cap = max(t.shape[1] for t in tok_rows)
    tok = torch.zeros(R, n_qh, cap, device=dev, dtype=torch.int32)
    cnt = torch.zeros(R, n_qh, device=dev, dtype=torch.int32)
    for r, kv_set in enumerate(tok_rows):
        setlen = kv_set.shape[1]
        # expand kv-head sets to q-heads (each group of `groups` q-heads shares its
        # kv-head's set); GQA q-head h -> kv-head h//groups.
        qset = kv_set.repeat_interleave(groups, dim=0)                # [n_qh, setlen]
        tok[r, :, :setlen] = qset.to(torch.int32)
        cnt[r, :] = setlen

    if _HAS_KERNEL and query.is_cuda:
        sparse_qh_token_decode_batched(
            query[:R, :n_qh].contiguous(), key_cache, value_cache,
            block_table[:R].to(torch.int32), tok, cnt, scale, output[:R, :n_qh])
    else:
        _eager_token_decode(query, key_cache, value_cache, block_table, tok, cnt,
                            scale, output, R, n_qh, n_kv, block_size)

    active = {int(block_table[r, 0]) for r in range(R)}
    for kk in [kk for kk in state if kk not in active]:
        del state[kk]


def _eager_token_decode(query, key_cache, value_cache, block_table, tok, cnt,
                        scale, output, R, n_qh, n_kv, block_size):
    """CPU / no-triton reference (parity tests only)."""
    groups = n_qh // n_kv
    for r in range(R):
        blocks = block_table[r].to(torch.long)
        for h in range(n_qh):
            kv = h // groups
            L = int(cnt[r, h])
            pos = tok[r, h, :L].to(torch.long)
            blk = blocks[pos // block_size]
            off = pos % block_size
            Kk = key_cache[blk, off, kv].float()
            Vk = value_cache[blk, off, kv].float()
            logits = (query[r, h].float() * Kk).sum(-1) * scale
            probs = torch.softmax(logits, dim=-1)
            output[r, h].copy_((probs.unsqueeze(-1) * Vk).sum(0).to(output.dtype))
