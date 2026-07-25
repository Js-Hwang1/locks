"""HARD-KV sparse decode over the vLLM paged KV cache (faithful selection port).

Per (layer, sequence) we keep a FROZEN head-adaptive Top-p keep-set that is
recomputed every `steps` decode steps (steps_between_cache_compressions), exactly
as HARD-KV re-runs its compressor every 128 steps
(baselines/HARDInfer/.../eval/condense.py, steps_between_cache_compressions=128).
Between refreshes the keep-set is fixed and every newly generated token stays
DENSE (HARD-KV appends generated tokens to the cache and only compresses them at
the next compression), so the attended set each step is

    keep_set(kv-head)  U  [last_refresh_len, S)   (+ sink/window, kept at refresh)

At a refresh we mean-pool NOTHING: we score ALL cached keys with the last
`obs_window` DECODE queries (per GQA-group head, MAX over the group) exactly like
utils.compute_attention_scores, then run hardkv_select (src/hardkv/select.py:
top-p U budget-floor U sink U window, capped at upper_budget). Prefill stays
dense (TTFT parity); short sequences (S < dense_floor) also stay dense, matching
the compressor's `if kv_cache_len < budget: return uncompressed` no-op.

OBSERVATION-WINDOW NOTE: HARD-KV's home turf is reasoning (short prompt, long
generation), where the observation window is the last W DECODE queries -- which
this path buffers exactly. On long-PROMPT retrieval the reference window would be
the last W PROMPT queries (computed at prefill); our sparse path only sees decode
queries, so the first refresh scores with whatever decode queries have
accumulated (>=1). This is faithful for reasoning and a documented approximation
for retrieval; the achieved reads are logged either way.

State keyed by the sequence's first two physical blocks (mirrors src/pariskv /
src/snapkv). Achieved attended tokens/kv-head + dense-step fraction accumulate at
layer 0 and are read by runner_common.base_manifest.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch

from .config import HardkvConfig
from .select import hardkv_select, fit_temperature

try:
    from sparse_kernels.qh_decode import sparse_qh_token_decode_batched
    _HAS_KERNEL = True
except Exception:                       # noqa: BLE001 (CPU tests / no triton)
    _HAS_KERNEL = False


# --------------------------------------------------------------------------- #
# Achieved-budget accounting (read by runner_common.base_manifest)             #
# --------------------------------------------------------------------------- #
_WL = {"attended_sparse": 0, "selected_sum": 0, "n_sparse": 0, "n_dense": 0,
       "n_refresh": 0}


def reset_workload() -> None:
    for k in _WL:
        _WL[k] = 0


def get_workload() -> Optional[dict]:
    n = _WL["n_sparse"] + _WL["n_dense"]
    if n == 0:
        return None
    return {
        "attended_per_head_mean": round(_WL["attended_sparse"] / max(1, _WL["n_sparse"]), 2),
        "selected_per_head_mean": round(_WL["selected_sum"] / max(1, _WL["n_sparse"]), 2),
        "dense_step_frac": round(_WL["n_dense"] / n, 5),
        "refreshes": _WL["n_refresh"],
        "decode_steps": n,
        "_note": "attended_per_head_mean = frozen keep-set U dense tail since last "
                 "refresh (+sink/window); dense steps attend the full cache "
                 "(dense_step_frac). Adaptive Top-p: achieved varies per head/step.",
    }


# --------------------------------------------------------------------------- #
# Per-(layer, sequence) HARD-KV state                                          #
# --------------------------------------------------------------------------- #
class SeqState:
    __slots__ = ("fb1", "prompt_len", "refresh_len", "sel_abs", "sel_valid",
                 "qbuf", "temp")

    def __init__(self, fb1: int):
        self.fb1 = fb1
        self.prompt_len: Optional[int] = None
        self.refresh_len: int = 0          # keep-set was chosen over [0, refresh_len)
        self.sel_abs = None                # [n_kv, ksel] int64 selected positions
        self.sel_valid = None              # [n_kv] per-head valid selected count
        self.qbuf = None                   # rolling [n_kv, G, W, d] decode queries
        self.temp = None                   # [n_kv] snapkv temperature (per seq)


def _gather_keys(key_cache: torch.Tensor, blocks: torch.Tensor, a: int, b: int,
                 block_size: int) -> torch.Tensor:
    """Read logical positions [a, b) from the paged cache -> [n_kv, b-a, d]."""
    pos = torch.arange(a, b, device=key_cache.device)
    blk = blocks[pos // block_size]
    off = pos % block_size
    return key_cache[blk, off].permute(1, 0, 2).contiguous()   # (n_kv, L, d)


@torch.no_grad()
def hardkv_sparse_decode(state: Dict[int, SeqState], query: torch.Tensor,
                         kv_cache: torch.Tensor, m, output: torch.Tensor,
                         scale: float, cfg: HardkvConfig, layer_idx: int) -> None:
    key_cache, value_cache = kv_cache.unbind(1)            # (nb, block, n_kv, d)
    nb, block_size, n_kv, d = key_cache.shape
    R = m.seq_lens.shape[0]
    n_qh = query.shape[1]
    groups = n_qh // n_kv
    dev = query.device
    block_table = m.block_table
    seq_list = m.seq_lens[:R].tolist()

    sink = cfg.sink_size
    window = cfg.window_size
    W = cfg.obs_window
    dense_floor = cfg.dense_floor

    tok_rows = []            # per row: (n_kv, setlen) int64 absolute token positions
    for r in range(R):
        S = int(seq_list[r])
        blocks = block_table[r].to(torch.long)
        fb0 = int(blocks[0]); fb1 = int(blocks[1]) if blocks.numel() > 1 else -1
        st = state.get(fb0)
        if st is None or st.fb1 != fb1 or (st.prompt_len is not None and st.prompt_len >= S):
            st = SeqState(fb1)
            st.prompt_len = S - 1                          # first pure-decode step
            state[fb0] = st

        # mean-pool the group query to [n_kv, G, d]; roll into the obs-window buffer.
        q_g = query[r].view(n_kv, groups, d).unsqueeze(2)  # [n_kv, G, 1, d]
        if st.qbuf is None:
            st.qbuf = q_g.clone()
        else:
            st.qbuf = torch.cat([st.qbuf, q_g], dim=2)[:, :, -W:, :]

        # dense fallback: short cache -> attend everything (compressor no-op).
        if S < dense_floor:
            tok_rows.append(torch.arange(S, device=dev, dtype=torch.long)
                            .unsqueeze(0).expand(n_kv, S))
            if layer_idx == 0:
                _WL["n_dense"] += 1
            continue

        # refresh the keep-set every `steps` decode steps (or on first sparse step).
        need_refresh = (st.sel_abs is None) or (S - st.refresh_len >= cfg.steps)
        if need_refresh:
            keys = _gather_keys(key_cache, blocks, 0, S, block_size)   # [n_kv, S, d]
            temp = None
            if cfg.metric == "snapkv":
                if st.temp is None:                        # fit once per seq (their cache)
                    st.temp = fit_temperature(st.qbuf, keys, p_attn=cfg.p_attn,
                                              kernel_size=cfg.kernel_size)
                temp = st.temp
            keep = hardkv_select(st.qbuf, keys, layer_budget=cfg.floor,
                                 upper_budget=cfg.cap, p_attn=cfg.p_attn,
                                 sink_size=sink, window_size=window,
                                 metric=cfg.metric, kernel_size=cfg.kernel_size,
                                 temperature=temp)          # [n_kv, S] bool
            # store selected positions per kv-head, padded with -1 to a rectangle.
            counts = keep.sum(-1)
            kmax = int(counts.max().item())
            order = torch.argsort(keep.int(), dim=-1, descending=True, stable=True)
            st.sel_abs = order[:, :kmax].to(torch.long)     # [n_kv, kmax] (padded tail invalid)
            st.sel_valid = counts                           # per-head valid count
            st.refresh_len = S
            if layer_idx == 0:
                _WL["n_refresh"] += 1

        # attended set = frozen keep-set U dense tail [refresh_len, S).
        rows = []
        tail = torch.arange(st.refresh_len, S, device=dev, dtype=torch.long)
        for h in range(n_kv):
            sel_h = st.sel_abs[h, :int(st.sel_valid[h])]
            rows.append(torch.cat([sel_h, tail]))
        setlen = max(int(x.numel()) for x in rows)
        kv_set = torch.zeros(n_kv, setlen, device=dev, dtype=torch.long)
        for h, rr in enumerate(rows):
            kv_set[h, :rr.numel()] = rr
        tok_rows.append((kv_set, torch.tensor([rr.numel() for rr in rows],
                                              device=dev, dtype=torch.long)))
        if layer_idx == 0:
            _WL["n_sparse"] += 1
            _WL["attended_sparse"] += setlen
            _WL["selected_sum"] += int(st.sel_valid.float().mean().item())

    # --- batch all rows into one token-kernel launch ---
    def _rowlen(x):
        return x.shape[1] if isinstance(x, torch.Tensor) else x[0].shape[1]
    cap = max(_rowlen(t) for t in tok_rows)
    tok = torch.zeros(R, n_qh, cap, device=dev, dtype=torch.int32)
    cnt = torch.zeros(R, n_qh, device=dev, dtype=torch.int32)
    for r, entry in enumerate(tok_rows):
        if isinstance(entry, torch.Tensor):               # dense row: [n_kv, S]
            kv_set = entry
            counts = torch.full((n_kv,), kv_set.shape[1], device=dev, dtype=torch.long)
        else:
            kv_set, counts = entry
        setlen = kv_set.shape[1]
        qset = kv_set.repeat_interleave(groups, dim=0)    # GQA: kv-head -> q-heads
        tok[r, :, :setlen] = qset.to(torch.int32)
        cnt[r, :] = counts.repeat_interleave(groups).to(torch.int32)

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
