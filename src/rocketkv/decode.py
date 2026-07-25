"""RocketKV two-stage selection over the vLLM paged KV cache.

Stage 1 (SnapKV++, PERMANENT): at the first decode step the prompt is scored
with the seeded observation window, GQA-group-summed, maxpool-63 pooled, and the
top-(prompt_budget - window) past positions + the trailing window are FROZEN per
KV head -- everything else is evicted for good (reference.stage1_snapkvpp).

Stage 2 (HSA, DYNAMIC, every decode step): over the stage-1 survivors plus all
generated tokens (the "compacted" array, in kept-index space exactly as the
official code compacts it), an approximate score is built from a per-chunk key
envelope read on only the k1 largest-|q| head dimensions, and the top-k2 tokens
are attended (reference.stage2_hsa_select).

Faithfulness notes:
  * The per-chunk envelope of the FROZEN part is computed once and cached per
    sequence (this is exactly the auxiliary storage the paper describes, kept
    "in a different layout ... to enable efficient gathering", paper 3.4 step 1);
    only the chunk that straddles the frozen/generated boundary and the
    generated chunks are rebuilt each step. amax(K*sign) per chunk is recovered
    bit-exactly from the cached per-chunk (max, min) as
    where(sign > 0, kmax, -kmin).
  * Selection is PER KV HEAD (the group mean of rocket.py:268), so there is NO
    GQA union tax: attended tokens per KV head == attended per query head == k2.

State keyed by the sequence's first two physical blocks (contract of
src/snapkv/decode.py and src/chunkkv/decode.py).
"""
from __future__ import annotations

from typing import Dict, Optional

import torch

from .config import RocketKVConfig
from .reference import hsa_shape, rocket_params, stage1_snapkvpp, stage2_hsa_select

try:                                    # fused Triton token attention (GPU)
    from sparse_kernels.qh_decode import sparse_qh_token_decode_batched
    _HAS_KERNEL = True
except Exception:                       # noqa: BLE001 (CPU tests / no triton)
    _HAS_KERNEL = False


# --------------------------------------------------------------------------- #
# achieved-workload accounting (same convention as src/chunkkv, src/pariskv)   #
# --------------------------------------------------------------------------- #
_WL = {"attended": 0, "steps": 0, "resident": 0, "aux_equiv": 0.0,
       "n_prompts": 0, "prompt_budget": 0, "chunk_size": 0, "k1": 0, "k2": 0,
       "seq_len": 0, "aux_pair": 0.0, "stage1_skipped_no_window": 0}


def reset_workload() -> None:
    for k in _WL:
        _WL[k] = 0 if isinstance(_WL[k], int) else 0.0


def get_workload() -> Optional[dict]:
    if _WL["steps"] == 0:
        return None
    n = max(1, _WL["n_prompts"])
    steps = _WL["steps"]
    return {
        # stage 3: tokens actually attended per (layer, KV head, step) = k2
        "attended_per_head_mean": round(_WL["attended"] / steps, 2),
        # stage 2: the top-k estimation traffic. TWO conventions, both logged,
        # because they differ by exactly 2x and the difference has already been
        # mis-read once:
        #   *_pair  = the PAPER's convention (3.6: "a token budget of 512 means
        #             each attention module needs to fetch an equivalent total
        #             amount of 512 key and VALUE pairs"), so one budget unit =
        #             2*head_dim scalars and the estimation costs
        #             n_chunks*k1/(2*head_dim). Under this convention RocketKV's
        #             own decomposition makes step2 == step3 == t/2 and
        #             achieved == nominal (Table 1: traffic = 1/c).
        #   aux_equiv = K-ONLY denominator (n_chunks*k1/head_dim). Kept for
        #             continuity with earlier logs; it double-charges the
        #             estimation half and reports ~1.5t for a run that is
        #             on-budget by the paper's definition.
        "aux_equiv_per_head_mean": round(_WL["aux_equiv"] / steps, 2),
        "aux_pair_per_head_mean": round(_WL["aux_pair"] / steps, 2),
        "reads_per_head_mean": round(
            (_WL["attended"] + _WL["aux_equiv"]) / steps, 2),
        "reads_per_head_pair_mean": round(
            (_WL["attended"] + _WL["aux_pair"]) / steps, 2),
        # stage 1: what stays RESIDENT (RocketKV's budget is a traffic budget,
        # NOT a residency budget -- paper Table 1 storage = 1/c^r + 2/c^((1+r)/2))
        "resident_per_head_mean": round(_WL["resident"] / steps, 2),
        "prompt_budget_mean": round(_WL["prompt_budget"] / n, 2),
        "seq_len_mean": round(_WL["seq_len"] / n, 2),
        "chunk_size_mean": round(_WL["chunk_size"] / n, 3),
        "k1_head_dims_mean": round(_WL["k1"] / n, 2),
        "k2_topk_mean": round(_WL["k2"] / n, 2),
        "decode_steps": steps,
        # MUST be 0. Non-zero == some sequence ran with NO stage-1 eviction
        # because its observation window was never seeded.
        "stage1_skipped_no_window": _WL["stage1_skipped_no_window"],
        "_note": "attended = stage-2 top-k2 tokens, IDENTICAL for every query "
                 "head of a KV group (RocketKV selects per KV head); per "
                 "(row, layer, step). reads_per_head_pair_mean is the axis "
                 "that matches the paper's own token-budget definition "
                 "(3.6: budget = total K+V-pair-equivalent decode traffic, "
                 "split evenly between HSA step 2 and step 3); "
                 "reads_per_head_mean uses a K-only denominator for the "
                 "estimation half and therefore reads ~1.5x nominal on a run "
                 "that is exactly on-budget.",
    }


class RocketKVSeqState:
    __slots__ = ("fb1", "win_q", "kept_prompt", "prompt_len", "chunk_size",
                 "k1", "k2", "kmax", "kmin", "n_frozen_chunks", "prompt_len_true")

    def __init__(self, fb1):
        self.fb1 = fb1
        self.win_q = None          # (n_qh, window, d) trailing prompt queries
        self.kept_prompt = None    # (n_kv, PB) frozen stage-1 positions
        self.prompt_len = None
        # TRUE prompt length, recorded at the row's LAST prefill step (its
        # seq_len there IS its prompt, since nothing has been generated). Stage 1
        # must not infer it as S-1 at the first sparse decode step: if that step
        # is ever delayed (mixed batch, graph capture, a preempted+resumed row)
        # S-1 silently folds generated tokens into the "prompt" that gets scored
        # and frozen. Same hazard ShadowKV had.
        self.prompt_len_true = None
        self.chunk_size = None
        self.k1 = None
        self.k2 = None
        self.kmax = None           # (n_kv, n_frozen_chunks, d) cached envelope
        self.kmin = None
        self.n_frozen_chunks = 0


def _gather_kvh(cache: torch.Tensor, blocks: torch.Tensor, pos: torch.Tensor,
                block_size: int) -> torch.Tensor:
    """cache (nb, block, n_kv, d); pos (n_kv, L) logical -> (n_kv, L, d),
    each KV head reading its OWN positions."""
    blk = blocks[pos // block_size]                     # (n_kv, L)
    off = pos % block_size
    h = torch.arange(pos.shape[0], device=pos.device).view(-1, 1)
    return cache[blk, off, h]                           # (n_kv, L, d)


@torch.no_grad()
def rocketkv_seed_window(state: Dict[int, RocketKVSeqState], query: torch.Tensor,
                         m, cfg: RocketKVConfig) -> None:
    """Seed each sequence's observation window with its trailing `window` prompt
    queries (post-RoPE) at a prefill step. query: (num_tokens, n_qh, d)."""
    qsl = getattr(m, "query_start_loc", None)
    if qsl is None:
        return
    bt = m.block_table
    n_req = m.seq_lens.shape[0]
    qsl = qsl[:n_req + 1].tolist()
    sl = m.seq_lens[:n_req].tolist()
    W = cfg.window_size
    for r in range(len(qsl) - 1):
        s, e = qsl[r], qsl[r + 1]
        if e - s <= 1:
            # 1-token spans are decode rows folded into a mixed batch; seeding
            # from them would also retain the step's whole query tensor
            # (the src/chunkkv OOM trap).
            continue
        fb0 = int(bt[r, 0]); fb1 = int(bt[r, 1]) if bt.shape[1] > 1 else -1
        st = state.get(fb0)
        if st is None or st.fb1 != fb1:
            st = RocketKVSeqState(fb1)
            state[fb0] = st
        cur = query[max(s, e - W):e].transpose(0, 1).contiguous()
        if st.win_q is not None and cur.shape[1] < W:
            # CHUNKED prefill: the final chunk can be shorter than the window.
            # The official code has no chunking (greedy_search.py:156-157 sets
            # chunk_size = the whole prompt), so its observation window is always
            # the last `window` prompt queries -- carry the previous chunk's tail
            # so ours is too, instead of padding with a duplicated query.
            cur = torch.cat([st.win_q, cur], dim=1)[:, -W:].contiguous()
        st.win_q = cur
        # A prefill row has generated nothing, so its current seq_len IS its
        # prompt length; the LAST chunk wins and leaves the true value.
        st.prompt_len_true = int(sl[r])


@torch.no_grad()
def _compress_prompt(st: RocketKVSeqState, key_cache: torch.Tensor,
                     blocks: torch.Tensor, P: int, n_kv: int, n_qh: int,
                     block_size: int, cfg: RocketKVConfig, dev) -> None:
    """Stage 1 + the derived stage-2 knobs, once per sequence."""
    W = cfg.window_size
    # infllm_utils.py:208 -- the record's max_seq_len drives the decomposition.
    max_seq_len = P + cfg.max_new_tokens
    p = rocket_params(max_seq_len, cfg.budget, cfg.max_new_tokens, cfg.r_override)
    prompt_budget = p["prompt_budget"]
    st.k2 = p["topk"]
    st.chunk_size, st.k1 = hsa_shape(p["compression_ratio"],
                                     key_cache.shape[-1])
    st.k1 = max(1, st.k1)

    pos_all = torch.arange(P, device=dev)
    if st.win_q is None and P > prompt_budget and prompt_budget > W:
        # PORT FAILURE MODE, not a paper no-op: the observation window was never
        # seeded (the row's prefill step tripped a second gate and delegated
        # without seeding), so stage 1 CANNOT run and the whole prompt is kept.
        # That is silently MORE generous than RocketKV, and the activation gate
        # would not see it -- so it is counted and surfaced in the manifest.
        _WL["stage1_skipped_no_window"] += 1
    if P <= prompt_budget or prompt_budget <= W or st.win_q is None:
        # rocket.py:163 -- SnapKV++ only fires when len_k > prompt_budget.
        st.kept_prompt = pos_all.view(1, P).expand(n_kv, P).contiguous()
    else:
        Kp = _gather_kvh(key_cache, blocks,
                         pos_all.view(1, P).expand(n_kv, P), block_size)
        win = st.win_q                                   # (n_qh, w<=W, d)
        if win.shape[1] < W:                             # pad an under-filled window
            pad = win[:, :1, :].expand(-1, W - win.shape[1], -1)
            win = torch.cat([pad, win], dim=1)
        # scoring in the MODEL dtype -- exactly the official numerics
        # (rocket.py:168-174 has no float32 softmax promotion).
        st.kept_prompt = stage1_snapkvpp(win.unsqueeze(0), Kp.unsqueeze(0),
                                         prompt_budget, W, cfg.kernel_size)[0]
    st.prompt_len = P

    # cache the per-chunk key envelope of the FROZEN part (complete chunks only)
    cs = st.chunk_size
    PB = st.kept_prompt.shape[1]
    st.n_frozen_chunks = PB // cs
    if st.n_frozen_chunks:
        Kf = _gather_kvh(key_cache, blocks,
                         st.kept_prompt[:, :st.n_frozen_chunks * cs], block_size)
        Kf = Kf.view(n_kv, st.n_frozen_chunks, cs, -1)
        st.kmax = Kf.amax(dim=2)
        st.kmin = Kf.amin(dim=2)

    _WL["n_prompts"] += 1
    _WL["prompt_budget"] += PB
    _WL["seq_len"] += P
    _WL["chunk_size"] += cs
    _WL["k1"] += st.k1
    _WL["k2"] += st.k2


@torch.no_grad()
def _select(st: RocketKVSeqState, q: torch.Tensor, key_cache: torch.Tensor,
            blocks: torch.Tensor, cand: torch.Tensor, block_size: int):
    """Stage-2 HSA selection for one row. q (n_kv, G, 1, d); cand (n_kv, L)
    compacted candidate positions. Returns selected LOGICAL positions (n_kv, k)."""
    n_kv, L = cand.shape
    d = q.shape[-1]
    cs, k1, k2 = st.chunk_size, st.k1, st.k2
    n_chunks = (L + cs - 1) // cs

    # per-chunk envelope: cached frozen chunks + freshly built tail
    nf = min(st.n_frozen_chunks, n_chunks)
    tail_lo = nf * cs
    if tail_lo < L:
        Kt = _gather_kvh(key_cache, blocks, cand[:, tail_lo:], block_size)
        pad = (-Kt.shape[1]) % cs
        if pad:                                   # partial last chunk
            hi = Kt.new_full((n_kv, pad, d), float("-inf"))
            lo = Kt.new_full((n_kv, pad, d), float("inf"))
            tmax = torch.cat([Kt, hi], dim=1).view(n_kv, -1, cs, d).amax(dim=2)
            tmin = torch.cat([Kt, lo], dim=1).view(n_kv, -1, cs, d).amin(dim=2)
        else:
            tmax = Kt.view(n_kv, -1, cs, d).amax(dim=2)
            tmin = Kt.view(n_kv, -1, cs, d).amin(dim=2)
        kmax = torch.cat([st.kmax[:, :nf], tmax], dim=1) if nf else tmax
        kmin = torch.cat([st.kmin[:, :nf], tmin], dim=1) if nf else tmin
    else:
        kmax, kmin = st.kmax[:, :n_chunks], st.kmin[:, :n_chunks]

    # rocket.py:214-243 -- amax(K * sign) per chunk, recovered from (max, min).
    sign = (q.sum(dim=1, keepdim=True) > 0)                  # (n_kv,1,1,d)
    sign = sign + (~sign) * -1
    s = sign[:, 0, 0, :].unsqueeze(1)                        # (n_kv,1,d)
    chunk_max_key = torch.where(s > 0, kmax, -kmin)          # (n_kv,n_chunks,d)

    absQ = torch.abs(q)                                      # (n_kv,G,1,d)
    i1 = torch.topk(absQ.mean(dim=1, keepdim=True), k1, dim=-1).indices  # (n_kv,1,1,k1)
    Q_hat = torch.gather(q * sign, -1, i1.expand(-1, q.shape[1], -1, -1))  # (n_kv,G,1,k1)
    K_hat = torch.gather(chunk_max_key, -1,
                         i1[:, 0].expand(-1, n_chunks, -1))  # (n_kv,n_chunks,k1)
    QK_hat = Q_hat.squeeze(2) @ K_hat.transpose(-1, -2)      # (n_kv,G,n_chunks)
    QK_hat = QK_hat.repeat_interleave(cs, dim=-1)[:, :, :L]  # rocket.py:252-257
    scale = torch.sqrt(d * torch.abs(Q_hat).sum(dim=-1) / absQ.sum(dim=-1))  # (n_kv,G,1)
    s_hat = torch.softmax(QK_hat / scale, dim=-1)            # rocket.py:264
    k = min(k2, L)
    i2 = torch.topk(s_hat.mean(dim=1), k, dim=-1).indices    # (n_kv,k) rocket.py:268
    return torch.gather(cand, 1, i2)


@torch.no_grad()
def rocketkv_sparse_decode(state: Dict[int, RocketKVSeqState], query: torch.Tensor,
                           kv_cache: torch.Tensor, block_table: torch.Tensor,
                           seq_lens: torch.Tensor, output: torch.Tensor,
                           scale: float, cfg: RocketKVConfig,
                           evict_active=None) -> None:
    """``block_table``/``seq_lens`` are the rows THIS call decodes (the whole
    batch on a pure-decode step, only the decode rows on a batch-split step).

    ``evict_active`` is the first-block set of the FULL batch: on a batch-split
    step the sub-batch does not see the prefill rows, and scoping eviction to
    the sub-batch would drop a live prefill row's seeded observation window.
    """
    key_cache, value_cache = kv_cache.unbind(1)         # (nb, block, n_kv, d)
    nb, block_size, n_kv, d = key_cache.shape
    R = seq_lens.shape[0]
    n_qh = query.shape[1]
    G = n_qh // n_kv
    dev = query.device
    seq_list = seq_lens[:R].tolist()                     # single GPU->CPU sync

    sel_list = []                                        # per row (n_kv, k)
    for r in range(R):
        S = seq_list[r]
        if S <= block_size:
            # engine-warmup dummy rows (and sub-block prompts): attend all.
            sel_list.append(torch.arange(0, S, device=dev).view(1, S)
                            .expand(n_kv, S).contiguous())
            continue
        blocks = block_table[r].to(torch.long)
        fb0 = int(blocks[0]); fb1 = int(blocks[1]) if blocks.numel() > 1 else -1
        st = state.get(fb0)
        if st is None or st.fb1 != fb1:
            st = RocketKVSeqState(fb1)
            state[fb0] = st

        # first decode -> stage 1; also rebuild after preemption+recompute.
        if st.kept_prompt is None or (st.prompt_len is not None and st.prompt_len >= S):
            # PREFER the prompt length recorded at the row's last prefill step.
            # S-1 is only correct if this really is the FIRST decode step; a
            # delayed first sparse step would fold generated tokens into the
            # frozen "prompt". Clamp to S-1 so a stale record can never claim
            # more tokens than the cache holds.
            P = (min(int(st.prompt_len_true), S - 1)
                 if st.prompt_len_true is not None else S - 1)
            _compress_prompt(st, key_cache, blocks, P, n_kv, n_qh,
                             block_size, cfg, dev)

        gen = torch.arange(st.prompt_len, S, device=dev).view(1, -1).expand(n_kv, -1)
        cand = torch.cat([st.kept_prompt, gen], dim=1)   # (n_kv, L) compacted array
        L = cand.shape[1]
        sel = _select(st, query[r].view(n_kv, G, 1, d), key_cache, blocks,
                      cand, block_size)
        sel_list.append(sel)

        n_chunks = (L + st.chunk_size - 1) // st.chunk_size
        _WL["attended"] += int(sel.shape[1])
        _WL["aux_equiv"] += n_chunks * st.k1 / d          # K-only denominator
        _WL["aux_pair"] += n_chunks * st.k1 / (2 * d)     # paper 3.6 convention
        _WL["resident"] += L
        _WL["steps"] += 1

    if _HAS_KERNEL and query.is_cuda:
        # BATCHED attention: the per-KV-head selection is expanded to its G query
        # heads and streamed in ONE token-kernel launch (contract of src/snapkv).
        cnts = torch.tensor([s.shape[1] for s in sel_list], device=dev,
                            dtype=torch.int32)
        cap = int(cnts.max())
        tok = torch.zeros(R, n_kv, G, cap, device=dev, dtype=torch.int32)
        for r, sl in enumerate(sel_list):
            tok[r, :, :, :sl.shape[1]] = sl.to(torch.int32).unsqueeze(1)
        tok = tok.view(R, n_qh, cap)
        token_cnt = cnts[:, None].expand(R, n_qh).contiguous()
        sparse_qh_token_decode_batched(query[:R, :n_qh].contiguous(), key_cache,
                                       value_cache, block_table[:R].to(torch.int32),
                                       tok, token_cnt, scale, output[:R, :n_qh])
    else:
        for r in range(R):
            blocks = block_table[r].to(torch.long)
            sel = sel_list[r]
            Kk = _gather_kvh(key_cache, blocks, sel, block_size).float()
            Vk = _gather_kvh(value_cache, blocks, sel, block_size).float()
            qg = query[r].float().view(n_kv, G, d)
            logits = torch.einsum("hgd,hld->hgl", qg, Kk) * scale
            probs = torch.softmax(logits, dim=-1)
            out = torch.einsum("hgl,hld->hgd", probs, Vk).reshape(n_qh, d)
            output[r, :n_qh].copy_(out.to(output.dtype))

    active = (set(evict_active) if evict_active is not None
              else {int(block_table[r, 0]) for r in range(R)})
    for k in [k for k in state if k not in active]:
        del state[k]
