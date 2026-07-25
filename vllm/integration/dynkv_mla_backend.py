"""LOCKS vLLM plugin — MLA (DeepSeek V2/V3/V3.2) support.

Extends the LOCKS decode-time page selection to Multi-head Latent Attention.
Unlike the GQA plugin (dynkv_backend_v1.py, which subclasses FlashAttentionImpl),
this subclasses the vLLM MLA backend and overrides the DECODE seam only, so
prefill (TTFT) is byte-identical to stock MLA.

Hook point (vLLM 0.24, verified on the node): the model layer
`MLAAttention.forward_impl` (model_executor/layers/attention/mla_attention.py)
absorbs the decode query into the latent space and calls
`self.impl.forward_mqa(mqa_q, kv_cache, attn_metadata, self)` with
`mqa_q = (q_c[.,512], q_pe[.,64])`. We override `forward_mqa` (earlier vLLM named
this seam `_forward_decode`). The paged cache is `(num_blocks, block_size, 576)`
= `[512 latent | 64 rope]`. `mqa_q` is EXACTLY the input of
`locks.selection.mla_score_torch.mla_page_score_ref`.

This implementation does the sparse MLA decode in EAGER torch (the validated
smoke's exact decode logic, reading vLLM's paged cache). Speed is out of scope
(this plugin is for QUALITY eval on MLA models, not latency); prefill is
untouched, so it is a strict superset of the stock decode restricted to the
selected pages. NOTE: V4-Flash (deepseek_v4) has no vLLM model class and will
NOT load; this supports the registered MLA archs V2/V3/V3.2.

Env (all optional):
  LOCKS_MLA_DISABLE=1      -> attend all pages (FullKV-MLA reference line)
  LOCKS_MLA_BUDGET=2048    -> per-step attended token budget (deployed op point)
  LOCKS_MLA_SCORE=r8|exact -> page score: r8 local summary (the method) or exact
  LOCKS_MLA_RANK=8         -> rank of the local page summary (r8 mode)
  LOCKS_MLA_SINK_PAGES=1   -> always-keep first pages
  LOCKS_MLA_RECENT_PAGES=10-> always-keep last pages
"""
import os

import torch

from vllm.v1.attention.backends.mla.triton_mla import (TritonMLABackend,
                                                       TritonMLAImpl)

try:
    from locks.selection.mla_score_torch import (mla_page_score_ref,
                                                 topb_middle)
except Exception:  # pragma: no cover - src/locks must be on PYTHONPATH
    mla_page_score_ref = None
    topb_middle = None

_DISABLE = os.environ.get("LOCKS_MLA_DISABLE", "0") == "1"
_BUDGET_TOK = int(os.environ.get("LOCKS_MLA_BUDGET", "2048"))
_SCORE = os.environ.get("LOCKS_MLA_SCORE", "r8").lower()
_RANK = int(os.environ.get("LOCKS_MLA_RANK", "8"))
_SINK = int(os.environ.get("LOCKS_MLA_SINK_PAGES", "1"))
_RECENT = int(os.environ.get("LOCKS_MLA_RECENT_PAGES", "10"))

_APPLIED = False
_ANNOUNCED = False
_DIAG = os.environ.get("LOCKS_MLA_DIAG", "")   # path; if set, write once-per-run diag
_DIAG_DONE = False
_C8CACHE = {}       # (id(layer), sink_block_id) -> (C8 [n,PAGE,Lkv], n_cache)
NEG = float("-inf")


def _keep_pages(page_score, n_pages, budget_pages):
    """Bool[n_pages]: sink + recent forced, top-scored middle fills the rest."""
    if topb_middle is not None:
        return topb_middle(page_score, budget_pages, _SINK, _RECENT)
    keep = torch.zeros(n_pages, dtype=torch.bool, device=page_score.device)
    if n_pages <= budget_pages:
        keep[:] = True
        return keep
    forced = set(range(min(_SINK, n_pages))) | \
        set(range(max(0, n_pages - _RECENT), n_pages))
    for p in forced:
        keep[p] = True
    n_mid = budget_pages - len(forced)
    if n_mid > 0:
        cand = torch.ones(n_pages, dtype=torch.bool, device=page_score.device)
        for p in forced:
            cand[p] = False
        idx = cand.nonzero(as_tuple=True)[0]
        if idx.numel():
            k = min(n_mid, idx.numel())
            keep[idx[page_score[idx].topk(k).indices]] = True
    return keep


class DynKVMLAImpl(TritonMLAImpl):
    """MLA decode with LOCKS page selection. Prefill unchanged (parent).

    Overrides `forward_mqa` (vLLM 0.24's decode-attention seam; the model layer
    `MLAAttention.forward_impl` calls `self.impl.forward_mqa(mqa_q, kv_cache,
    attn_metadata, self)` with the absorbed query). Earlier vLLM named this
    `_forward_decode`."""

    def forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
        global _ANNOUNCED
        if not _ANNOUNCED:
            _ANNOUNCED = True
            print(f"[dynkv_mla] ACTIVE budget={_BUDGET_TOK} score={_SCORE} "
                  f"rank={_RANK} sink={_SINK} recent={_RECENT} "
                  f"disable={_DISABLE}", flush=True)

        if isinstance(q, tuple):
            q = torch.cat(q, dim=-1)                      # [B, N, 576]
        B, N, HS = q.shape
        Lkv = self.kv_lora_rank                           # 512
        scale = self.scale
        dec = attn_metadata.decode
        bt = dec.block_table                              # [B, max_blocks]
        seq_lens = dec.seq_lens                           # [B]
        cache = kv_c_and_k_pe_cache                       # [nblk, PAGE, HS]
        PAGE = cache.shape[1]
        budget_pages = max(1, _BUDGET_TOK // PAGE)

        o = torch.zeros(B, N, Lkv, dtype=q.dtype, device=q.device)
        lse = torch.zeros(B, N, dtype=q.dtype, device=q.device)

        for bi in range(B):
            L = int(seq_lens[bi].item())
            if L <= 0:
                continue
            n_blk = (L + PAGE - 1) // PAGE
            blks = bt[bi, :n_blk].long()
            kv = cache[blks].reshape(-1, HS)[:L].float()  # [L, HS]
            kv_c = kv[:, :Lkv]                            # [L, Lkv]
            qi = q[bi].float()                           # [N, HS]
            scores = torch.matmul(qi, kv.t()) * scale    # [N, L]

            n_pages = (L + PAGE - 1) // PAGE
            n_kept = L
            if not _DISABLE and n_pages > budget_pages:
                ps = self._page_score(qi, kv, kv_c, scores, L, PAGE, n_pages,
                                      layer, int(bt[bi, 0].item()))
                keep = _keep_pages(ps, n_pages, budget_pages)          # [n_pages]
                keep_tok = keep.repeat_interleave(PAGE)[:L]            # [L]
                n_kept = int(keep_tok.sum().item())
                scores = scores.masked_fill(~keep_tok[None, :].to(scores.device),
                                            NEG)

            global _DIAG_DONE
            if _DIAG and not _DIAG_DONE and n_pages > budget_pages:
                _DIAG_DONE = True
                with open(_DIAG, "a") as fh:
                    fh.write(f"FWD_DECODE ran: L={L} n_pages={n_pages} "
                             f"budget_pages={budget_pages} n_kept={n_kept} "
                             f"frac={n_kept / max(1, L):.3f} disable={_DISABLE} "
                             f"score={_SCORE}\n")

            attn = torch.softmax(scores, dim=-1)          # [N, L]
            o[bi] = torch.matmul(attn, kv_c).to(q.dtype)  # [N, Lkv]
            lse[bi] = torch.logsumexp(scores, dim=-1).to(q.dtype)

        return o, lse

    def _page_score(self, qi, kv, kv_c, scores, L, PAGE, n_pages, layer, sink_id):
        """page_score[p] (fp32). 'exact' = max over heads/tokens of the true
        logit (reuses `scores`); 'r8' = local rank-RANK page summary + exact
        rope, over cached prompt pages (the deployed method)."""
        device = scores.device
        if _SCORE == "exact" or mla_page_score_ref is None:
            per_tok = scores.amax(dim=0)                              # [L]
            pad = n_pages * PAGE - L
            if pad:
                per_tok = torch.cat([per_tok, per_tok.new_full((pad,), NEG)])
            return per_tok.view(n_pages, PAGE).amax(dim=1)            # [n_pages]

        # r8: score cached prompt pages via the local low-rank summary.
        # Cache key (layer, sink_block_id) is NOT unique across sequences --
        # with max_num_seqs>=1 vLLM reuses block ids, so we invalidate on a
        # per-sequence content fingerprint over the WHOLE prompt region (captures
        # record-specific content, e.g. needles; a prefix-only hash collides on
        # RULER's shared haystack). C8 and n_cache always come from ONE entry so
        # their page counts never desync.
        Lkv = kv_c.shape[1]
        key = (id(layer), sink_id)

        def _fp(n):
            region = n * PAGE
            if region == 0 or region > L:
                return None
            return float(kv_c[:region, :8].float().sum().item())

        entry = _C8CACHE.get(key)
        reuse = entry is not None and _fp(entry[1]) == entry[2]
        if not reuse:
            n_cache = L // PAGE                                       # full pages
            if n_cache > 0:
                blk = kv_c[:n_cache * PAGE].view(n_cache, PAGE, Lkv)  # [n,PAGE,Lkv]
                U, S, Vh = torch.linalg.svd(blk, full_matrices=False)
                r = min(_RANK, S.shape[-1])
                C8 = (U[:, :, :r] * S[:, None, :r]) @ Vh[:, :r, :]    # [n,PAGE,Lkv]
            else:
                C8 = kv_c.new_zeros(0, PAGE, Lkv)
            entry = (C8, n_cache, _fp(n_cache))
            _C8CACHE[key] = entry
        C8, n_cache = entry[0], entry[1]

        page_score = qi.new_full((n_pages,), NEG)
        if n_cache > 0:
            q_c = qi[:, :Lkv]                                         # [N, Lkv]
            q_pe = qi[:, Lkv:]                                        # [N, Dr]
            k_rope = kv[:n_cache * PAGE, Lkv:].view(n_cache, PAGE, -1)  # exact
            valid = torch.full((n_cache,), PAGE, dtype=torch.long, device=device)
            page_score[:n_cache] = mla_page_score_ref(
                q_c, q_pe, C8, k_rope, valid, float(self.scale))
        return page_score


class DynKVMLABackend(TritonMLABackend):

    @staticmethod
    def get_name() -> str:
        return "DYNKV_MLA"

    @staticmethod
    def get_impl_cls():
        return DynKVMLAImpl


_OUR_PATH = f"{__name__}.DynKVMLABackend"


def register() -> None:
    """vLLM general-plugin entry point. Swaps whatever MLA backend vLLM selects
    for our DynKVMLABackend (Triton-based). No-op for non-MLA (GQA) models.
    Always installs the backend; LOCKS_MLA_DISABLE only turns off selection
    inside the decode (the FullKV-MLA reference line runs the same code path)."""
    global _APPLIED
    if _APPLIED:
        return

    from vllm.platforms import cuda
    target = next(k for k in cuda.CudaPlatform.__mro__
                  if "get_attn_backend_cls" in k.__dict__)
    orig = target.__dict__["get_attn_backend_cls"].__func__

    def get_attn_backend_cls(cls, *args, **kwargs):
        path = orig(cls, *args, **kwargs)
        if isinstance(path, str) and ".mla." in path and path != _OUR_PATH:
            print(f"[dynkv_mla] registered: {path} -> {_OUR_PATH}", flush=True)
            return _OUR_PATH
        return path

    target.get_attn_backend_cls = classmethod(get_attn_backend_cls)
    _APPLIED = True
    print("[dynkv_mla] registered (patched CudaPlatform.get_attn_backend_cls)",
          flush=True)
