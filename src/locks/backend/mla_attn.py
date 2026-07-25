"""LOCKS MLA backend -- the MLA (DeepSeek V2/V3/V3.2) decode path, folded into
the ``src/locks`` package so a single ``locks.register()`` seamlessly serves both
GQA and MLA models. The MLA branch of ``register.get_attn_backend_cls`` swaps
whatever MLA backend vLLM picks for :class:`LocksMLABackend` (same seam vLLM uses
to separate MLA from GQA).

MLA keeps ONE latent KV head: the paged cache is ``(num_blocks, block_size,
kv_lora_rank + qk_rope_head_dim)`` (e.g. 512 latent + 64 rope). vLLM's
``MLAAttention.forward_impl`` absorbs the decode query into the latent space and
calls ``self.impl.forward_mqa(mqa_q, kv_cache, attn_metadata, self)`` with
``mqa_q = (q_c, q_rope)`` -- exactly the input of
``locks.selection.mla_select.mla_select_pages``. We override ``forward_mqa`` only,
so PREFILL is byte-identical to stock MLA (TTFT parity).

Config comes from :class:`LocksConfig` (``_runtime.get_config()``), NOT the
environment. Supported: the ``fast`` variant with a fixed page budget
(``budget_pages`` or ``budget``). The mem tier and adaptive per-head coverage are
GQA-only for now (coverage on the latent union is a follow-up). Selection uses the
local rank-``r8_rank`` summary (the deployed method); FullKV = ``LOCKS_DISABLE=1``
(register() stays inert -> stock MLA backend).
"""
from __future__ import annotations

import math
import os

import torch

from vllm.v1.attention.backends.mla.triton_mla import (TritonMLABackend,
                                                       TritonMLAImpl)

from ..selection.mla_select import build_page_summary, mla_select_pages
from . import _runtime

NEG = float("-inf")
_C8CACHE = {}       # (id(layer), sink_block_id) -> (C8 [n,PAGE,Lkv], n_cache, fp)
_ANNOUNCED = False
# Optional validation aid (NOT config): write a one-line attended-fraction
# diagnostic on the first real masking decode. Proves selection is active.
_DIAG = os.environ.get("LOCKS_MLA_DIAG", "")
_DIAG_DONE = False


def _budget_pages(cfg, n_pages: int) -> int:
    """Per-step page budget from the LocksConfig. ``budget_pages`` (absolute)
    wins; else ``budget`` (fraction) x n_pages. Coverage-adaptive selection on
    the MLA latent is not implemented yet -- a fixed budget must be set."""
    if cfg.budget_pages is not None and cfg.budget_pages > 0:
        return int(cfg.budget_pages)
    if cfg.budget is not None:
        return max(1, math.ceil(cfg.budget * n_pages))
    raise RuntimeError(
        "LOCKS MLA path requires a fixed budget: set 'budget_pages' (pages) or "
        "'budget' (fraction) in LOCKS_CONFIG. Adaptive coverage on MLA is a "
        "follow-up (the GQA flagship coverage arm is not ported to the latent "
        "union).")


class LocksMLAImpl(TritonMLAImpl):
    """MLA decode with LOCKS page selection over the latent cache. Prefill =
    stock MLA (parent). Eager decode restricted to the selected pages (quality
    path; the fused Triton scorer is available but off by default)."""

    def forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
        cfg = _runtime.get_config()
        assert cfg is not None, "LocksMLAImpl reached with no LocksConfig"
        assert getattr(self, "kv_lora_rank", None), \
            "LocksMLAImpl requires a latent (MLA) attention (kv_lora_rank)"
        global _ANNOUNCED
        if not _ANNOUNCED:
            _ANNOUNCED = True
            print(f"[locks] ACTIVE (MLA) budget_pages={cfg.budget_pages} "
                  f"budget={cfg.budget} sink={cfg.sink_pages} "
                  f"window={cfg.window_pages} rank={cfg.r8_rank}", flush=True)

        if isinstance(q, tuple):
            q = torch.cat(q, dim=-1)                       # [B, N, Lkv+Dr]
        B, N, HS = q.shape
        Lkv = self.kv_lora_rank
        scale = float(self.scale)
        dec = attn_metadata.decode
        bt = dec.block_table                               # [B, max_blocks]
        seq_lens = dec.seq_lens                            # [B]
        cache = kv_c_and_k_pe_cache                        # [nblk, PAGE, HS]
        PAGE = cache.shape[1]

        o = torch.zeros(B, N, Lkv, dtype=q.dtype, device=q.device)
        lse = torch.zeros(B, N, dtype=q.dtype, device=q.device)

        for bi in range(B):
            L = int(seq_lens[bi].item())
            if L <= 0:
                continue
            n_blk = (L + PAGE - 1) // PAGE
            blks = bt[bi, :n_blk].long()
            kv = cache[blks].reshape(-1, HS)[:L].float()   # [L, HS]
            kv_c = kv[:, :Lkv]                             # [L, Lkv]
            qi = q[bi].float()                            # [N, HS]
            scores = torch.matmul(qi, kv.t()) * scale     # [N, L]

            n_pages = (L + PAGE - 1) // PAGE
            bp = _budget_pages(cfg, n_pages)
            n_kept = L
            if n_pages > bp:
                keep = self._select(cfg, qi, kv, kv_c, L, PAGE, n_pages, bp,
                                    layer, int(bt[bi, 0].item()))
                keep_tok = keep.repeat_interleave(PAGE)[:L]
                n_kept = int(keep_tok.sum().item())
                scores = scores.masked_fill(
                    ~keep_tok[None, :].to(scores.device), NEG)
                global _DIAG_DONE
                if _DIAG and not _DIAG_DONE:
                    _DIAG_DONE = True
                    with open(_DIAG, "a") as fh:
                        fh.write(f"LOCKS-MLA decode: L={L} n_pages={n_pages} "
                                 f"budget_pages={bp} n_kept={n_kept} "
                                 f"frac={n_kept / max(1, L):.3f} "
                                 f"rank={cfg.r8_rank}\n")

            attn = torch.softmax(scores, dim=-1)           # [N, L]
            o[bi] = torch.matmul(attn, kv_c).to(q.dtype)   # [N, Lkv]
            lse[bi] = torch.logsumexp(scores, dim=-1).to(q.dtype)

        return o, lse

    def _select(self, cfg, qi, kv, kv_c, L, PAGE, n_pages, bp, layer, sink_id):
        """Build/lookup the rank-r8 local summary (cached per sequence, content-
        fingerprinted because vLLM reuses block ids across requests) and return
        the kept-page mask."""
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
            n_cache = L // PAGE                            # full prompt pages
            C8 = build_page_summary(kv_c, n_cache, PAGE, cfg.r8_rank)
            entry = (C8, n_cache, _fp(n_cache))
            _C8CACHE[key] = entry
        C8, n_cache = entry[0], entry[1]

        q_c = qi[:, :Lkv]                                  # [N, Lkv]
        q_rope = qi[:, Lkv:]                               # [N, Dr]
        if n_cache > 0:
            k_rope = kv[:n_cache * PAGE, Lkv:].view(n_cache, PAGE, -1)
            valid = torch.full((n_cache,), PAGE, dtype=torch.long,
                               device=qi.device)
        else:
            k_rope = kv.new_zeros(0, PAGE, kv.shape[1] - Lkv)
            valid = torch.zeros(0, dtype=torch.long, device=qi.device)
        return mla_select_pages(q_c, q_rope, C8, k_rope, valid, float(self.scale),
                                n_pages, bp, cfg.sink_pages, cfg.window_pages)


class LocksMLABackend(TritonMLABackend):
    """Triton MLA backend with the LOCKS MLA impl swapped in. get_name is
    inherited (-> "TRITON_MLA") so AttentionBackendEnum resolves; the impl comes
    from THIS subclass (mirrors LocksAttentionBackend)."""

    @staticmethod
    def get_impl_cls():
        return LocksMLAImpl
