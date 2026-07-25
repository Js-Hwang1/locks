"""vLLM general-plugin: decode-time dynamic block-sparse KV selection (BATCHED).

Batched (max_num_seqs > 1) variant of dynkv_plugin. Identical selection math,
but the single-token decode path now loops over ALL sequences in a pure-decode
wave (num_actual_tokens = B, max_query_len == 1) instead of only seq 0. This
lets AIME / reasoning evals pack many concurrent sequences per GPU.

Loaded by vLLM's plugin mechanism in EVERY process (incl. the spawned
EngineCore), via an entry-point dist-info that the runner materializes into
the site dir (see run_longbench_vllm.ensure_plugin).

Semantics (v0, correctness-first "exact selection" configuration — the
perfect-index / full-key-scan config measured at 92.38/91.25 in the harness):

  * prefill: untouched (original FlashAttention path). A prefill wave has
    max_query_len > 1 and we bail immediately (also resets the r8/churn state).
  * decode (pure-decode waves, max_query_len == 1, B = num_actual_tokens >= 1):
    the ORIGINAL forward runs first (writes the new KV into the paged cache and
    computes the dense output), then FOR EACH batch row b we recompute that
    sequence's output with per-(KV-head, page) EXACT top-b selection and
    overwrite it in place:
      - page 0 (sinks) and the last KVCOMP_DYN_WINDOW_PAGES pages (recent
        window: question tail + generated suffix) are always attended;
      - all other pages compete: per query head, keep the top-b pages by
        exact log-mass, b = ceil(budget * n_selectable);
      - eager fp32 softmax over the selected union (per-head tables --
        head-shared selection measured -7 to -29 in the harness).
    Each batch row has its own seq_len / n_pages / block_table; short
    sequences (n_sel_hi <= 2) keep their dense output (continue, not return).
    The redundant dense pass costs ~2x decode compute; acceptable for the
    reproduction gate. The optimized path replaces this with the Triton
    kernels in vllm/kernels/.

  With B == 1 the output is byte-identical to dynkv_plugin (single sequence).

Config via env (read at plugin load; set BEFORE constructing LLM):
  KVCOMP_DYN_DISABLE=1        -> plugin inert (FullKV reference line)
  KVCOMP_DYN_BUDGET=0.05      -> per-step page budget (1 - cr)
  KVCOMP_DYN_WINDOW_PAGES=4   -> always-attended recent pages
"""
from __future__ import annotations

import atexit
import json
import math
import os

import torch

_APPLIED = False

# --- step-to-step selection churn measurement (KVCOMP_DYN_CHURN_LOG=path) ---
# Overlap of the competitive selected-page set (excl. sinks/window) between
# consecutive decode steps, per (layer, kv-head, query-head), aggregated.
# This is THE statistic sizing the DRAM->VRAM hot buffer: miss traffic per
# step = (1 - overlap) * b pages.
CHURN_PATH = os.environ.get("KVCOMP_DYN_CHURN_LOG", "")
_CHURN = {"steps": 0, "inter": 0, "tot": 0, "per_layer": {}}
_UNION = {"union": 0, "b": 0}                # kvunion inflation accounting
_TOPP = {"kept": 0, "heads": 0, "pages": 0,  # topp adaptive-budget accounting
         "union": 0, "kv_pages": 0}          # per-KV-head union (read unit)
# rank-k summary cache (mu, Vk, Ck) per (layer, sequence) — query-independent,
# rebuilt only when a new page completes (append-only KV). Cleared on prefill.
# Keyed by (id(layer), sink-block-id): the sink block uniquely identifies a
# sequence's KV within a decode wave, so batch rows never share summaries.
_R8_CACHE = {}


@atexit.register
def _union_dump() -> None:
    if _UNION["b"]:
        print(f"[dynkv_plugin_batch] kvunion inflation |union|/b = "
              f"{_UNION['union'] / _UNION['b']:.3f}", flush=True)
    if _TOPP["heads"]:
        print(f"[dynkv_plugin_batch] topp mean pages/head = "
              f"{_TOPP['kept'] / _TOPP['heads']:.2f} "
              f"(fraction {_TOPP['kept'] / max(1, _TOPP['pages']):.4f}) "
              f"kv-union read fraction = "
              f"{_TOPP['union'] / max(1, _TOPP['kv_pages']):.4f}", flush=True)


def _churn_update(impl, layer, sel) -> None:
    prev = getattr(impl, "_dyn_prev", None)
    cur = sel.bool()
    if prev is not None:
        p = prev
        if p.shape[-1] < cur.shape[-1]:          # cache grew a page
            pad = cur.new_zeros(*cur.shape[:-1], cur.shape[-1] - p.shape[-1])
            p = torch.cat([p, pad], dim=-1)
        inter = (cur & p[..., : cur.shape[-1]]).sum().item()
        tot = cur.sum().item()
        name = getattr(layer, "layer_name", "?")
        d = _CHURN["per_layer"].setdefault(name, {"inter": 0, "tot": 0})
        d["inter"] += inter
        d["tot"] += tot
        _CHURN["steps"] += 1
        _CHURN["inter"] += inter
        _CHURN["tot"] += tot
        if _CHURN["steps"] % 2000 == 0:
            _churn_dump()
    impl._dyn_prev = cur


def _churn_dump() -> None:
    if not (CHURN_PATH and _CHURN["steps"]):
        return
    out = {
        "overall_overlap": _CHURN["inter"] / max(1, _CHURN["tot"]),
        "layer_steps": _CHURN["steps"],
        "per_layer": {k: round(v["inter"] / max(1, v["tot"]), 4)
                      for k, v in sorted(_CHURN["per_layer"].items())},
    }
    try:
        with open(CHURN_PATH, "w") as f:
            json.dump(out, f, indent=1)
    except OSError as e:                     # measurement must never kill a run
        print(f"[dynkv_plugin_batch] churn dump failed: {e}", flush=True)


atexit.register(_churn_dump)


def register() -> None:
    global _APPLIED
    if _APPLIED or os.environ.get("KVCOMP_DYN_DISABLE"):
        return
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

    budget = float(os.environ.get("KVCOMP_DYN_BUDGET", "0.10"))
    win_pages = int(os.environ.get("KVCOMP_DYN_WINDOW_PAGES", "4"))
    # Page-table granularity (D2 in KERNEL_SPEC):
    #   qhead      — independent top-b per (kv-head, query-head)  [default]
    #   kvunion    — per-query-head top-b, UNION within the GQA group; all
    #                heads attend the union (same physical reads as qhead)
    #   kvshared   — one top-b per KV head from group-pooled mass
    #   layershared— one top-b for the whole layer (harness ablation line)
    table_mode = os.environ.get("KVCOMP_DYN_TABLE", "qhead")
    # topp mode: per-head nucleus over EXACT page masses — keep the smallest
    # page set whose coverage (incl. always-attended sinks+window) reaches
    # KVCOMP_DYN_TOPP. Budget becomes per-head adaptive (Lemma-1 error dial).
    topp = float(os.environ.get("KVCOMP_DYN_TOPP", "0.99"))
    # rank-8 low-rank block-mass ESTIMATE as the selector (vs exact logsumexp).
    # pmass = q.mu/sqrt(d) + logsumexp(q~ . c_t / sqrt(d)), q~ = V8^T q, where
    # V8/c_t are the top-8 principal axes/coords of the block's centered keys.
    r8_rank = int(os.environ.get("KVCOMP_DYN_R8", "0"))   # 0 = exact; k>0 = rank-k
    r8_int8 = os.environ.get("KVCOMP_DYN_R8_INT8") == "1"  # int8-quantize the summary
    # Gaussian-MGF quadratic score: page mass ~ q.mu + (1/2P) sum_k sigma_k^2 (V_k.q)^2.
    # Drops the per-key logsumexp; ranks pages by a rank-QUAD_RP 2nd-moment form
    # (needs only sigma^2, not the coords) -> far smaller resident selector.
    score_mode = os.environ.get("KVCOMP_DYN_SCORE", "lse")   # "lse" | "quad"
    quad_rp = int(os.environ.get("KVCOMP_DYN_QUAD_RP", "2"))
    original = FlashAttentionImpl.forward

    def forward(self, layer, query, key, value, kv_cache, attn_metadata,
                output=None, output_scale=None, output_block_scale=None):
        ret = original(self, layer, query, key, value, kv_cache, attn_metadata,
                       output=output, output_scale=output_scale,
                       output_block_scale=output_block_scale)
        m = attn_metadata
        # Bail only on prefill / empty. A pure-decode wave has max_query_len==1
        # and num_actual_tokens == B >= 1 (one new token per sequence); a
        # prefill (or mixed) wave has max_query_len > 1 -> dense path.
        if (m is None or m.max_query_len != 1 or kv_cache.numel() == 0):
            if m is not None and getattr(m, "max_query_len", 1) > 1:
                if r8_rank > 0:
                    _R8_CACHE.clear()            # new request: drop r8 summaries
                if CHURN_PATH:
                    self._dyn_prev = None        # new request: reset churn ref
            return ret
        # --- pure-decode wave: overwrite each sequence with sparse output ---
        for bi in range(m.num_actual_tokens):
            seq_len = int(m.seq_lens[bi])
            n_kv = key.shape[1]                            # from the new-token KV
            d = key.shape[2]
            # Cache layout is configurable: NHD (nb, page, n_kv, d) vs HND
            # (nb, n_kv, page, d) — disambiguate by matching n_kv.
            if kv_cache.shape[3] == n_kv:                  # NHD
                page = kv_cache.shape[2]
                perm = (2, 0, 1, 3)
            else:                                          # HND
                page = kv_cache.shape[3]
                perm = (1, 0, 2, 3)
            n_pages = (seq_len + page - 1) // page
            n_sel_hi = n_pages - win_pages                 # selectable: [1, n_sel_hi)
            if n_sel_hi <= 2:                              # too short: dense is fine
                continue
            bt = m.block_table[bi, :n_pages].long()
            # K/V split dim: (2, nb, ...) through vLLM 0.11; (nb, 2, ...) in 0.24+.
            # num_blocks is always >> 2, so shape[0] == 2 is unambiguous.
            if kv_cache.shape[0] == 2:
                K = kv_cache[0][bt]
                V = kv_cache[1][bt]
            else:
                K = kv_cache[bt, 0]
                V = kv_cache[bt, 1]
            P = K.shape[0]
            Kf = K.permute(*perm).reshape(n_kv, P * page, d)
            Vf = V.permute(*perm).reshape(n_kv, P * page, d)
            H = query.shape[1]
            G = H // n_kv
            q = query[bi].view(n_kv, G, d).to(Kf.dtype)
            logits = torch.einsum("kgd,ktd->kgt", q, Kf).float() * self.scale
            logits[..., seq_len:] = float("-inf")          # cache-page padding
            pm = logits.view(n_kv, G, P, page)
            pmass = torch.logsumexp(pm, dim=-1)            # (n_kv, G, P)
            if r8_rank > 0:
                # rank-k low-rank logsumexp ESTIMATE as the selector. The summary
                # (mu, Vk, c) is query-INDEPENDENT — build it only when a new page
                # completes (n_pages changes); the stale last page is always inside
                # the recent window, so the SELECTABLE region stays exact. Keyed by
                # (layer, sink-block-id) so each sequence gets its own summary.
                lid = (id(layer), int(m.block_table[bi, 0].item()))
                cache = _R8_CACHE.get(lid)
                if cache is None or cache[0] != n_pages:
                    validf = (torch.arange(P * page, device=Kf.device) < seq_len
                              ).view(P, page).to(Kf.dtype)          # (P, page)
                    cnt = validf.sum(1).clamp_min(1.0)
                    Kp = Kf.view(n_kv, P, page, d).float()
                    mu = (Kp * validf[None, :, :, None]).sum(2) / cnt[None, :, None]
                    dc = (Kp - mu[:, :, None, :]) * validf[None, :, :, None]
                    # top-k right singular vecs via the small (page x page) gram +
                    # eigh — far cheaper than a 32x128 SVD per block. dc = U S V^T,
                    # so coords c = U_k S_k and V_k = dc^T U_k / S_k.
                    Gm = torch.matmul(dc, dc.transpose(-1, -2))     # (n_kv,P,page,page)
                    S2, U = torch.linalg.eigh(Gm)                   # ascending eigvals
                    S8 = S2[..., -r8_rank:].clamp_min(1e-10).sqrt() # (n_kv,P,k)
                    U8 = U[..., -r8_rank:]                          # (n_kv,P,page,k)
                    c = U8 * S8[..., None, :]                       # (n_kv,P,page,k) coords
                    Vk = torch.matmul(dc.transpose(-1, -2), U8) / S8[..., None, :]  # (n_kv,P,d,k)
                    if r8_int8:                                     # fake-quant summary to int8
                        def _q8(x):
                            s = (x.abs().amax(-1, keepdim=True) / 127.0).clamp_min(1e-8)
                            return (x / s).round().clamp(-127, 127) * s
                        mu, Vk, c = _q8(mu), _q8(Vk), _q8(c)
                    _R8_CACHE[lid] = (n_pages, mu, Vk, c, validf)
                else:
                    _, mu, Vk, c, validf = cache
                qf = q.float()
                qt = torch.einsum('kpdr,kgd->kpgr', Vk, qf)         # (n_kv,P,G,k)
                qmu = torch.einsum('kpd,kgd->kpg', mu, qf) * self.scale
                if score_mode == "quad":                            # Gaussian-MGF quadratic form
                    rp = min(quad_rp, qt.shape[-1])
                    sig2 = (c[..., :rp] ** 2).sum(2)                # (n_kv,P,rp) centered-key eigvals
                    quad = (sig2[:, :, None, :] * qt[..., :rp] ** 2).sum(-1) \
                        * (self.scale ** 2 / (2.0 * page))          # (n_kv,P,G)
                    pmass = (qmu + quad).permute(0, 2, 1)           # (n_kv,G,P)
                else:
                    tok = torch.einsum('kptr,kpgr->kpgt', c, qt) * self.scale
                    tok = tok.masked_fill(validf[None, :, None, :] == 0, float("-inf"))
                    pmass = (qmu + torch.logsumexp(tok, dim=3)).permute(0, 2, 1)  # (n_kv,G,P)
            sel = pmass[:, :, 1:n_sel_hi]                  # selectable region
            n_selectable = n_sel_hi - 1
            b = max(1, math.ceil(budget * n_selectable))
            keep = torch.zeros(n_kv, G, P, dtype=torch.bool, device=query.device)
            keep[:, :, 0] = True                           # sinks
            keep[:, :, n_sel_hi:] = True                   # recent window
            if b >= n_selectable:
                keep[:, :, 1:n_sel_hi] = True
            elif table_mode == "qhead":
                top = sel.topk(b, dim=-1).indices + 1
                keep.scatter_(-1, top, True)
            elif table_mode == "kvunion":
                top = sel.topk(b, dim=-1).indices          # (n_kv, G, b)
                um = torch.zeros(n_kv, n_selectable, dtype=torch.bool,
                                 device=query.device)
                um.scatter_(-1, top.reshape(n_kv, G * b), True)
                keep[:, :, 1:n_sel_hi] |= um.unsqueeze(1)
                _UNION["union"] += int(um.sum())
                _UNION["b"] += n_kv * b
            elif table_mode == "kvshared":
                gsel = torch.logsumexp(sel, dim=1)         # (n_kv, S) group mass
                top = gsel.topk(b, dim=-1).indices + 1     # (n_kv, b)
                keep.scatter_(-1, top.unsqueeze(1).expand(n_kv, G, b), True)
            elif table_mode == "topp":
                probs = torch.softmax(pmass, dim=-1)       # (n_kv, G, P)
                selp = probs[:, :, 1:n_sel_hi]
                always = 1.0 - selp.sum(-1)                # sinks + window mass
                need = (topp - always).clamp_min(0.0)      # residual coverage
                sp, idx = selp.sort(dim=-1, descending=True)
                before = sp.cumsum(-1) - sp                # coverage before page
                keep_sorted = before < need.unsqueeze(-1)
                um = torch.zeros_like(keep_sorted)
                um.scatter_(-1, idx, keep_sorted)
                keep[:, :, 1:n_sel_hi] |= um
                _TOPP["kept"] += int(um.sum())
                _TOPP["heads"] += um.shape[0] * um.shape[1]
                _TOPP["pages"] += um.shape[0] * um.shape[1] * n_selectable
                kvu = um.any(dim=1)                        # per-KV-head union
                _TOPP["union"] += int(kvu.sum())
                _TOPP["kv_pages"] += kvu.shape[0] * n_selectable
            elif table_mode == "transfer":
                # conserved-TOTAL reallocation: pool all (kv,g,page) softmax masses
                # and take the GLOBAL top-(n_kv*G*b) — EXACTLY the fixed kvunion
                # pre-union budget — so peaked heads are starved and diffuse heads
                # fed at NO extra total. Union per KV-head (same read unit).
                selp = torch.softmax(pmass, dim=-1)[:, :, 1:n_sel_hi]   # (n_kv,G,S)
                total = n_kv * G * b                          # == kvunion pre-union budget
                flat = selp.reshape(-1)
                kk = min(total, flat.numel())
                thr = torch.topk(flat, kk).values[-1] if kk > 0 else float("inf")
                um = (selp >= thr).any(dim=1)                 # (n_kv,S) union per KV-head
                keep[:, :, 1:n_sel_hi] |= um.unsqueeze(1)
                _UNION["union"] += int(um.sum()); _UNION["b"] += n_kv * b
            elif table_mode == "layershared":
                lsel = torch.logsumexp(sel.reshape(n_kv * G, -1), dim=0)  # (S,)
                mask = torch.zeros(n_selectable, dtype=torch.bool,
                                   device=query.device)
                mask[lsel.topk(b).indices] = True
                keep[:, :, 1:n_sel_hi] |= mask
            else:
                raise ValueError(f"unknown KVCOMP_DYN_TABLE={table_mode!r}")
            if CHURN_PATH:
                _churn_update(self, layer, keep[:, :, 1:n_sel_hi])
            tokmask = keep.unsqueeze(-1).expand(-1, -1, -1, page).reshape(n_kv, G, P * page)
            logits = logits.masked_fill(~tokmask, float("-inf"))
            attn = torch.softmax(logits, dim=-1)
            out = torch.einsum("kgt,ktd->kgd", attn, Vf.float())
            output[bi].copy_(out.reshape(output[bi].shape).to(output.dtype))
        return ret

    FlashAttentionImpl.forward = forward
    _APPLIED = True
    print(f"[dynkv_plugin_batch] ACTIVE budget={budget} window_pages={win_pages}",
          flush=True)
