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


_TAN_CACHE: dict = {}
_TAN = {"in": 0, "tot": 0}


def _tan_dump() -> None:
    if _TAN["tot"]:
        print(f"[dynkv_tangent] shortlist containment "
              f"{_TAN['in']/_TAN['tot']:.4f} over {_TAN['tot']} units",
              flush=True)


def _tan_kmeans(X: "torch.Tensor", m: int, iters: int = 6) -> "torch.Tensor":
    n = X.shape[0]
    if n <= m:
        return X.clone()
    idx = torch.linspace(0, n - 1, m, device=X.device).long()
    C = X[idx].clone()
    for _ in range(iters):
        asg = torch.cdist(X, C).argmin(-1)
        for j in range(m):
            sel = asg == j
            if sel.any():
                C[j] = X[sel].mean(0)
    return C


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
    # rki4 (paper method): int4-BASIS fake-quant of the rank-k summary.
    # Vk per-COLUMN int4 (scale absmax/7, round, clamp -8..7), C int8 per-token
    # (absmax/127), mu int8 per-page (absmax/127); all scales bf16-rounded
    # before dequant. Matches src/locks/selection/rki4_build._rki4_write /
    # LOCKS-test2 build_summary op-for-op (dequantized here for the accuracy
    # gate; the packed kernel lives in src/locks). Takes precedence over
    # KVCOMP_DYN_R8_INT8 when both are set; default OFF (byte-identical).
    r8_int4v = os.environ.get("KVCOMP_DYN_R8_INT4V") == "1"
    # svfold (TENSOR-ELIGIBLE rki4): identical rank-8 method, quantization
    # ORDER changed. Fold the per-COLUMN int4 basis scale vsc[r] INTO the
    # coordinates c (Cf = c * vsc), requantize Cf int8 per-token, and DROP the
    # stored vsc; the basis Vk becomes PURE int4 codes. Score reconstruction
    # becomes csc[t] * (sum_r Cf_int[t,r] * (Vk_codes[:,r].q)) = one per-token
    # outer scale x an integer dot (tensor-core-eligible), mathematically the
    # same as rki4's c[t,r]*(vsc[r]*Vk_codes[:,r].q). Mirrors the validated
    # scratch_gqa/svv_ablation.py svfold arm. Requires the rank-k path
    # (KVCOMP_DYN_R8>0); takes precedence over KVCOMP_DYN_R8_INT4V.
    r8_svfold = os.environ.get("KVCOMP_DYN_R8_SVFOLD") == "1"
    # Gaussian-MGF quadratic score: page mass ~ q.mu + (1/2P) sum_k sigma_k^2 (V_k.q)^2.
    # Drops the per-key logsumexp; ranks pages by a rank-QUAD_RP 2nd-moment form
    # (needs only sigma^2, not the coords) -> far smaller resident selector.
    score_mode = os.environ.get("KVCOMP_DYN_SCORE", "lse")   # "lse" | "quad"
    quad_rp = int(os.environ.get("KVCOMP_DYN_QUAD_RP", "2"))
    # FIXED per-(query-head) selected-page budget (baselines table on the
    # tokens/unit axis). ADDITIVE + OFF by default (0): when >0 it overrides the
    # fractional `budget` with a constant b pages/head (b*page tokens/unit of
    # SELECTION; sinks+window are always-kept on top -> report achieved total).
    fixb = int(os.environ.get("KVCOMP_DYN_FIXB", "0"))
    # TANGENT proposer (E19/E20): per-page tangent planes of the convex LSE
    # field probed at k-means prototypes of the LIVE decode queries
    # (streaming). Selection becomes propose-(SL*b) via tangents -> EXACT
    # rescore within the shortlist (pmass outside masked to -inf) -> the
    # existing table modes pick top-b. Simulates the memory lane exactly:
    # pages outside the shortlist are invisible to selection.
    tan_m = int(os.environ.get("KVCOMP_DYN_TANGENT", "0"))    # 0 = off
    tan_sl = float(os.environ.get("KVCOMP_DYN_SL", "2.0"))    # shortlist x b
    tan_refresh = int(os.environ.get("KVCOMP_DYN_TREFRESH", "64"))
    tan_int8 = os.environ.get("KVCOMP_DYN_TAN_INT8", "1") == "1"
    tan_qbuf = int(os.environ.get("KVCOMP_DYN_TAN_QBUF", "512"))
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
                if tan_m > 0:
                    _TAN_CACHE.clear()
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
                    if r8_svfold:           # svfold: fold vsc into c, Vk = pure int4 codes
                        # per-COLUMN int4 basis scale over the d-axis (dim 2)
                        vs = (Vk.abs().amax(2, keepdim=True) / 7.0).clamp_min(1e-8)  # (n_kv,P,1,k)
                        Vk = (Vk / vs).round().clamp(-8, 7)     # PURE int4 codes (no dequant scale)
                        # fold column scale vsc[r] into the coords: vs' "1" (d-slot)
                        # broadcasts over c's page dim, so cf[...,t,r] = c[...,t,r]*vsc[r]
                        cf = c * vs                             # (n_kv,P,page,k)
                        cs = (cf.abs().amax(-1, keepdim=True) / 127.0).clamp_min(1e-8)
                        c = (cf / cs).round().clamp(-127, 127) * cs.to(torch.bfloat16).float()
                        ms = (mu.abs().amax(-1, keepdim=True) / 127.0).clamp_min(1e-8)
                        mu = (mu / ms).round().clamp(-127, 127) * ms.to(torch.bfloat16).float()
                    elif r8_int4v:          # rki4: int4 basis + int8 C/mu, bf16 scales
                        vs = (Vk.abs().amax(2, keepdim=True) / 7.0).clamp_min(1e-8)
                        Vk = (Vk / vs).round().clamp(-8, 7) * vs.to(torch.bfloat16).float()
                        cs = (c.abs().amax(-1, keepdim=True) / 127.0).clamp_min(1e-8)
                        c = (c / cs).round().clamp(-127, 127) * cs.to(torch.bfloat16).float()
                        ms = (mu.abs().amax(-1, keepdim=True) / 127.0).clamp_min(1e-8)
                        mu = (mu / ms).round().clamp(-127, 127) * ms.to(torch.bfloat16).float()
                    elif r8_int8:                                   # fake-quant summary to int8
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
            if tan_m > 0:
                lid_t = (id(layer), int(m.block_table[bi, 0].item()))
                st = _TAN_CACHE.get(lid_t)
                qf32 = q.float()
                if st is None:
                    st = dict(qbuf=[], n=-1, step=0, Z=None, c=None, g=None)
                    _TAN_CACHE[lid_t] = st
                st["qbuf"].append(qf32.detach().clone())
                if len(st["qbuf"]) > tan_qbuf:
                    st["qbuf"] = st["qbuf"][-tan_qbuf:]
                st["step"] += 1
                if (st["Z"] is None or st["n"] != n_pages
                        or st["step"] % tan_refresh == 0):
                    QB = torch.cat(st["qbuf"], dim=1)          # (n_kv, N*G, d)
                    Z = torch.stack([_tan_kmeans(QB[k], tan_m)
                                     for k in range(n_kv)])    # (n_kv, mm, d)
                    Kp4 = Kf.float().view(n_kv, P, page, d)
                    scz = torch.einsum("kmd,kptd->kmpt", Z, Kp4) * self.scale
                    vmask = (torch.arange(P * page, device=Kf.device)
                             < seq_len).view(P, page)
                    scz = scz.masked_fill(~vmask[None, None], float("-inf"))
                    cz = torch.logsumexp(scz, -1)              # (n_kv, mm, P)
                    w = torch.softmax(scz, -1).nan_to_num(0.0)
                    gz = torch.einsum("kmpt,kptd->kmpd", w, Kp4) * self.scale
                    if tan_int8:
                        s8 = (gz.abs().amax(-1, keepdim=True) / 127.0
                              ).clamp_min(1e-12)
                        gz = (gz / s8).round().clamp(-127, 127) * s8
                    st.update(Z=Z, c=cz, g=gz, n=n_pages)
                Z, cz, gz = st["Z"], st["c"], st["g"]
                dqt = qf32[:, :, None, :] - Z[:, None]         # (n_kv,G,mm,d)
                aff = cz[:, None] + torch.einsum("kmpd,kgmd->kgmp", gz, dqt)
                est = aff.amax(2)                              # (n_kv, G, P)
                n_selectable_t = n_sel_hi - 1
                if fixb > 0:
                    b_t = min(fixb, n_selectable_t)
                else:
                    b_t = max(1, math.ceil(budget * n_selectable_t))
                slb = min(n_selectable_t, max(b_t, int(math.ceil(tan_sl * b_t))))
                if slb < n_selectable_t:
                    ssel = est[:, :, 1:n_sel_hi]
                    smask = torch.zeros_like(ssel, dtype=torch.bool)
                    smask.scatter_(-1, ssel.topk(slb, dim=-1).indices, True)
                    exact_top = pmass[:, :, 1:n_sel_hi].topk(
                        b_t, dim=-1).indices
                    _TAN["in"] += int(smask.gather(-1, exact_top).sum())
                    _TAN["tot"] += exact_top.numel()
                    pmass[:, :, 1:n_sel_hi] = pmass[:, :, 1:n_sel_hi
                        ].masked_fill(~smask, float("-inf"))
            sel = pmass[:, :, 1:n_sel_hi]                  # selectable region
            n_selectable = n_sel_hi - 1
            if fixb > 0:
                b = min(fixb, n_selectable)                # fixed tokens/unit axis
            else:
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
            elif table_mode == "nrm":
                # nrm kv-shared GQA combine: fold the G query heads of each KV
                # group into ONE per-(kv-head,page) score C[p] = sum_g exp(S[g,p]
                # - max_p S[g,p]) over the selectable middle, take top-b ONCE, and
                # share it across the group. Matches src/lse decode.py / LOCKS-Fast
                # nrm (the reasoning-lossless reference); reads = b pages/kv-head.
                hmax = sel.amax(dim=-1, keepdim=True)       # (n_kv,G,1) per-head max
                C = torch.exp(sel - hmax).sum(dim=1)        # (n_kv, S) sum over G
                top = C.topk(b, dim=-1).indices + 1         # (n_kv, b) into full range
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
    if tan_m > 0:
        atexit.register(_tan_dump)
    print(f"[dynkv_plugin_batch] ACTIVE budget={budget} window_pages={win_pages} "
          f"fixb={fixb} score={score_mode} table={table_mode} "
          f"r8={r8_rank} r8_int8={int(r8_int8)} r8_int4v={int(r8_int4v)} "
          f"r8_svfold={int(r8_svfold)} "
          f"tangent={tan_m} sl={tan_sl} trefresh={tan_refresh} "
          f"tan_int8={tan_int8}",
          flush=True)
