"""vLLM general-plugin: paper-faithful Quest decode-time page selection.

Quest (Tang et al. 2024, "Quest: Query-Aware Sparsity for Efficient Long-Context
LLM Inference", arXiv:2406.10774) is decode-time, query-aware page selection over
the FULL retained KV cache (NOT eviction: a page skipped at step t is available
at t+1). The page criticality estimator is the channel-wise min/max KEY ENVELOPE:

  * partition the KV sequence into pages of P tokens (Quest default P=16);
  * per page j keep the element-wise min m_j and max M_j of the page's post-RoPE
    keys: m_{j,d} = min_i K_{i,d}, M_{j,d} = max_i K_{i,d};
  * given the current-step query q (PER QUERY HEAD), the page upper-bound score is
    hat_s_j = sum_d max(q_d M_{j,d}, q_d m_{j,d}) = <relu(q), M_j> + <min(q,0), m_j>
    (the largest q.k the page's channel bounding box can produce);
  * select the top-K pages by hat_s_j and attend ONLY the tokens in those pages
    (exact softmax over the selected tokens). Nothing is evicted.

This is the SAME math as the verified pure-torch reference in
packaging/kvpress_quest/quest_press.py (build_page_envelope / quest_page_scores /
quest_num_pages / quest_select); a unit test asserts this plugin's per-row
score+select equals that reference on synthetic keys.

FAITHFUL DECISIONS (from the official quest_attention.py, mirrored here):
  * PER QUERY HEAD selection: each of the G query heads in a GQA group scores and
    top-K's independently against its kv-head's shared page envelope.
  * NO forced sink / local window / current page. The only forcing is the top-K
    floor K >= max(min_pages, budget_pages) (min_pages default 3). The current
    (partial) page competes on its own envelope score like any other page.
  * FIRST `dense_layers` DECODER LAYERS RUN DENSE (quest_attention.py:84,
    layer_id < 2). Default dense_layers=2.
  * query/key are POST-RoPE (and post-QK-norm for Qwen3/Gemma3) — exactly what
    vLLM stores in the paged cache and passes to forward.
  * the selection score is NOT scaled by sqrt(d) (ranking-invariant; matches the
    official code, which scales only the real attn_weights).

MECHANISM (identical pattern to dynkv_plugin.py, the LOCKS correctness plugin):
monkeypatch FlashAttentionImpl.forward. The ORIGINAL dense forward runs first
(writes the new token's KV into the paged cache and computes the dense output);
then on a PURE-decode wave (max_query_len == 1) we recompute each row's output
with Quest top-K page selection and overwrite it in place. Prefill and any mixed
(max_query_len > 1) wave run dense, exactly like Quest keeps prefill dense.

This costs a redundant dense pass per decode step (~2x decode compute) — we do NOT
measure Quest latency (accuracy-faithful baseline only), and the win over the
HF/kvpress path is vLLM CONTINUOUS BATCHING, not per-step speed. Requires
enforce_eager=True (data-dependent top-K is not cudagraph-capturable); works with
max_num_seqs > 1 (the decode-wave loop overwrites every batch row).

Page size is DECOUPLED from the engine KV block size: the contiguous post-RoPE key
sequence is re-paged into Quest pages of KVCOMP_QUEST_PAGE tokens, so Quest's
P=16 is exact regardless of --block-size.

Config via env (read at plugin load; set BEFORE constructing LLM):
  KVCOMP_QUEST_DISABLE=1        -> plugin inert (FullKV reference line)
  KVCOMP_QUEST_BUDGET=256       -> Quest token budget B (K = min(max(min_pages,
                                   min(seq_len,B)//P), n_pages) pages/head)
  KVCOMP_QUEST_BUDGET_PAGES=8   -> fixed K pages/head (overrides BUDGET; the
                                   matched-B baseline axis; B = P * pages)
  KVCOMP_QUEST_PAGE=16          -> page size P
  KVCOMP_QUEST_MIN_PAGES=3      -> Quest hard top-K floor
  KVCOMP_QUEST_DENSE_LAYERS=2   -> leading dense decoder layers
"""
from __future__ import annotations

import atexit
import os
import re

import torch

_APPLIED = False
_DBG = {}
# achieved-budget accounting (pages kept / (kv-head, query-head) units), the
# honest tokens-per-unit axis for the baseline table.
_ACC = {"pages": 0, "units": 0, "tok": 0}


@atexit.register
def _acc_dump() -> None:
    if _ACC["units"]:
        print(f"[quest_plugin] achieved pages/head = "
              f"{_ACC['pages'] / _ACC['units']:.3f} "
              f"tokens/head = {_ACC['tok'] / _ACC['units']:.2f}", flush=True)


def _layer_index(layer) -> int:
    """Decoder layer index from vLLM's layer_name (e.g. 'model.layers.5.self_attn.attn').
    Returns a large sentinel if unparseable (so it is NOT treated as a dense
    leading layer)."""
    name = getattr(layer, "layer_name", "") or ""
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else 1 << 30


def quest_num_pages_k(seq_len, budget, budget_pages, qp, min_pages, n_qp):
    """K = pages Quest selects. budget_pages (fixed K) overrides the token
    budget. Mirrors quest_press.quest_num_pages (with the budget_pages branch)."""
    if budget_pages is not None:
        return min(max(min_pages, budget_pages), n_qp)
    eff = min(seq_len, budget)
    return min(max(min_pages, eff // qp), n_qp)


def quest_keep_pages(Kreal, q, budget, budget_pages, qp, min_pages):
    """Per-(kv-head, query-head) Quest page keep-mask over a real (unpadded)
    post-RoPE key sequence. THE selection core, shared by the plugin forward and
    the parity test; bitwise-equal to packaging/kvpress_quest/quest_press.py
    (build_page_envelope + quest_page_scores + quest_num_pages + quest_select).

    Kreal : (n_kv, seq_len, d) post-RoPE keys, real tokens only (incl. current).
    q     : (n_kv, G, d) post-RoPE queries.
    Returns keep : (n_kv, G, n_qp) bool, and k_pages (int).
    """
    n_kv, seq_len, d = Kreal.shape
    G = q.shape[1]
    n_qp = (seq_len + qp - 1) // qp
    padn = n_qp * qp - seq_len
    Kr = Kreal.float()
    if padn:
        k_for_max = torch.cat([Kr, Kr.new_full((n_kv, padn, d), float("-inf"))], dim=1)
        k_for_min = torch.cat([Kr, Kr.new_full((n_kv, padn, d), float("inf"))], dim=1)
    else:
        k_for_max = k_for_min = Kr
    M = k_for_max.view(n_kv, n_qp, qp, d).amax(dim=2)     # (n_kv, n_qp, d)
    mn = k_for_min.view(n_kv, n_qp, qp, d).amin(dim=2)
    qf = q.float()
    scores = (torch.einsum("kgd,kpd->kgp", qf.clamp_min(0.0), M)
              + torch.einsum("kgd,kpd->kgp", qf.clamp_max(0.0), mn))  # (n_kv, G, n_qp)
    k_pages = quest_num_pages_k(seq_len, budget, budget_pages, qp, min_pages, n_qp)
    keep = torch.zeros(n_kv, G, n_qp, dtype=torch.bool, device=Kreal.device)
    keep.scatter_(-1, scores.topk(k_pages, dim=-1).indices, True)
    return keep, k_pages


def register() -> None:
    global _APPLIED
    if _APPLIED or os.environ.get("KVCOMP_QUEST_DISABLE"):
        return
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl

    budget = int(os.environ.get("KVCOMP_QUEST_BUDGET", "256"))
    budget_pages_env = os.environ.get("KVCOMP_QUEST_BUDGET_PAGES", "")
    budget_pages = int(budget_pages_env) if budget_pages_env else None
    qp = int(os.environ.get("KVCOMP_QUEST_PAGE", "16"))          # Quest page size P
    min_pages = int(os.environ.get("KVCOMP_QUEST_MIN_PAGES", "3"))
    dense_layers = int(os.environ.get("KVCOMP_QUEST_DENSE_LAYERS", "2"))
    original = FlashAttentionImpl.forward

    def forward(self, layer, query, key, value, kv_cache, attn_metadata,
                output=None, output_scale=None, output_block_scale=None):
        ret = original(self, layer, query, key, value, kv_cache, attn_metadata,
                       output=output, output_scale=output_scale,
                       output_block_scale=output_block_scale)
        m = attn_metadata
        # Only PURE-decode waves are sparsified (Quest keeps prefill + multi-token
        # forwards dense). A pure-decode wave has max_query_len == 1.
        if m is None or m.max_query_len != 1 or kv_cache.numel() == 0:
            return ret
        # First `dense_layers` decoder layers run dense (Quest: layer_id < 2).
        if _layer_index(layer) < dense_layers:
            return ret

        for bi in range(m.num_actual_tokens):
            seq_len = int(m.seq_lens[bi])
            n_kv = key.shape[1]
            d = key.shape[2]
            # Cache layout: NHD (nb, page, n_kv, d) vs HND (nb, n_kv, page, d) —
            # disambiguate by matching n_kv (same trick as dynkv_plugin).
            if kv_cache.shape[3] == n_kv:                  # NHD
                page = kv_cache.shape[2]
                perm = (2, 0, 1, 3)
            else:                                          # HND
                page = kv_cache.shape[3]
                perm = (1, 0, 2, 3)
            n_pages = (seq_len + page - 1) // page
            bt = m.block_table[bi, :n_pages].long()
            # K/V split dim: (2, nb, ...) <=0.11 vs (nb, 2, ...) 0.24+.
            if kv_cache.shape[0] == 2:
                K = kv_cache[0][bt]
                V = kv_cache[1][bt]
            else:
                K = kv_cache[bt, 0]
                V = kv_cache[bt, 1]
            P = K.shape[0]
            Kf = K.permute(*perm).reshape(n_kv, P * page, d)   # true token order
            Vf = V.permute(*perm).reshape(n_kv, P * page, d)
            H = query.shape[1]
            G = H // n_kv
            q = query[bi].view(n_kv, G, d).to(Kf.dtype)

            # --- re-page the contiguous post-RoPE key sequence into Quest pages
            #     of qp tokens (decoupled from the engine block size) + select ---
            n_qp = (seq_len + qp - 1) // qp                # Quest pages
            if quest_num_pages_k(seq_len, budget, budget_pages, qp,
                                 min_pages, n_qp) >= n_qp:  # keep-all == dense
                continue
            keep, kdbg = quest_keep_pages(Kf[:, :seq_len, :], q, budget,
                                       budget_pages, qp, min_pages)  # (n_kv,G,n_qp)
            if os.environ.get("KVCOMP_QUEST_KEEPALL"):   # recompute-vs-dense gate
                keep = torch.ones(n_kv, G, n_qp, dtype=torch.bool, device=query.device)
            if os.environ.get("KVCOMP_QUEST_KEEP1"):     # keep ONLY page 0 (no needle)
                keep = torch.zeros(n_kv, G, n_qp, dtype=torch.bool, device=query.device)
                keep[:, :, 0] = True
            if os.environ.get("KVCOMP_QUEST_DEBUG") and bi == 0 \
                    and _layer_index(layer) == 2 and not _DBG.get("done"):
                _DBG["done"] = 1
                kf = keep.reshape(n_kv * G, n_qp)          # (H, n_qp), H=32 query heads
                for h in range(min(4, kf.shape[0])):
                    print(f"[quest_dbg] L2 h{h} k={kdbg} n_qp={n_qp} "
                          f"sel={sorted(kf[h].nonzero().flatten().tolist())}", flush=True)
                union = kf.any(0).nonzero().flatten().tolist()
                print(f"[quest_dbg] L2 UNION over {kf.shape[0]} heads: "
                      f"{len(union)}/{n_qp} pages covered = "
                      f"{100*len(union)/n_qp:.1f}% of context", flush=True)

            # --- exact softmax over the selected pages' tokens ---
            logits = torch.einsum("kgd,ktd->kgt", q, Kf).float() * self.scale
            logits[..., seq_len:] = float("-inf")               # cache-page padding
            sel_tok = torch.zeros(n_kv, G, P * page, dtype=torch.bool,
                                  device=query.device)
            sel_tok[:, :, :seq_len] = keep.repeat_interleave(qp, dim=2)[:, :, :seq_len]
            _rec = os.environ.get("KVCOMP_QUEST_RECALL") and bi == 0 and _DBG.get("rc", 0) < 6
            if _rec:
                _DBG["rc"] = _DBG.get("rc", 0) + 1
                dense_w = torch.softmax(logits, dim=-1)         # dense weights (pre-mask)
                mass = (dense_w * sel_tok).sum(-1)
                out_dense = torch.einsum("kgt,ktd->kgd", dense_w, Vf.float())
            logits = logits.masked_fill(~sel_tok, float("-inf"))
            attn = torch.softmax(logits, dim=-1)
            out = torch.einsum("kgt,ktd->kgd", attn, Vf.float())
            if _rec:
                reld = ((out - out_dense).abs().max()
                        / (out_dense.abs().max() + 1e-6)).item()
                print(f"[quest_recall] L{_DBG['rc']} budget={budget} k={kdbg} "
                      f"sel_tok/head={int(sel_tok[0,0].sum())} "
                      f"mass mean={mass.mean().item():.4f} min={mass.min().item():.4f} "
                      f"out_vs_dense_reldiff={reld:.4f}", flush=True)
            output[bi].copy_(out.reshape(output[bi].shape).to(output.dtype))

            _ACC["pages"] += int(keep.sum())
            _ACC["tok"] += int(sel_tok.sum())
            _ACC["units"] += n_kv * G
        return ret

    FlashAttentionImpl.forward = forward
    _APPLIED = True
    bp = budget_pages if budget_pages is not None else f"{budget}tok"
    print(f"[quest_plugin] ACTIVE budget={bp} page={qp} min_pages={min_pages} "
          f"dense_layers={dense_layers}", flush=True)
