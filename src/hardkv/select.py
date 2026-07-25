"""HARD-KV head-adaptive Top-p SELECTION in pure torch (per (layer, kv-head)).

Faithful to baselines/HARDInfer/src/artifacts/nanovllm_HARD/cache_mngr/
vanilla_topp.py::VanillaToppKV.update_kv (the if_fake_compress path, clean union
semantics) and snapKV_topp.py::SnapKV.update_kv (adds a max_pool1d(kernel) over
the key axis + per-kv-head temperature calibration, search.py::gradient_descent_T
== the paper's "Logits Calibration"). GQA scoring == utils.py::
compute_attention_scores (pooling="max" over the query group). We reimplement
flashinfer.sampling.top_p_renorm_probs' nucleus in torch (nucleus_mask below,
parity-gated in test_parity.py).

Reference union (vanilla_topp.py:98-113):
  attn_cache = softmax(maxpool_group(q.k/sqrt(d)), dim=-1).mean(over obs window)
  selected  = (top_p_renorm(attn_cache, p) > 0)                    # nucleus
  selected |= top-k(attn_cache, layer_budget)                      # floor
  selected[:sink] = True ; selected[-window:] = True               # boundaries
Then num_blocks_head = min(|selected|, upper_budget) (*_rewrite.py:164-166): if
the union overshoots the cap we keep the top `upper_budget` by attn_cache.

All indices are token positions in [0, L) over the CURRENT cache (prefill + all
generated so far). Returns a boolean keep mask [n_kv, L].
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def nucleus_mask(probs: torch.Tensor, p: float) -> torch.Tensor:
    """Boolean mask of the top-p nucleus, matching flashinfer.sampling.
    top_p_renorm_probs (renorm>0). probs [..., L] sum ~1 along -1.

    Nucleus = the smallest set of highest-prob tokens whose cumulative mass
    reaches p (the crossing token is INCLUDED). Equivalent to keeping token at
    sorted rank i iff the cumulative mass strictly BEFORE it is < p.
    """
    sp, idx = torch.sort(probs, dim=-1, descending=True)
    csum = sp.cumsum(dim=-1)
    keep_sorted = (csum - sp) < p                    # exclusive-prefix < p
    keep_sorted[..., 0] = True                       # always keep the argmax
    keep = torch.zeros_like(keep_sorted)
    keep.scatter_(-1, idx, keep_sorted)
    return keep


@torch.no_grad()
def attn_importance(q_window: torch.Tensor, keys: torch.Tensor, *,
                    metric: str = "vanilla", kernel_size: int = 7,
                    temperature: torch.Tensor | None = None) -> torch.Tensor:
    """Per-(kv-head, token) importance score attn_cache [n_kv, L] (sums ~1/L-row).

    q_window [n_kv, G, W, d] : last W decode queries, per GQA group head.
    keys     [n_kv, L, d]    : all cached keys for this (layer, seq).
    metric   'vanilla' | 'snapkv'. snapkv max-pools the logits over the key axis
             (kernel_size) and divides by a per-kv-head temperature before softmax
             (Logits Calibration). temperature [n_kv] (or None => 1.0).
    """
    n_kv, G, W, d = q_window.shape
    L = keys.shape[1]
    scale = 1.0 / math.sqrt(d)
    # [n_kv, G, W, L] = q.k ; MAX over the GQA group (compute_attention_scores
    # pooling="max", utils.py:482-483).
    logits = torch.einsum("hgwd,hld->hgwl", q_window.float(), keys.float()) * scale
    logits = logits.max(dim=1).values                        # [n_kv, W, L]
    if metric == "snapkv":
        if temperature is not None:
            logits = logits / temperature.view(n_kv, 1, 1).clamp_min(1e-3)
        pad = kernel_size // 2
        logits = F.max_pool1d(logits, kernel_size=kernel_size, padding=pad,
                              stride=1)[..., :L]              # SnapKV pooling
    probs = torch.softmax(logits, dim=-1)                    # over keys
    attn_cache = probs.mean(dim=1)                           # mean over W queries
    return attn_cache                                        # [n_kv, L]


def fit_temperature(q_window: torch.Tensor, keys: torch.Tensor, *,
                    p_attn: float, kernel_size: int = 7,
                    iters: int = 50, lr: float = 1e-2) -> torch.Tensor:
    """Per-kv-head temperature T (Logits Calibration, search.py::gradient_descent_T)
    fit so the max-pooled top-p nucleus keeps ~p_attn of the RAW-softmax nucleus
    mass. Returns T [n_kv]. Only used by the 'snapkv' metric.

    The paged Q/K are vLLM inference-mode tensors (cannot be saved for backward),
    so we materialize NORMAL copies with inference_mode disabled before the Adam
    loop -- mirrors gradient_descent_T (search.py:155-198, max_iters=50)."""
    n_kv, G, W, d = q_window.shape
    L = keys.shape[1]
    scale = 1.0 / math.sqrt(d)
    pad = kernel_size // 2
    with torch.inference_mode(False):
        q = torch.empty(q_window.shape, dtype=torch.float32, device=q_window.device)
        k = torch.empty(keys.shape, dtype=torch.float32, device=keys.device)
        q.copy_(q_window); k.copy_(keys)
        with torch.no_grad():
            logits = torch.einsum("hgwd,hld->hgwl", q, k) * scale
            raw = logits.max(dim=1).values.reshape(-1, L)     # [n_kv*W, L]
            # oracle: #tokens the RAW nucleus keeps (count_topp_selected, search.py:148)
            n_oracle = nucleus_mask(torch.softmax(raw, dim=-1), p_attn).sum(-1).float()
            ar = torch.arange(L, device=raw.device)
            mask = (ar.view(1, -1) < n_oracle.view(-1, 1)).float()
        T = torch.full((n_kv,), 0.5, device=raw.device, requires_grad=True)
        opt = torch.optim.Adam([T], lr=lr)
        with torch.enable_grad():
            for _ in range(iters):
                Tr = T.clamp(1e-3, 10.0).view(n_kv, 1).repeat(1, W).reshape(-1, 1)
                scaled = raw / Tr
                scaled = F.max_pool1d(scaled.unsqueeze(1), kernel_size=kernel_size,
                                      padding=pad, stride=1)[..., :L].squeeze(1)
                scaled = scaled - scaled.amax(-1, keepdim=True)
                probs = torch.softmax(scaled, dim=-1)
                mass = (probs * mask).sum(-1)
                loss = ((mass - p_attn) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    T.clamp_(1e-3, 10.0)
    return T.detach().clamp(1e-3, 10.0)


@torch.no_grad()
def select_keep(attn_cache: torch.Tensor, *, layer_budget: int, upper_budget: int,
                p_attn: float, sink_size: int, window_size: int) -> torch.Tensor:
    """The HARD-KV union + cap, per kv-head. attn_cache [n_kv, L] -> keep bool
    [n_kv, L]. Reproduces vanilla_topp.py:98-113 + the *_rewrite.py cap 164-166."""
    n_kv, L = attn_cache.shape
    keep = nucleus_mask(attn_cache, p_attn)                  # adaptive nucleus
    k = min(max(0, layer_budget), L)
    if k > 0:                                                # fixed budget FLOOR
        topk_idx = attn_cache.topk(k, dim=-1).indices
        keep.scatter_(-1, topk_idx, True)
    if sink_size > 0:
        keep[:, :min(sink_size, L)] = True                  # attention sink
    if window_size > 0:
        keep[:, max(0, L - window_size):] = True            # local window
    # cap: if the union overshoots upper_budget, keep the top `upper_budget` by
    # score (num_blocks_head = min(count, upper_budget)). Boundaries win ties by
    # a +inf score bump so sink/window are never dropped by the cap.
    if upper_budget > 0 and int(keep.sum(-1).max()) > upper_budget:
        score = attn_cache.clone()
        if sink_size > 0:
            score[:, :min(sink_size, L)] = float("inf")
        if window_size > 0:
            score[:, max(0, L - window_size):] = float("inf")
        score = score.masked_fill(~keep, float("-inf"))     # only among kept
        cap = min(upper_budget, L)
        cap_idx = score.topk(cap, dim=-1).indices
        capped = torch.zeros_like(keep)
        capped.scatter_(-1, cap_idx, True)
        keep = capped
    return keep


@torch.no_grad()
def hardkv_select(q_window: torch.Tensor, keys: torch.Tensor, *, layer_budget: int,
                  upper_budget: int, p_attn: float, sink_size: int,
                  window_size: int, metric: str = "vanilla", kernel_size: int = 7,
                  temperature: torch.Tensor | None = None) -> torch.Tensor:
    """End-to-end HARD-KV keep mask [n_kv, L] from raw queries + keys."""
    attn_cache = attn_importance(q_window, keys, metric=metric,
                                 kernel_size=kernel_size, temperature=temperature)
    return select_keep(attn_cache, layer_budget=layer_budget,
                       upper_budget=upper_budget, p_attn=p_attn,
                       sink_size=sink_size, window_size=window_size)
