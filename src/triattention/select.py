"""TriAttention trigonometric key scoring + per-(KV-head) top-k, in pure torch.

Byte-faithful to the official K_rot scorer
baselines/TriAttention/triattention/vllm/core/scoring.py::compute_scores_pytorch
(and algebraically identical to the K_unrot form
methods/pruning_utils.py::score_keys_for_round -- the two are the same function
of distance t-p; see that file's docstring). Because vLLM stores keys AFTER RoPE
(K_rot = K_unrot * e^{i p omega}), the per-key position p is baked in and the phase
depends only on the query side t = round_start + offset:

    prod = q_mean_complex * conj(K_rot)                          # per (kv-head, key, freq)
    trig_o = sum_f freq_scale_sq[f] * ( Re(prod)[f]*cos(t_o*omega[f])
                                        - Im(prod)[f]*sin(t_o*omega[f]) )
    score  = agg_o(trig_o) + sum_f freq_scale_sq[f]
                                 * (q_abs_mean[f] - |q_mean_complex|[f]) * |K[f]|

with agg = mean over the geometric offset grid t_o = round_start + {1,2,4,...}
(native score_aggregation default "mean"). disable_trig drops the first term;
disable_mlr replaces (q_abs_mean - |q_mean|) with q_abs_mean (scoring.py:346-351).
The z-score normalization (native sparse_normalize_scores) is rank-preserving
within a single head's top-k, so it does not change per-KV-head selection; it is
provided for completeness / global-mode parity.

Parity-gated against the shipped official function in test_parity.py.
"""
from __future__ import annotations

import torch

from .stats import LayerStats


@torch.no_grad()
def score_keys(keys: torch.Tensor, st: LayerStats, omega: torch.Tensor,
               offsets: torch.Tensor, freq_scale_sq: torch.Tensor,
               round_start: float, *, rope_style: str = "half",
               aggregation: str = "mean", disable_mlr: bool = False,
               disable_trig: bool = False) -> torch.Tensor:
    """keys [n_kv, L, d] (K_rot) -> importance scores [n_kv, L] (fp32).

    freq_scale_sq: [freq_count] (constant per model; == attention_scaling**2).
    round_start: current query/decode absolute position (native absolute_position).
    """
    keys = keys.to(torch.float32)
    n_kv, L, d = keys.shape
    fc = d // 2
    if rope_style == "interleaved":
        kp = keys.reshape(n_kv, L, fc, 2)
        k_real, k_imag = kp[..., 0], kp[..., 1]
    else:                                       # "half": [r0..r_{fc-1}, i0..i_{fc-1}]
        k_real, k_imag = keys[..., :fc], keys[..., fc:]
    k_abs = torch.sqrt(k_real * k_real + k_imag * k_imag)          # [n_kv, L, fc]

    qr = st.q_mean_real.to(torch.float32).unsqueeze(1)            # [n_kv, 1, fc]
    qi = st.q_mean_imag.to(torch.float32).unsqueeze(1)
    prod_real = qr * k_real + qi * k_imag                         # Re(q * conj(k_rot))
    prod_imag = qi * k_real - qr * k_imag                         # Im(q * conj(k_rot))

    fss = freq_scale_sq.to(torch.float32).view(1, 1, fc)          # per-freq scaling

    if not disable_trig:
        t = round_start + offsets.to(torch.float32)              # [n_off]
        phase = t.unsqueeze(1) * omega.to(torch.float32).unsqueeze(0)   # [n_off, fc]
        cosv, sinv = torch.cos(phase), torch.sin(phase)          # [n_off, fc]
        prs = (prod_real * fss)                                   # fold freq scaling
        pis = (prod_imag * fss)
        # trig_o[n_kv, L, n_off] = sum_f prs*cos - pis*sin
        trig = (torch.einsum("klf,of->klo", prs, cosv)
                - torch.einsum("klf,of->klo", pis, sinv))
        scores = trig.mean(dim=2) if aggregation == "mean" else trig.amax(dim=2)
    else:
        scores = torch.zeros(n_kv, L, device=keys.device, dtype=torch.float32)

    extra_coef = st.q_abs_mean.to(torch.float32) if disable_mlr \
        else (st.q_abs_mean.to(torch.float32) - st.q_mean_abs.to(torch.float32))
    ec = (extra_coef * freq_scale_sq.to(torch.float32).view(1, fc))   # [n_kv, fc]
    extra_term = torch.einsum("klf,kf->kl", k_abs, ec)               # [n_kv, L]
    return scores + extra_term


@torch.no_grad()
def normalize_scores(scores: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """z-score per head over the scored set (native sparse_normalize_scores).
    Rank-preserving per head; no effect on per-KV-head top-k."""
    mean = scores.mean(dim=-1, keepdim=True)
    std = scores.std(dim=-1, keepdim=True)
    std = torch.where(std < eps, torch.ones_like(std), std)
    return (scores - mean) / std


@torch.no_grad()
def select(keys: torch.Tensor, st: LayerStats, omega: torch.Tensor,
           offsets: torch.Tensor, freq_scale_sq: torch.Tensor,
           round_start: float, final_topk: int, *, rope_style: str = "half",
           aggregation: str = "mean", normalize: bool = True,
           disable_mlr: bool = False, disable_trig: bool = False) -> torch.Tensor:
    """Full per-(KV-head) TriAttention selection over a retrieval zone.
    keys [n_kv, L, d] -> selected positions [n_kv, k] (int64, in [0, L))."""
    n_kv, L, _ = keys.shape
    scores = score_keys(keys, st, omega, offsets, freq_scale_sq, round_start,
                         rope_style=rope_style, aggregation=aggregation,
                         disable_mlr=disable_mlr, disable_trig=disable_trig)
    if normalize:
        scores = normalize_scores(scores)
    k = min(max(1, int(final_topk)), L)
    return torch.topk(scores, k=k, dim=-1, largest=True, sorted=False).indices.to(torch.int64)


@torch.no_grad()
def select_perhead_max(keys: torch.Tensor, st: LayerStats, omega: torch.Tensor,
                       offsets: torch.Tensor, freq_scale_sq: torch.Tensor,
                       round_start: float, final_topk: int, *,
                       rope_style: str = "half", aggregation: str = "mean",
                       normalize: bool = True, disable_mlr: bool = False,
                       disable_trig: bool = False) -> torch.Tensor:
    """FIX-6: GQA-faithful selection = the official ``per_head_pruning`` aggregation.

    Score keys against EACH of the gqa group heads' calibrated centers, z-score
    normalize EACH head (official order: sparse_normalize_scores at
    triattention.py:259 BEFORE the group reduction), then take the per-token MAX
    over the group heads (triattention.py:415 ``group_scores.max(dim=0)``), then
    top-k. Falls back to the averaged single-center scorer when per-head centers
    are absent (parity path). keys [n_kv, L, d] -> [n_kv, k]."""
    n_kv, L, _ = keys.shape
    if st.q_mean_real_ph is None:                      # no per-head centers: averaged path
        return select(keys, st, omega, offsets, freq_scale_sq, round_start,
                      final_topk, rope_style=rope_style, aggregation=aggregation,
                      normalize=normalize, disable_mlr=disable_mlr,
                      disable_trig=disable_trig)
    gqa = st.q_mean_real_ph.shape[1]
    per_head = []
    for gh in range(gqa):
        st_gh = LayerStats(
            q_mean_real=st.q_mean_real_ph[:, gh],
            q_mean_imag=st.q_mean_imag_ph[:, gh],
            q_mean_abs=st.q_mean_abs_ph[:, gh],
            q_abs_mean=st.q_abs_mean_ph[:, gh])
        s = score_keys(keys, st_gh, omega, offsets, freq_scale_sq, round_start,
                       rope_style=rope_style, aggregation=aggregation,
                       disable_mlr=disable_mlr, disable_trig=disable_trig)  # [n_kv, L]
        if normalize:
            s = normalize_scores(s)                    # per-head z-score BEFORE the group max
        per_head.append(s)
    scores = torch.stack(per_head, 0).amax(0)          # [n_kv, L] max over group heads
    k = min(max(1, int(final_topk)), L)
    return torch.topk(scores, k=k, dim=-1, largest=True, sorted=False).indices.to(torch.int64)
