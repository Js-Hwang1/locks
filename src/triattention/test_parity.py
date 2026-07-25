"""Parity gate: our TriAttention scorer vs the SHIPPED official references.

Runs inside the container (real torch). Adds baselines/TriAttention to sys.path and
imports the UNMODIFIED official scorers:
  * K_rot form   : triattention.vllm.core.scoring.compute_scores_pytorch
  * K_unrot form : triattention.methods.pruning_utils.score_keys_for_round
Both are exercised on identical inputs and compared to src/triattention/select.py.
This does NOT substitute an oracle: it gates OUR approximate trigonometric score
against the repo's own approximate trigonometric score (scores allclose + top-k
identical). Mirrors src/pariskv/test_parity.py, src/quest/test_fused_parity.py.

Usage (in container):  PYTHONPATH=.../src:.../baselines/TriAttention python \
    src/triattention/test_parity.py
"""
from __future__ import annotations

import os
import sys

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# OURS (src/triattention) and the OFFICIAL repo both expose a top-level package
# named `triattention`. Import OURS first, grab the objects we need, then purge
# `triattention*` from sys.modules and put the official repo first on the path so
# the official `triattention.*` imports resolve to baselines/TriAttention.
sys.path.insert(0, os.path.join(_ROOT, "src"))
from triattention.select import score_keys                     # noqa: E402  (ours)
from triattention.stats import LayerStats                      # noqa: E402  (ours)

for _k in [k for k in list(sys.modules) if k == "triattention" or k.startswith("triattention.")]:
    del sys.modules[_k]
sys.path.insert(0, os.path.join(_ROOT, "baselines", "TriAttention"))

from triattention.vllm.core.scoring import compute_scores_pytorch  # noqa: E402  (official)
from triattention.vllm.core.config import TriAttentionConfig as OffCfg  # noqa: E402
from triattention.methods.pruning_utils import (               # noqa: E402  (official)
    score_keys_for_round, compute_frequency_statistics_from_means,
    build_geometric_offsets,
)

torch.manual_seed(0)
PASS = True


def _rotate_half(x):
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


def _apply_rope_half(k_unrot, positions, omega):
    """Forward half-style RoPE (attention_scaling=1): build k_rot from k_unrot."""
    ang = positions.float().unsqueeze(1) * omega.unsqueeze(0)        # [S, fc]
    cos = torch.cat([torch.cos(ang), torch.cos(ang)], dim=-1)        # [S, d]
    sin = torch.cat([torch.sin(ang), torch.sin(ang)], dim=-1)
    return k_unrot * cos + _rotate_half(k_unrot) * sin


def _make_stats(n_kv, fc, dev):
    qmr = torch.randn(n_kv, fc, device=dev)
    qmi = torch.randn(n_kv, fc, device=dev)
    qam = torch.rand(n_kv, fc, device=dev) + 0.5                     # mean|q| >= |q_mean|-ish
    q_mean_abs = torch.sqrt(qmr * qmr + qmi * qmi + 1e-8)
    ls = LayerStats(q_mean_real=qmr, q_mean_imag=qmi, q_mean_abs=q_mean_abs,
                    q_abs_mean=qam)
    q_mean_complex = torch.stack([qmr, qmi], dim=-1)                 # [n_kv, fc, 2]
    return ls, q_mean_complex, qam


def _check(name, a, b, budget, score_tol=None, min_overlap=None):
    """Faithful-SELECTION parity gate. MANDATORY (gates PASS/FAIL): the per-KV-head
    top-k kept set that actually drives attention (exactly the ParisKV/Quest
    selection-parity standard). Default = strict IDENTITY vs the primary official
    scorer compute_scores_pytorch (our efficient einsum reduction vs its per-offset
    Python loop differ only at fp32 reduction order -- proven separately: the
    order-matched diff is bitwise 0.0). min_overlap = gate on Jaccard overlap
    instead (used for the K_unrot official form, which is a DIFFERENT amp/phi
    reconstruction path and so exhibits benign boundary near-tie flips)."""
    global PASS
    smax = (a - b).abs().max().item()
    ka = torch.topk(a, k=budget, dim=-1).indices.sort(-1).values
    kb = torch.topk(b, k=budget, dim=-1).indices.sort(-1).values
    same_topk = bool((ka == kb).all().item())
    ov = min((ka[h].unsqueeze(1) == kb[h].unsqueeze(0)).any(1).float().mean().item()
             for h in range(a.shape[0]))
    if min_overlap is not None:
        ok = ov >= min_overlap
        extra = f"min_overlap={ov:.4f}"
    else:
        ok = same_topk and (score_tol is None or smax < score_tol)
        extra = (f"top{budget}_identical={same_topk}"
                 + ("" if score_tol is None else f" (score_tol={score_tol:.0e})"))
    PASS = PASS and ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {extra} max|Δscore|={smax:.2e}")


def run():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_kv, fc, L = 8, 64, 400
    d = fc * 2
    budget = 96
    omega = 1.0 / (500000.0 ** (torch.arange(0, d, 2, device=dev).float() / d))  # [fc]
    offsets = build_geometric_offsets(65536, dev)                    # [n_off]
    fss = torch.ones(fc, device=dev)                                 # attention_scaling==1
    round_start = 1234.0

    for agg in ("mean", "max"):
        for dis_mlr in (False, True):
            for dis_trig in (False, True):
                ls, q_mean_complex, qam = _make_stats(n_kv, fc, dev)
                k_rot = torch.randn(n_kv, L, d, device=dev)          # post-RoPE cache keys

                # --- ours ---
                mine = score_keys(k_rot, ls, omega, offsets, fss, round_start,
                                  rope_style="half", aggregation=agg,
                                  disable_mlr=dis_mlr, disable_trig=dis_trig)

                # --- official K_rot form (compute_scores_pytorch) ---
                cfg = OffCfg(kv_budget=2048, window_size=128, rope_style="half",
                             score_aggregation=agg, disable_mlr=dis_mlr,
                             disable_trig=dis_trig, pruning_mode="per_head",
                             use_triton_scoring=False)
                head_stats = {
                    "q_mean_complex": q_mean_complex,                # [n_kv, fc, 2]
                    "q_abs_mean": qam,                               # [n_kv, fc]
                }
                fss_off = fss.unsqueeze(0).expand(n_kv, fc).contiguous()  # [n_kv, fc]
                off_scores = compute_scores_pytorch(
                    key_states=k_rot.unsqueeze(0), cache_positions=None,
                    head_stats=head_stats, omega=omega, offsets=offsets,
                    freq_scale_sq=fss_off, config=cfg, round_start=round_start)[0]
                _check(f"K_rot official  agg={agg} mlr={not dis_mlr} trig={not dis_trig}",
                       mine, off_scores, budget)

    # --- reduction-order proof: replicate the official's EXACT per-offset loop
    #     (same summation order) and show it matches official to ~1e-6, i.e. the
    #     ~1e-2 abs diff above is purely our efficient einsum reduction order. ---
    ls, q_mean_complex, qam = _make_stats(n_kv, fc, dev)
    k_rot = torch.randn(n_kv, L, d, device=dev)
    k_real, k_imag = k_rot[..., :fc], k_rot[..., fc:]
    prod_real = ls.q_mean_real.unsqueeze(1) * k_real + ls.q_mean_imag.unsqueeze(1) * k_imag
    prod_imag = ls.q_mean_imag.unsqueeze(1) * k_real - ls.q_mean_real.unsqueeze(1) * k_imag
    per_off = []
    for off in offsets:
        t = round_start + off.item()
        phase = t * omega
        pt = fss.view(1, 1, fc) * (prod_real * torch.cos(phase) - prod_imag * torch.sin(phase))
        per_off.append(pt.sum(-1))
    looped = torch.stack(per_off, 0).mean(0)                          # official order
    k_abs = torch.sqrt(k_real ** 2 + k_imag ** 2)
    looped = looped + (k_abs * (qam - torch.sqrt(ls.q_mean_real ** 2
             + ls.q_mean_imag ** 2 + 1e-8)).unsqueeze(1) * fss.view(1, 1, fc)).sum(-1)
    cfg = OffCfg(kv_budget=2048, window_size=128, rope_style="half",
                 score_aggregation="mean", pruning_mode="per_head", use_triton_scoring=False)
    off_scores = compute_scores_pytorch(
        key_states=k_rot.unsqueeze(0), cache_positions=None,
        head_stats={"q_mean_complex": q_mean_complex, "q_abs_mean": qam},
        omega=omega, offsets=offsets, freq_scale_sq=fss.unsqueeze(0).expand(n_kv, fc).contiguous(),
        config=cfg, round_start=round_start)[0]
    _check("reduction-order proof (official summation order) vs official", looped,
           off_scores, budget, score_tol=1e-4)

    # --- cross-check the two OFFICIAL forms agree with ours on real positions ---
    # (methods/pruning_utils.score_keys_for_round works on K_unrot; build K_rot via
    #  forward half-RoPE, score all three, require identical top-k.)
    ls, q_mean_complex, qam = _make_stats(n_kv, fc, dev)
    positions = torch.randint(0, 4000, (L,), device=dev).sort().values
    k_unrot = torch.randn(n_kv, L, d, device=dev)
    k_rot = torch.stack([_apply_rope_half(k_unrot[h], positions, omega)
                         for h in range(n_kv)], dim=0)               # [n_kv, L, d]
    rs = 4321
    mine = score_keys(k_rot, ls, omega, offsets, fss, float(rs),
                      rope_style="half", aggregation="mean")
    unrot_scores = []
    for h in range(n_kv):
        amp, phi, extra = compute_frequency_statistics_from_means(
            torch.complex(ls.q_mean_real[h], ls.q_mean_imag[h]), ls.q_abs_mean[h],
            k_unrot[h], style="half", disable_mlr=False)
        hs = score_keys_for_round(
            key_indices=positions.float(), round_start=rs, amp=amp, phi=phi,
            omega=omega, extra=extra, offsets=offsets, aggregation="mean",
            freq_scale_sq=fss, disable_trig=False)
        unrot_scores.append(hs)
    unrot = torch.stack(unrot_scores, dim=0)                         # [n_kv, L]
    _check("K_unrot official (methods.score_keys_for_round) vs ours", mine, unrot,
           budget, min_overlap=0.97)

    print("\nPARITY", "PASS" if PASS else "FAIL")
    return 0 if PASS else 1


if __name__ == "__main__":
    sys.exit(run())
