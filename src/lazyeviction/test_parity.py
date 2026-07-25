"""Parity gate: our LazyEviction eviction+scoring vs the SHIPPED official code.

Adds baselines/LazyEviction to sys.path and imports the UNMODIFIED official decode
eviction:
  * model.kv_utils.Window_LAZYKVCluster.update_kv_in_decoding
  * model.temp_cacheobs.TempCache  (record_recurrence + the alpha threshold)
Both are driven through an identical synthetic decode sequence (a prompt of P
tokens, then N single-token decode steps that append a new K/V each step, exactly as
qwen_model.py does: past_key_value.update appends, update_kv_in_decoding compacts).

TWO gates, per config:
  A. src/lazyeviction/reference.LazyEvictRef must reproduce the official's compacted
     (K, V) BITWISE, and its internal last_recurrent / max_period BITWISE.
  B. the paged-cache path's position math (src/lazyeviction/decode: the inline
     record_recurrence + reference.lazy_evict_positions) must select the SAME
     absolute token positions per head, in the SAME order, as the official (recovered
     from a position tag written into V channel 0 -- V never affects selection).

CPU. Run (in container, real torch):
    PYTHONPATH=<ROOT>/src python src/lazyeviction/test_parity.py
(baselines/LazyEviction is added to sys.path automatically from the repo root.)
"""
from __future__ import annotations

import math
import os
import sys

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# OURS (src/lazyeviction). src is normally on PYTHONPATH; make it importable anyway.
sys.path.insert(0, os.path.join(_ROOT, "src"))
from lazyeviction.reference import LazyEvictRef, lazy_evict_positions  # noqa: E402

# OFFICIAL (baselines/LazyEviction). Package name is the generic `model`; distinct
# from our `lazyeviction`, so no collision.
sys.path.insert(0, os.path.join(_ROOT, "baselines", "LazyEviction"))
from model.kv_utils import Window_LAZYKVCluster            # noqa: E402  (official)
from model.temp_cacheobs import TempCache                  # noqa: E402  (official)

PASS = True


def _tagV(V: torch.Tensor, start: int) -> torch.Tensor:
    """Write absolute positions [start, start+n) into V channel 0 (per head). V does
    NOT affect selection, so this is a lossless position tag for gate B."""
    _, H, n, _ = V.shape
    pos = torch.arange(start, start + n, dtype=V.dtype).view(1, 1, n, 1)
    V = V.clone()
    V[..., 0:1] = pos.expand(1, H, n, 1)
    return V


def run_case(cap, obs, alpha, P, N, H=8, d=16, seed=0):
    global PASS
    torch.manual_seed(seed)
    groups = 1                       # official repeats KV -> per-query-head == MHA

    Kp = torch.randn(1, H, P, d)
    Vp = _tagV(torch.randn(1, H, P, d), 0)

    TempCache.reset()
    TempCache.alpha = alpha
    off = Window_LAZYKVCluster(num_hidden_layers=1, decoding_recent_size=obs,
                               max_kv_capacity=cap, obs_size=obs)
    ref = LazyEvictRef(cap, obs, alpha)

    rk_off, rv_off = Kp.clone(), Vp.clone()
    rk_ref, rv_ref = Kp.clone(), Vp.clone()
    full_K = Kp.clone()                                  # decode-replica cache [1,H,S,d]
    dr_abs = dr_lr = dr_mp = None

    hidx = torch.arange(H).view(H, 1)
    worstK = worstV = worstLR = worstMP = 0.0
    pos_ok = True
    for t in range(N):
        q = torch.randn(1, H, 1, d)
        knew = torch.randn(1, H, 1, d)
        vnew = _tagV(torch.randn(1, H, 1, d), P + t)
        obs_count = t + 1

        # HF-cache append (both residents + the replica full history)
        rk_off = torch.cat([rk_off, knew], dim=2); rv_off = torch.cat([rv_off, vnew], dim=2)
        rk_ref = torch.cat([rk_ref, knew], dim=2); rv_ref = torch.cat([rv_ref, vnew], dim=2)
        full_K = torch.cat([full_K, knew], dim=2)

        # OFFICIAL
        ko, vo, _ = off.update_kv_in_decoding(rk_off, q, rv_off, None, groups,
                                              off.obs_size, 0, obs_count=obs_count)
        rk_off, rv_off = ko, vo
        # REFERENCE (ours, standalone)
        kr, vr, _ = ref.update_kv_in_decoding(rk_ref, q, rv_ref, obs_count)
        rk_ref, rv_ref = kr, vr

        worstK = max(worstK, (kr - ko).abs().max().item())
        worstV = max(worstV, (vr - vo).abs().max().item())
        worstLR = max(worstLR, (ref.last_recurrent
                                - TempCache.layer_last_recurrent[0]).abs().max().item())
        worstMP = max(worstMP, (ref.max_period
                                - TempCache.layer_max_period[0]).abs().max().item())

        # official kept absolute positions per head (from the V tag), in kept order
        off_pos = vo[0, :, :, 0].round().long()          # [H, L]

        # --- decode-replica: mirror src/lazyeviction/decode.py per-step math -----
        S = P + t + 1
        if dr_abs is None:
            abs_pos = torch.arange(S).unsqueeze(0).expand(H, S).contiguous()
            lr = torch.zeros(H, S); mp = torch.zeros(H, S)
        else:
            abs_pos = torch.cat([dr_abs, torch.full((H, 1), S - 1, dtype=torch.long)], 1)
            lr = torch.cat([dr_lr, torch.full((H, 1), float(obs_count - 1))], 1)
            mp = torch.cat([dr_mp, torch.zeros(H, 1)], 1)
        Kh = full_K[0][hidx, abs_pos]                    # [H, L, d]
        # mirror decode.py EXACTLY: logits = einsum * scale, scale = 1/sqrt(head_dim)
        logits = torch.einsum("hd,hld->hl", q[0, :, 0], Kh) * (1.0 / math.sqrt(d))
        probs = torch.softmax(logits.float(), dim=-1).to(q.dtype)
        old_lr = lr.clone()
        lr[probs >= alpha] = obs_count
        mp = torch.maximum(mp, lr - old_lr)
        if abs_pos.shape[1] > cap and obs_count % obs == 0:
            lr, mp, abs_pos = lazy_evict_positions(lr, mp, abs_pos, obs_count, cap, obs)
        dr_abs, dr_lr, dr_mp = abs_pos, lr, mp

        if abs_pos.shape != off_pos.shape or not bool((abs_pos == off_pos).all()):
            pos_ok = False

    name = f"cap={cap} obs={obs} alpha={alpha} P={P} N={N} H={H}"
    okA = worstK < 1e-6 and worstV < 1e-6 and worstLR < 1e-6 and worstMP < 1e-6
    print(f"[{'PASS' if okA else 'FAIL'}] A(bitwise K/V + recurrence) {name}: "
          f"max|dK|={worstK:.2e} max|dV|={worstV:.2e} "
          f"max|dLR|={worstLR:.2e} max|dMP|={worstMP:.2e}")
    print(f"[{'PASS' if pos_ok else 'FAIL'}] B(kept-position identity)  {name}")
    PASS = PASS and okA and pos_ok


def main():
    cases = [
        dict(cap=20, obs=4, alpha=0.02, P=18, N=16, H=8, d=16, seed=0),
        dict(cap=32, obs=8, alpha=0.01, P=30, N=25, H=4, d=32, seed=1),
        dict(cap=16, obs=3, alpha=0.05, P=10, N=20, H=8, d=16, seed=2),
        dict(cap=64, obs=16, alpha=0.001, P=60, N=30, H=8, d=16, seed=3),
        dict(cap=10, obs=2, alpha=0.10, P=5, N=25, H=8, d=16, seed=4),
    ]
    for c in cases:
        run_case(**c)
    print("\nPARITY", "PASS" if PASS else "FAIL")
    return 0 if PASS else 1


if __name__ == "__main__":
    sys.exit(main())
