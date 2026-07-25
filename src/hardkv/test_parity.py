"""Selection-parity gate for the pure-torch HARD-KV port (src/hardkv/select.py)
against a self-contained transcription of the OFFICIAL reference update_kv:
baselines/HARDInfer/src/artifacts/nanovllm_HARD/cache_mngr/vanilla_topp.py
(the if_fake_compress union path, VanillaToppKV.update_kv:61-125, commit a52026a).

The reference uses flashinfer.sampling.top_p_renorm_probs (unavailable on CPU);
we transcribe its nucleus in torch (ref_nucleus) and separately assert our
select.nucleus_mask agrees with a brute-force nucleus, so the whole chain is
verified without a GPU. Run:  python -m hardkv.test_parity   (PYTHONPATH=src)
"""
from __future__ import annotations

import math

import torch

from hardkv.select import hardkv_select, nucleus_mask, attn_importance, select_keep


def ref_nucleus(probs: torch.Tensor, p: float) -> torch.Tensor:
    """Brute-force flashinfer top_p_renorm_probs nucleus (renorm>0): smallest set
    of highest-prob tokens whose cumulative mass reaches p (crossing incl.)."""
    sp, idx = torch.sort(probs, dim=-1, descending=True)
    csum = sp.cumsum(-1)
    keep_sorted = torch.zeros_like(sp, dtype=torch.bool)
    for row in range(sp.shape[0]):
        for j in range(sp.shape[1]):
            keep_sorted[row, j] = True
            if csum[row, j] >= p:
                break
    keep = torch.zeros_like(keep_sorted)
    keep.scatter_(-1, idx, keep_sorted)
    return keep


def ref_update_kv(q, k, *, budget, window, sink, p):
    """Transcription of VanillaToppKV.update_kv (fake path). q [1,n_kv,G,W,d]
    already grouped; k [1,n_kv,L,d]. Returns keep bool [n_kv, L]."""
    _, n_kv, G, W, d = q.shape
    L = k.shape[2]
    scale = 1.0 / math.sqrt(d)
    aw = torch.matmul(q.float(), k.unsqueeze(2).transpose(-1, -2).float()) * scale
    aw = aw.max(dim=2).values                                 # pooling="max" -> [1,n_kv,W,L]
    attn_cache = torch.softmax(aw, dim=-1).mean(dim=-2)       # [1, n_kv, L]
    ac = attn_cache.view(-1, L)
    sel = ref_nucleus(ac, p)                                  # top_p_renorm > 0
    kk = min(budget - window - sink, L)
    topk_idx = ac.topk(kk, dim=-1).indices
    sel.scatter_(-1, topk_idx, True)
    sel[:, :sink] = True
    sel[:, L - window:] = True
    return sel.view(n_kv, L)


def main() -> None:
    torch.manual_seed(0)
    n_kv, G, W, d = 8, 4, 32, 128
    fails = 0

    # (1) nucleus_mask == brute-force nucleus, several p on random distributions.
    for p in (0.60, 0.80, 0.90, 0.95):
        probs = torch.softmax(torch.randn(40, 512) * 1.5, dim=-1)
        a = nucleus_mask(probs, p)
        b = ref_nucleus(probs, p)
        ok = torch.equal(a, b)
        print(f"[nucleus] p={p:.2f} match={ok} kept~{int(a.sum())}")
        fails += not ok

    # (2) full vanilla selection == reference update_kv, several L / p / budget.
    for L, p, budget, window, sink in [
        (2048, 0.90, 1056, 32, 1),      # native-ish: floor 1023
        (4096, 0.90, 1056, 32, 1),
        (3000, 0.80, 528, 32, 1),
        (1500, 0.95, 288, 16, 1),
    ]:
        q = torch.randn(1, n_kv, G, W, d)
        k = torch.randn(1, n_kv, L, d)
        ref = ref_update_kv(q, k, budget=budget, window=window, sink=sink, p=p)
        q_w = q.squeeze(0)                                    # [n_kv, G, W, d]
        keep = hardkv_select(q_w, k.squeeze(0), layer_budget=budget - window - sink,
                             upper_budget=0, p_attn=p, sink_size=sink,
                             window_size=window, metric="vanilla")
        ok = torch.equal(keep, ref)
        inter = (keep & ref).sum().item()
        union = (keep | ref).sum().item()
        iou = inter / max(1, union)
        print(f"[vanilla] L={L} p={p:.2f} B={budget} match={ok} "
              f"IoU={iou:.6f} kept/kvh~{int(keep.sum())//n_kv}")
        fails += not ok

    # (3) cap (upper_budget) truncates to top-cap and never drops sink/window.
    L, p = 4096, 0.70
    q = torch.randn(n_kv, G, W, d); k = torch.randn(n_kv, L, d)
    keep = hardkv_select(q, k, layer_budget=1024, upper_budget=1200, p_attn=p,
                         sink_size=1, window_size=32, metric="vanilla")
    per = keep.sum(-1)
    cap_ok = bool((per <= 1200).all()) and bool(keep[:, :1].all()) and \
        bool(keep[:, L - 32:].all())
    print(f"[cap] max_kept={int(per.max())} (<=1200) sink+window_kept={cap_ok}")
    fails += not cap_ok

    # (4) snapkv metric runs (temperature=None path) and stays within cap.
    keep_s = hardkv_select(q, k, layer_budget=512, upper_budget=1024, p_attn=0.90,
                           sink_size=1, window_size=32, metric="snapkv",
                           kernel_size=7)
    snap_ok = bool((keep_s.sum(-1) <= 1024).all()) and int(keep_s.sum()) > 0
    print(f"[snapkv] kept/kvh~{int(keep_s.sum())//n_kv} within_cap={snap_ok}")
    fails += not snap_ok

    print(f"\nRESULT: {'PASS' if fails == 0 else 'FAIL'} ({fails} failing checks)")
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
