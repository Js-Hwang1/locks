"""Parity: sparse_qh_decode (Triton, per-q-head, no gather) must equal the eager
softmax(masked q.k over the SAME selected pages) @ V. GPU. Run:
    python src/sparse_kernels/test_qh.py
"""
from __future__ import annotations

import math

import torch

from sparse_kernels.qh_decode import sparse_qh_decode


def eager_ref(q, kc, vc, block_table, page_table, page_cnt, seq_len, scale, G):
    H, d = q.shape
    nb, PAGE, n_kv, _ = kc.shape
    out = torch.zeros(H, d, device=q.device, dtype=torch.float32)
    for h in range(H):
        kv = h // G
        cnt = int(page_cnt[h])
        if cnt == 0:
            continue
        pages = page_table[h, :cnt].long()
        blocks = block_table[pages].long()                       # (cnt,)
        tok = pages[:, None] * PAGE + torch.arange(PAGE, device=q.device)  # (cnt,PAGE)
        valid = tok < seq_len                                     # (cnt,PAGE)
        K = kc[blocks][:, :, kv, :].float()                      # (cnt,PAGE,d)
        V = vc[blocks][:, :, kv, :].float()
        s = (q[h].float()[None, None, :] * K).sum(-1) * scale    # (cnt,PAGE)
        s = s.masked_fill(~valid, float("-inf")).reshape(-1)     # (cnt*PAGE,)
        p = torch.softmax(s, dim=-1)
        out[h] = (p[:, None] * V.reshape(-1, d)).sum(0)
    return out


def _one(H=32, n_kv=8, d=128, PAGE=16, nb=2432, budget_pages=64, seq_len=38900,
         seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    G = H // n_kv
    kc = torch.randn(nb, PAGE, n_kv, d, device=dev, dtype=torch.bfloat16)
    vc = torch.randn(nb, PAGE, n_kv, d, device=dev, dtype=torch.bfloat16)
    q = torch.randn(H, d, device=dev, dtype=torch.bfloat16)
    block_table = torch.arange(nb, device=dev, dtype=torch.int32)
    scale = 1.0 / math.sqrt(d)
    n_pages = (seq_len + PAGE - 1) // PAGE
    # random distinct page selection per q-head (includes sink + last page)
    page_table = torch.zeros(H, budget_pages, device=dev, dtype=torch.int32)
    page_cnt = torch.full((H,), budget_pages, device=dev, dtype=torch.int32)
    for h in range(H):
        perm = torch.randperm(n_pages, device=dev)[:budget_pages - 2]
        sel = torch.cat([torch.tensor([0, n_pages - 1], device=dev), perm])
        page_table[h, :sel.numel()] = sel.to(torch.int32)
        page_cnt[h] = sel.numel()

    out = torch.zeros(H, d, device=dev, dtype=torch.float32)
    sparse_qh_decode(q, kc, vc, block_table, page_table, page_cnt, seq_len,
                     scale, out)
    ref = eager_ref(q, kc, vc, block_table, page_table, page_cnt, seq_len, scale, G)
    return (out - ref).abs().max().item(), ref.abs().max().item()


def main():
    for cfg in [dict(budget_pages=64, seq_len=38900),
                dict(budget_pages=8, seq_len=4096, nb=256),
                dict(budget_pages=128, seq_len=32768, nb=2048),
                dict(H=16, n_kv=16, budget_pages=32, seq_len=8000, nb=512)]:  # MHA
        err, mag = _one(**cfg)
        print(f"  {cfg}: max|kernel-eager|={err:.3e} (ref mag {mag:.2f})")
        assert err < 2e-2, f"kernel deviates: {err}"
    print("sparse_qh_decode parity OK")


if __name__ == "__main__":
    main()
