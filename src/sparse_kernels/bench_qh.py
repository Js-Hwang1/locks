"""Bench: fused per-q-head kernel vs eager gather+SDPA (quest's path), reasoning
scale. Run: python src/sparse_kernels/bench_qh.py"""
import math
import time

import torch

from sparse_kernels.qh_decode import sparse_qh_decode


def t(fn, it=30, wu=5):
    for _ in range(wu):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(it):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / it * 1e3


def main():
    dev = "cuda"
    H, n_kv, d, PAGE, seq = 32, 8, 128, 16, 38912
    G = H // n_kv
    nb = (seq + PAGE - 1) // PAGE
    scale = 1 / math.sqrt(d)
    torch.manual_seed(0)
    kc = torch.randn(nb, PAGE, n_kv, d, device=dev, dtype=torch.bfloat16)
    vc = torch.randn(nb, PAGE, n_kv, d, device=dev, dtype=torch.bfloat16)
    q = torch.randn(H, d, device=dev, dtype=torch.bfloat16)
    bt = torch.arange(nb, device=dev, dtype=torch.int32)
    for bp in (16, 64, 128):    # budget pages (=256, 1024, 2048 tokens)
        npg = nb
        page_table = torch.stack([torch.randperm(npg, device=dev)[:bp].to(torch.int32)
                                  for _ in range(H)])
        page_cnt = torch.full((H,), bp, device=dev, dtype=torch.int32)
        out = torch.zeros(H, d, device=dev, dtype=torch.float32)

        def kernel():
            sparse_qh_decode(q, kc, vc, bt, page_table, page_cnt, seq, scale, out)

        # eager: gather selected pages per q-head + masked SDPA (quest-style)
        kv_of_h = torch.arange(H, device=dev) // G
        def eager():
            sel = page_table.long()                                  # (H,bp)
            blk = bt[sel].long()                                     # (H,bp)
            t_i = torch.arange(PAGE, device=dev)
            Ksel = kc[blk[:, :, None], t_i[None, None, :], kv_of_h[:, None, None]]  # (H,bp,PAGE,d)
            Vsel = vc[blk[:, :, None], t_i[None, None, :], kv_of_h[:, None, None]]
            T = bp * PAGE
            lg = torch.einsum("hd,htd->ht", q.float(),
                              Ksel.reshape(H, T, d).float()) * scale
            return torch.einsum("ht,htd->hd", torch.softmax(lg, -1),
                                Vsel.reshape(H, T, d).float())
        print(f"budget_pages={bp:>3} ({bp*PAGE} tok): kernel={t(kernel):6.3f}ms  "
              f"eager={t(eager):6.3f}ms  speedup={t(eager)/t(kernel):5.1f}x")


if __name__ == "__main__":
    main()
