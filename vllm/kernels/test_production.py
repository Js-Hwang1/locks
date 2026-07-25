"""Correctness + microbench for the production Stage A/B kernels (v1).

Correctness: synthetic paged caches (T = 4096..51200, page 32 [+ one page-16
case], n_kv=8, G=4, d=128, bf16), BOTH cache layouts (0.24 (nb, 2, page, kv, d)
and 0.11 (2, nb, page, kv, d)) x BOTH modes (topp p=0.95, fixed b=10%):
  * selection sets EXACTLY equal to the eager reference ported from
    vllm/integration/dynkv_plugin.py (topp / kvunion branches, fp32 logits) —
    same pages per KV head;
  * attention output max-abs-err <= 2e-3 vs the fp32 eager reference over the
    same selected sets; coverage telemetry within 1e-3.

Microbench: per-layer us for Stage A (mass kernel / selection ops split out),
Stage B, and combined at T=51200 for topp p=0.95 and fixed b=10%, vs dense
flash_attn_varlen (vllm_flash_attn; torch SDPA fallback), with bytes-touched
estimates.

Run (container, GPU 6/7 only):
  CUDA_VISIBLE_DEVICES=6 scripts/container_exec.sh bash -lc '<env block> \
    python vllm/kernels/test_production.py'
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_pages import _kv_views, page_masses, select_pages  # noqa: E402
from sparse_decode import sparse_paged_decode                  # noqa: E402

DEV = "cuda"
N_KV, G, D = 8, 4, 128
H = N_KV * G
N_SINK, WIN_PAGES = 1, 16
TOPP_P, BUDGET_B = 0.95, 0.10


# --------------------------------------------------------------------------- #
# Synthetic paged cache                                                        #
# --------------------------------------------------------------------------- #
def build_case(T, page, layout, seed=0, page_logit_std=2.0):
    """Paged cache with permuted block table + heavy-tailed page masses.

    Non-request blocks and beyond-seq_len slots hold random garbage so
    addressing/masking bugs surface. Page masses are made heavy-tailed by
    shifting each page's keys along the group-mean query direction by a
    per-(kv, page) N(0, page_logit_std) scaled-logit offset (otherwise pure
    randn keys give near-uniform masses and the nucleus degenerates).
    """
    torch.manual_seed(seed)
    n_pages = (T + page - 1) // page
    nb = n_pages + 37
    scale = 1.0 / math.sqrt(D)
    q = torch.randn(H, D, device=DEV, dtype=torch.bfloat16)

    K = torch.randn(n_pages, page, N_KV, D, device=DEV)
    V = torch.randn(n_pages, page, N_KV, D, device=DEV)
    qk = q.float().view(N_KV, G, D)
    u = qk.mean(1)
    u = u / u.norm(dim=-1, keepdim=True)                       # (N_KV, D)
    proj = torch.einsum("kgd,kd->kg", qk, u).mean(1)           # (N_KV,) > 0
    off = torch.randn(N_KV, n_pages, device=DEV) * page_logit_std
    shift = off / (proj.unsqueeze(1) * scale)                  # (N_KV, n_pages)
    K = K + shift.T[:, None, :, None] * u[None, None, :, :]

    if layout == "0.24":
        kv_cache = torch.randn(nb, 2, page, N_KV, D, device=DEV,
                               dtype=torch.bfloat16)
    else:                                                      # 0.11
        kv_cache = torch.randn(2, nb, page, N_KV, D, device=DEV,
                               dtype=torch.bfloat16)
    perm = torch.randperm(nb, device=DEV)[:n_pages]
    Kc, Vc = _kv_views(kv_cache)
    Kc[perm] = K.to(torch.bfloat16)
    Vc[perm] = V.to(torch.bfloat16)
    # a few garbage pad entries beyond n_pages: must never be read
    block_table = torch.cat([
        perm.to(torch.int32),
        torch.randint(0, nb, (5,), device=DEV, dtype=torch.int32)])
    return q, kv_cache, block_table, n_pages, scale


# --------------------------------------------------------------------------- #
# Eager reference — port of dynkv_plugin.py topp/kvunion branches (fp32)       #
# --------------------------------------------------------------------------- #
def eager_reference(q, kv_cache, block_table, n_pages, seq_len, scale, mode,
                    budget_b=BUDGET_B, topp_p=TOPP_P, n_sink=N_SINK,
                    win_pages=WIN_PAGES):
    K, V = _kv_views(kv_cache)
    page = K.shape[1]
    bt = block_table[:n_pages].long()
    Kf = K[bt].permute(2, 0, 1, 3).reshape(N_KV, n_pages * page, D).float()
    Vf = V[bt].permute(2, 0, 1, 3).reshape(N_KV, n_pages * page, D).float()
    qf = q.view(N_KV, G, D).float()
    logits = torch.einsum("kgd,ktd->kgt", qf, Kf) * scale
    logits[..., seq_len:] = float("-inf")                # cache-page padding
    pmass = logits.view(N_KV, G, n_pages, page).logsumexp(-1)
    probs = torch.softmax(pmass, dim=-1)

    n_sel_hi = n_pages - win_pages
    S = n_sel_hi - n_sink
    keep = torch.zeros(N_KV, n_pages, dtype=torch.bool, device=q.device)
    if S > 0:
        keep[:, :n_sink] = True                          # sinks
        keep[:, n_sel_hi:] = True                        # recent window
        if mode == 0:                                    # fixed-b (kvunion)
            b = min(max(1, math.ceil(budget_b * S)), S)
            top = pmass[:, :, n_sink:n_sel_hi].topk(b, dim=-1).indices
            um = torch.zeros(N_KV, G, S, dtype=torch.bool, device=q.device)
            um.scatter_(-1, top, True)
        else:                                            # topp nucleus
            selp = probs[:, :, n_sink:n_sel_hi]
            always = 1.0 - selp.sum(-1)
            need = (topp_p - always).clamp_min(0.0)
            sp, idx = selp.sort(dim=-1, descending=True)
            before = sp.cumsum(-1) - sp
            um = torch.zeros_like(idx, dtype=torch.bool)
            um.scatter_(-1, idx, before < need.unsqueeze(-1))
        keep[:, n_sink:n_sel_hi] |= um.any(dim=1)        # union across group
    else:
        keep[:] = True
    coverage = (probs * keep.unsqueeze(1)).sum(-1)

    tokmask = keep[:, None, :, None].expand(N_KV, G, n_pages, page)
    tokmask = tokmask.reshape(N_KV, G, n_pages * page)
    attn = torch.softmax(logits.masked_fill(~tokmask, float("-inf")), dim=-1)
    out = torch.einsum("kgt,ktd->kgd", attn, Vf).reshape(H, D)
    return keep, coverage, out, pmass


# --------------------------------------------------------------------------- #
# Correctness                                                                  #
# --------------------------------------------------------------------------- #
def run_case(T, page, layout, mode, seed=0):
    q, kv_cache, bt, n_pages, scale = build_case(T, page, layout, seed=seed)
    seq_len = T
    keep_ref, cov_ref, out_ref, pmass_ref = eager_reference(
        q, kv_cache, bt, n_pages, seq_len, scale, mode)

    masses = page_masses(q, kv_cache, bt, n_pages, seq_len, scale)
    mass_err = (masses - pmass_ref).abs().max().item()

    pt, cnt, cov = select_pages(q, kv_cache, bt, n_pages, seq_len, scale,
                                mode, BUDGET_B, TOPP_P, N_SINK, WIN_PAGES)
    sel_ok = True
    for kv in range(N_KV):
        got = pt[kv, :int(cnt[kv])]
        want = keep_ref[kv].nonzero().flatten().to(torch.int32)
        if got.numel() != want.numel() or not torch.equal(got, want):
            sel_ok = False
            miss = set(want.tolist()) - set(got.tolist())
            extra = set(got.tolist()) - set(want.tolist())
            print(f"    kv{kv}: SELECTION MISMATCH miss={sorted(miss)[:8]} "
                  f"extra={sorted(extra)[:8]}")
    pad_ok = bool(((pt >= -1) & (pt < n_pages)).all())

    out = sparse_paged_decode(q, kv_cache, bt, pt, cnt, seq_len, scale,
                              out_dtype=torch.float32)
    attn_err = (out - out_ref).abs().max().item()
    cov_err = (cov - cov_ref).abs().max().item()
    frac = cnt.sum().item() / (N_KV * n_pages)

    ok = sel_ok and pad_ok and attn_err <= 2e-3 and mass_err <= 1e-3 \
        and cov_err <= 1e-3
    mode_s = "topp " if mode == 1 else "fixed"
    print(f"  [{'OK ' if ok else 'FAIL'}] layout={layout} mode={mode_s} "
          f"T={T:>6} page={page:>2}  sel_exact={'yes' if sel_ok else 'NO'} "
          f"attn_err={attn_err:.2e} mass_err={mass_err:.2e} "
          f"cov_err={cov_err:.2e} read_frac={frac:.3f}")
    return ok, sel_ok, attn_err


def correctness():
    print("== correctness (oracle: dynkv_plugin topp/kvunion port, fp32) ==")
    all_ok = True
    summary = {}
    for layout in ("0.24", "0.11"):
        for mode in (1, 0):
            worst = 0.0
            sel_all = True
            for i, T in enumerate((4096, 8205, 51200)):    # 8205: partial page
                ok, sel_ok, err = run_case(T, 32, layout, mode, seed=i)
                all_ok &= ok
                sel_all &= sel_ok
                worst = max(worst, err)
            summary[(layout, mode)] = (sel_all, worst)
    # page-16 compat case (engine block_size=16), both modes on 0.24 layout
    for mode in (1, 0):
        ok, _, _ = run_case(8192, 16, "0.24", mode, seed=7)
        all_ok &= ok
    return all_ok, summary


# --------------------------------------------------------------------------- #
# Microbench                                                                   #
# --------------------------------------------------------------------------- #
def bench(fn, iters=100, warmup=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(iters):
        fn()
    t1.record()
    torch.cuda.synchronize()
    return t0.elapsed_time(t1) * 1e3 / iters               # us


def dense_reference(q, kv_cache, block_table, n_pages, seq_len, scale):
    """Dense decode: paged flash_attn_varlen if available, else torch SDPA."""
    K, V = _kv_views(kv_cache)
    try:
        from vllm.vllm_flash_attn import flash_attn_varlen_func
        cu = torch.tensor([0, 1], device=DEV, dtype=torch.int32)
        used = torch.tensor([seq_len], device=DEV, dtype=torch.int32)
        btab = block_table[:n_pages].view(1, -1).contiguous()
        qv = q.view(1, H, D)

        def fn():
            return flash_attn_varlen_func(
                qv, K, V, max_seqlen_q=1, cu_seqlens_q=cu,
                max_seqlen_k=seq_len, seqused_k=used, block_table=btab,
                causal=True, softmax_scale=scale)
        fn()
        return fn, "flash_attn_varlen (FA3, paged)"
    except Exception as e:                                 # noqa: BLE001
        print(f"  [dense] flash_attn path unavailable ({e}); torch SDPA")
        page = K.shape[1]
        bt = block_table[:n_pages].long()
        Kg = K[bt].permute(2, 0, 1, 3).reshape(N_KV, n_pages * page, D)
        Vg = V[bt].permute(2, 0, 1, 3).reshape(N_KV, n_pages * page, D)
        Ke = Kg[:, None, :seq_len].expand(N_KV, G, seq_len, D).reshape(H, 1, seq_len, D)
        Ve = Vg[:, None, :seq_len].expand(N_KV, G, seq_len, D).reshape(H, 1, seq_len, D)
        qv = q.view(H, 1, 1, D)

        def fn():
            return torch.nn.functional.scaled_dot_product_attention(
                qv, Ke, Ve, scale=scale)
        return fn, "torch SDPA (gathered, GQA-expanded)"


def capture_graph(fn):
    """CUDA-graph capture of fn (proves the sync-free/capturable contract)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):                             # warmup, side stream
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    return g, out


def microbench():
    T, page = 51200, 32
    print(f"\n== microbench T={T} page={page} n_kv={N_KV} G={G} d={D} bf16 "
          f"({torch.cuda.get_device_name(0)}) ==")
    # page_logit_std=3.0 puts topp p=0.95 in the measured production regime
    # (~25% of pages read after kv-union; KERNEL_SPEC/GONOGO numbers).
    q, kv_cache, bt, n_pages, scale = build_case(T, page, "0.24", seed=0,
                                                 page_logit_std=3.0)
    seq_len = T
    mb_scan = n_pages * page * N_KV * D * 2 / 1e6          # Stage A K read
    mb_dense = 2 * seq_len * N_KV * D * 2 / 1e6            # dense K+V read

    dense_fn, dense_name = dense_reference(q, kv_cache, bt, n_pages, seq_len,
                                           scale)
    t_dense = bench(dense_fn)

    rows = []
    for mode, tag in ((1, f"topp p={TOPP_P}"), (0, f"fixed b={BUDGET_B:.0%}")):
        args = (q, kv_cache, bt, n_pages, seq_len, scale, mode,
                BUDGET_B, TOPP_P, N_SINK, WIN_PAGES)
        pt, cnt, _ = select_pages(*args)
        frac = cnt.sum().item() / (N_KV * n_pages)
        mb_b = 2 * cnt.sum().item() * page * D * 2 / 1e6   # Stage B K+V read

        t_mass = bench(lambda: page_masses(q, kv_cache, bt, n_pages, seq_len,
                                           scale))
        t_a = bench(lambda a=args: select_pages(*a))
        t_b = bench(lambda: sparse_paged_decode(q, kv_cache, bt, pt, cnt,
                                                seq_len, scale))

        def combined(a=args):
            p_, c_, _ = select_pages(*a)
            return sparse_paged_decode(q, kv_cache, bt, p_, c_, seq_len, scale)
        t_ab = bench(combined)

        # steady-state: the whole A+B pipeline as one captured CUDA graph
        graph, gout = capture_graph(combined)
        t_graph = bench(graph.replay)
        graph.replay()
        gerr = (gout.float() - combined().float()).abs().max().item()
        assert gerr < 1e-6, f"graph replay diverges from eager: {gerr}"
        rows.append((tag, t_mass, t_a - t_mass, t_a, t_b, t_ab, t_graph,
                     frac, mb_b))

    hdr = (f"{'mode':<14}{'A:mass':>8}{'A:sel':>8}{'StageA':>8}{'StageB':>8}"
           f"{'A+B':>8}{'A+B(gr)':>8}{'read%':>7}{'MB(A)':>8}{'MB(B)':>8}")
    print(hdr)
    print("-" * len(hdr))
    for tag, tm, ts, ta, tb, tab, tg, frac, mb_b in rows:
        print(f"{tag:<14}{tm:>8.1f}{ts:>8.1f}{ta:>8.1f}{tb:>8.1f}{tab:>8.1f}"
              f"{tg:>8.1f}{frac * 100:>6.1f}%{mb_scan:>8.1f}{mb_b:>8.1f}")
    print(f"{'dense':<14}{'-':>8}{'-':>8}{'-':>8}{'-':>8}{t_dense:>8.1f}"
          f"{'-':>8}{'100.0%':>7}{'-':>8}{mb_dense:>8.1f}   [{dense_name}]")
    print("(us/layer; A+B(gr) = one captured CUDA graph, the steady-state "
          "cost; MB = bytes-touched\n estimate: A = full K scan, B = K+V of "
          "selected pages, dense = full K+V)")
    return rows, t_dense


def main():
    torch.manual_seed(0)
    ok, summary = correctness()
    rows, t_dense = microbench()
    print("\n== summary ==")
    for (layout, mode), (sel_all, worst) in summary.items():
        mode_s = "topp " if mode == 1 else "fixed"
        print(f"  layout={layout} mode={mode_s}: selection exact-match="
              f"{'yes' if sel_all else 'NO'}, worst attn max-abs-err="
              f"{worst:.2e} (tol 2e-3)")
    for tag, _, _, ta, tb, tab, tg, frac, _ in rows:
        print(f"  {tag}: StageA={ta:.1f}us StageB={tb:.1f}us A+B={tab:.1f}us "
              f"graph={tg:.1f}us (dense {t_dense:.1f}us, read "
              f"{frac * 100:.1f}%)")
    print(f"\n{'ALL TESTS PASSED' if ok else 'FAILURES PRESENT'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
