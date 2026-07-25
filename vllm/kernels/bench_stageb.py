"""Per-kernel breakdown bench for the Stage-B optimization pass (HANDOFF_V2 §3).

Times every launch of the batched decode pipeline SEPARATELY (CUDA-graph
replay of each single kernel = steady-state cost without eager launch
overhead), plus the honest dense line: ONE FA3 varlen call over the whole
batch (the engine shape), not the per-request x n_req extrapolation.

Correctness: Stage-B output vs the fp32 gathered reference over the same
selected sets (max-abs-err, tol 2e-3) on every (bs, T) case, both modes.

Run:  CUDA_VISIBLE_DEVICES=6 scripts/container_exec.sh bash -lc '<env> \
        python vllm/kernels/bench_stageb.py'
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import selection_state                                          # noqa: E402
import select_pages as SP                                       # noqa: E402
from select_pages import (_kv_views, BatchedDecodeState,        # noqa: E402
                          derive_page_params, select_pages_batched)
import sparse_decode as SD                                      # noqa: E402
from sparse_decode import sparse_paged_decode_batched           # noqa: E402
from test_screen import build_batch, make_state                 # noqa: E402
from test_production import bench                               # noqa: E402

DEV = "cuda"
N_KV, G, D = 8, 4, 128
H = N_KV * G
PAGE = 32
N_SINK, WIN_PAGES = 1, 16
TOPP_P = 0.95


def _capture(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


def gbench(fn, iters=200):
    return bench(_capture(fn).replay, iters=iters)


def fp32_ref_out(q, kv_cache, bt, seq_len, page_table, page_cnt):
    """Gathered fp32 attention over EXACTLY the selected sets, one request."""
    K, V = _kv_views(kv_cache)
    outs = []
    for kv in range(N_KV):
        c = int(page_cnt[kv])
        pages = page_table[kv, :c].long()
        blks = bt[pages].long()
        Kf = K[blks, :, kv].reshape(-1, D).float()          # (c*PAGE, D)
        Vf = V[blks, :, kv].reshape(-1, D).float()
        pos = (pages[:, None] * PAGE
               + torch.arange(PAGE, device=DEV)[None, :]).reshape(-1)
        valid = pos < seq_len
        qf = q[kv * G:(kv + 1) * G].float()                 # (G, D)
        s = qf @ Kf.T / math.sqrt(D)
        s[:, ~valid] = float("-inf")
        p = torch.softmax(s, dim=-1)
        outs.append(p @ Vf)
    return torch.cat(outs, 0)                               # (H, D)


def dense_batched_fa3(q, kv_cache, bt, seq_lens, n_req, scale):
    """ONE varlen call over the whole decode batch — the engine shape."""
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    K, V = _kv_views(kv_cache)
    cu = torch.arange(n_req + 1, device=DEV, dtype=torch.int32)
    used = seq_lens[:n_req].contiguous()
    btab = bt[:n_req].contiguous()
    qv = q[:n_req].view(n_req, H, D)
    max_k = int(seq_lens.max())

    def fn():
        return flash_attn_varlen_func(
            qv, K, V, max_seqlen_q=1, cu_seqlens_q=cu, max_seqlen_k=max_k,
            seqused_k=used, block_table=btab, causal=True,
            softmax_scale=scale)
    fn()
    return fn


def run_case(n_req, T, mode=1, seed=0):
    q, kv, bt, sl, npages, MP, scale = build_batch([T] * n_req, seed=seed)
    np0 = npages[0]
    st = make_state(n_req, MP)
    selection_state.clear()
    derive_page_params(sl, st, PAGE, WIN_PAGES, N_SINK)
    out = torch.empty(n_req, H, D, device=DEV, dtype=torch.bfloat16)

    mode_tag = "topp95" if mode == 1 else "fix10"
    print(f"\n== bs={n_req} T={T} mode={mode_tag} ==")

    # --- selection state for screen paths (allocate + build) ---
    select_pages_batched(q, kv, bt, sl, st, n_req, scale, mode, TOPP_P,
                         N_SINK, screen=True, mult=4, kbits=4)
    K, _ = _kv_views(kv)
    meta = selection_state.get_meta(K, need_kq=True)

    # ---------- per-kernel timings (each captured alone) ----------
    rows = []

    def add(tag, fn, mb=float("nan")):
        t = gbench(fn)
        rows.append((tag, t, mb))
        return t

    mbK = n_req * np0 * PAGE * N_KV * D * 2 / 1e6

    # A: full-scan mass kernel
    add("A1 mass full-scan", lambda: SP._page_mass_kernel_b[
        (n_req, N_KV, (MP + 3) // 4)](
        q, K, bt, st.n_pages, sl, st.masses, scale,
        q.stride(0), q.stride(1), K.stride(0), K.stride(1), K.stride(2),
        bt.stride(0), st.masses.stride(0), st.masses.stride(1),
        st.masses.stride(2), G=G, G_PAD=16, PAGE=PAGE, D=D, PT=4,
        num_warps=2), mbK)

    # A: screen pipeline pieces
    add("A0 refresh", lambda: selection_state.refresh(meta, K, bt, sl, n_req))
    add("A1 env screen", lambda: SP._env_screen_kernel_b[
        (n_req, N_KV, (MP + 15) // 16)](
        q, meta.env, bt, st.n_pages, st.n_sel_hi, sl, st.ub, st.masses,
        scale, N_SINK, q.stride(0), q.stride(1), bt.stride(0),
        meta.env.stride(0), meta.env.stride(1), st.ub.stride(0),
        st.ub.stride(1), st.masses.stride(0), st.masses.stride(1),
        st.masses.stride(2), G=G, D2=D // 2, PAGE=PAGE, PTV=16,
        num_warps=4), mbK / 16)
    P_PAD = 1 << (MP - 1).bit_length()
    add("A1.5 shortlist", lambda: SP._shortlist_kernel_b[(n_req, N_KV)](
        st.ub, st.shortmask, st.shortidx, st.alwcnt, st.shortcnt, st.ubout,
        st.exlse, st.n_pages, st.n_sel_hi, st.b_fix, N_SINK, 4,
        st.ub.stride(0), st.ub.stride(1), st.shortmask.stride(0),
        st.shortmask.stride(1), st.shortidx.stride(0), st.shortidx.stride(1),
        st.shortcnt.stride(0), st.ubout.stride(0), P_PAD=P_PAD,
        S_PAD=(1 << (max(MP - 17, 2) - 1).bit_length()), num_warps=8))
    add("A2 rescore bf16(alw)", lambda: SP._rescore_bf16_kernel_b[
        (n_req, N_KV, (MP + 3) // 4)](
        q, K, bt, st.shortidx, st.alwcnt, st.shortcnt, sl, st.masses, scale,
        q.stride(0), q.stride(1), K.stride(0), K.stride(1), K.stride(2),
        bt.stride(0), st.shortidx.stride(0), st.shortidx.stride(1),
        st.shortcnt.stride(0), st.masses.stride(0), st.masses.stride(1),
        st.masses.stride(2), G=G, G_PAD=16, PAGE=PAGE, D=D, PT=4,
        ALL=False, num_warps=2))
    add("A2 rescore int4(short)", lambda: SP._rescore_int4_kernel_b[
        (n_req, N_KV, (MP + 3) // 4)](
        q, meta.env, meta.kq, bt, st.shortidx, st.alwcnt, st.shortcnt,
        st.masses, scale, q.stride(0), q.stride(1),
        meta.env.stride(0), meta.env.stride(1),
        meta.kq.stride(0), meta.kq.stride(1), bt.stride(0),
        st.shortidx.stride(0), st.shortidx.stride(1), st.shortcnt.stride(0),
        st.masses.stride(0), st.masses.stride(1), st.masses.stride(2),
        G=G, G_PAD=16, PAGE=PAGE, D2=D // 2, PT=4, NS=3, num_warps=1))
    add("A2 rescore bf16(ALL)", lambda: SP._rescore_bf16_kernel_b[
        (n_req, N_KV, (MP + 3) // 4)](
        q, K, bt, st.shortidx, st.alwcnt, st.shortcnt, sl, st.masses, scale,
        q.stride(0), q.stride(1), K.stride(0), K.stride(1), K.stride(2),
        bt.stride(0), st.shortidx.stride(0), st.shortidx.stride(1),
        st.shortcnt.stride(0), st.masses.stride(0), st.masses.stride(1),
        st.masses.stride(2), G=G, G_PAD=16, PAGE=PAGE, D=D, PT=4,
        ALL=True, num_warps=2))
    add("A3 rank/threshold", lambda: SP._rank_threshold_kernel_b[
        (n_req, N_KV * G)](
        st.masses, st.probs, st.keepg, st.n_pages, st.n_sel_hi, st.b_fix,
        st.cert, st.ubout, st.exlse, st.covlb, TOPP_P, N_SINK, 0.0,
        st.masses.stride(0), MP,
        st.cert.stride(0), st.ubout.stride(0), MODE=mode, P_PAD=P_PAD,
        S_PAD=(1 << (max(MP - 17, 2) - 1).bit_length()), G=G, CERT=False,
        GUARD=False, COV=False, USE_EXLSE=False, num_warps=16))
    add("A4 union/pack", lambda: SP._union_pack_kernel_b[(n_req, N_KV)](
        st.keepg, st.probs, st.page_table, st.page_cnt, st.coverage,
        st.n_pages, st.n_sel_hi, N_SINK, MP,
        st.keepg.stride(0), st.page_table.stride(0), st.page_table.stride(1),
        st.page_cnt.stride(0), st.coverage.stride(0),
        G=G, GP=4, P_PAD=P_PAD, num_warps=4))

    # Stage A composites (as shipped)
    add("StageA full-scan", lambda: select_pages_batched(
        q, kv, bt, sl, st, n_req, scale, mode, TOPP_P, N_SINK, screen=False))
    add("StageA screen i4 m4", lambda: select_pages_batched(
        q, kv, bt, sl, st, n_req, scale, mode, TOPP_P, N_SINK,
        screen=True, mult=4, kbits=4))
    add("StageA screen i4 m8", lambda: select_pages_batched(
        q, kv, bt, sl, st, n_req, scale, mode, TOPP_P, N_SINK,
        screen=True, mult=8, kbits=4))
    add("StageA screen b16 m4", lambda: select_pages_batched(
        q, kv, bt, sl, st, n_req, scale, mode, TOPP_P, N_SINK,
        screen=True, mult=4, kbits=16))

    # Stage B over the full-scan topp selection (production sets)
    select_pages_batched(q, kv, bt, sl, st, n_req, scale, mode, TOPP_P,
                         N_SINK, screen=False)
    read_frac = st.page_cnt[:n_req].float().mean().item() / np0
    mbB = 2 * read_frac * mbK
    tb = add("StageB split", lambda: SD._sparse_decode_split_kernel_b[
        (n_req, N_KV, st.split)](
        q, K, _kv_views(kv)[1], bt, st.page_table, st.page_cnt, sl,
        st.m_part, st.l_part, st.acc_part, scale,
        q.stride(0), q.stride(1), K.stride(0), K.stride(1), K.stride(2),
        _kv_views(kv)[1].stride(0), _kv_views(kv)[1].stride(1),
        _kv_views(kv)[1].stride(2), bt.stride(0), st.page_table.stride(0),
        st.page_table.stride(1), st.page_cnt.stride(0), st.m_part.stride(0),
        G=G, G_PAD=16, PAGE=PAGE, D=D, SPLIT=st.split, PPS_MIN=SD.MIN_PPS,
        num_warps=4), mbB)
    add("StageB merge", lambda: SD._merge_splits_kernel_b[(n_req, N_KV * G)](
        st.m_part, st.l_part, st.acc_part, st.page_cnt, out,
        out.stride(0), out.stride(1), st.m_part.stride(0),
        st.page_cnt.stride(0),
        G=G, D=D, SPLIT=st.split, SPLIT_PAD=st.split, PPS_MIN=SD.MIN_PPS))
    tB = add("StageB total", lambda: sparse_paged_decode_batched(
        q, kv, bt, sl, st, n_req, scale, out), mbB)

    # dense: one batched FA3 varlen call (engine shape)
    t_dense = add("dense FA3 batched", dense_batched_fa3(
        q, kv, bt, sl, n_req, scale), 2 * mbK)

    print(f"{'kernel':<24}{'us':>9}{'MB':>9}{'TB/s':>7}")
    print("-" * 49)
    for tag, t, mb in rows:
        bw = mb / t / 1e-3 if mb == mb else float("nan")
        bws = f"{bw:>7.2f}" if bw == bw else f"{'-':>7}"
        print(f"{tag:<24}{t:>9.1f}{mb:>9.1f}{bws}")
    print(f"  [read {read_frac * 100:.1f}% of pages; StageB {tB:.1f}us vs "
          f"dense {t_dense:.1f}us -> {tB / t_dense:.2f}x]")

    # ---------- Stage-B correctness vs fp32 gathered reference ----------
    sparse_paged_decode_batched(q, kv, bt, sl, st, n_req, scale, out)
    fout = torch.empty(n_req, H, D, device=DEV, dtype=torch.float32)
    sparse_paged_decode_batched(q, kv, bt, sl, st, n_req, scale, fout)
    errs = []
    for r in range(n_req):
        ref = fp32_ref_out(q[r], kv, bt[r], int(sl[r]),
                           st.page_table[r], st.page_cnt[r])
        errs.append((fout[r] - ref).abs().max().item())
    err = max(errs)
    ok = err <= 2e-3
    print(f"  [{'OK ' if ok else 'FAIL'}] StageB max-abs-err vs fp32 ref: "
          f"{err:.2e} (tol 2e-3)")
    return ok


def main():
    torch.manual_seed(0)
    ok = True
    for n_req, T in ((4, 32768), (1, 32768), (4, 65536)):
        ok &= run_case(n_req, T, mode=1)
    ok &= run_case(4, 32768, mode=0)
    print(f"\n{'BENCH OK' if ok else 'FAILURES PRESENT'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
