"""Recall + microbench for the Stage-A screen (KVCOMP_DYN_SCREEN path).

1. PLUMBING GATE (hard pass/fail): with mult -> inf (shortlist = everything)
   and KBITS=16 (bf16 rescore, bitwise the full-scan mass math), the screen
   pipeline must produce selection sets EXACTLY equal to the full-scan
   batched path, coverage bitwise-equal.
2. RECALL REPORT: selection-set recall / % identical sets / coverage delta
   (both measured under the FULL-scan page probabilities) vs the full-scan
   reference at p=.95 and b=10%, T = 8K / 32K synthetic heavy-tail,
   KBITS in {4, 16}, mult in {2, 4, 8}, 5 seeds.
3. TAG INVALIDATION: overwrite one selectable page's K content in place
   (physical-block-reuse stand-in) -> refresh must rebuild its metadata and
   selection must match a from-scratch reference.
4. GRAPH SAFETY: the whole screened pipeline captured in a CUDA graph;
   replays after in-place mutation of q AND of page content must be
   bit-identical to eager reruns (incremental rebuild INSIDE the graph).
5. MICROBENCH: us/layer + bytes at T = 32K / 51.2K for full-scan Stage A vs
   screened Stage A (KBITS 4 / 16), steady-state refresh, first-touch build,
   Stage B, dense FA3 decode.

Run (container, GPU 6/7 only):
  CUDA_VISIBLE_DEVICES=7 scripts/container_exec.sh bash -lc '<env block> \
    python vllm/kernels/test_screen.py'
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import selection_state                                          # noqa: E402
from select_pages import (_kv_views, BatchedDecodeState,        # noqa: E402
                          derive_page_params, select_pages_batched)
from sparse_decode import sparse_paged_decode_batched           # noqa: E402
from test_production import bench, dense_reference             # noqa: E402

DEV = "cuda"
N_KV, G, D = 8, 4, 128
H = N_KV * G
PAGE = 32
N_SINK, WIN_PAGES = 1, 16
TOPP_P, BUDGET_B = 0.95, 0.10


# --------------------------------------------------------------------------- #
# Batched synthetic case (heavy-tailed page masses, garbage pads)              #
# --------------------------------------------------------------------------- #
def build_batch(Ts, seed=0, page_logit_std=3.0):
    """Ts: per-request seq_len (0 = padded row). Disjoint physical blocks per
    request, permuted; non-request blocks + beyond-seq_len slots hold garbage.
    """
    torch.manual_seed(seed)
    n_req = len(Ts)
    npages = [(t + PAGE - 1) // PAGE for t in Ts]
    MP = max(max(npages), 2)
    nb = sum(npages) + 64
    scale = 1.0 / math.sqrt(D)
    kv_cache = torch.randn(nb, 2, PAGE, N_KV, D, device=DEV,
                           dtype=torch.bfloat16)
    q = torch.randn(n_req, H, D, device=DEV, dtype=torch.bfloat16)
    bt = torch.randint(0, nb, (n_req, MP + 3), device=DEV, dtype=torch.int32)
    perm = torch.randperm(nb, device=DEV)
    used = 0
    Kc, Vc = _kv_views(kv_cache)
    for r, (t, np_r) in enumerate(zip(Ts, npages)):
        if t == 0:
            continue
        blocks = perm[used:used + np_r]
        used += np_r
        K = torch.randn(np_r, PAGE, N_KV, D, device=DEV)
        V = torch.randn(np_r, PAGE, N_KV, D, device=DEV)
        qk = q[r].float().view(N_KV, G, D)
        u = qk.mean(1)
        u = u / u.norm(dim=-1, keepdim=True)
        proj = torch.einsum("kgd,kd->kg", qk, u).mean(1)
        off = torch.randn(N_KV, np_r, device=DEV) * page_logit_std
        shift = off / (proj.unsqueeze(1) * scale)
        K = K + shift.T[:, None, :, None] * u[None, None, :, :]
        Kc[blocks.long()] = K.to(torch.bfloat16)
        Vc[blocks.long()] = V.to(torch.bfloat16)
        bt[r, :np_r] = blocks.to(torch.int32)
    seq_lens = torch.tensor(Ts, device=DEV, dtype=torch.int32)
    return q, kv_cache, bt, seq_lens, npages, MP, scale


def make_state(n_req, MP):
    return BatchedDecodeState(DEV, n_req, N_KV, G, D, MP, BUDGET_B)


def run_stage_a(q, kv_cache, bt, seq_lens, st, n_req, scale, mode,
                **kw):
    derive_page_params(seq_lens, st, PAGE, WIN_PAGES, N_SINK)
    select_pages_batched(q, kv_cache, bt, seq_lens, st, n_req, scale,
                         mode, TOPP_P, N_SINK, **kw)


def snapshot(st, n_req):
    return dict(pt=st.page_table[:n_req].clone(),
                cnt=st.page_cnt[:n_req].clone(),
                cov=st.coverage[:n_req].clone(),
                probs=st.probs[:n_req].clone(),
                masses=st.masses[:n_req].clone())


def sets_of(snap, r, kv):
    c = int(snap["cnt"][r, kv])
    return set(snap["pt"][r, kv, :c].tolist())


# --------------------------------------------------------------------------- #
# 1+2: plumbing gate + recall/coverage report                                  #
# --------------------------------------------------------------------------- #
def compare(ref, scr, npages, n_req):
    """Per-(req, kv): identical?, recall, coverage of both sets under the
    FULL-scan probabilities (ref['probs'])."""
    ident, recall, cov_ref, cov_scr, reads_ref, reads_scr = [], [], [], [], [], []
    for r in range(n_req):
        if npages[r] == 0:
            continue
        for kv in range(N_KV):
            sref = sets_of(ref, r, kv)
            sscr = sets_of(scr, r, kv)
            ident.append(sref == sscr)
            recall.append(len(sref & sscr) / max(len(sref), 1))
            pr = ref["probs"][r, kv]                    # (G, MP) full probs
            iref = torch.tensor(sorted(sref), device=DEV, dtype=torch.long)
            iscr = torch.tensor(sorted(sscr), device=DEV, dtype=torch.long)
            cov_ref.append(pr[:, iref].sum(-1).mean().item())
            cov_scr.append(pr[:, iscr].sum(-1).mean().item())
            reads_ref.append(len(sref) / npages[r])
            reads_scr.append(len(sscr) / npages[r])
    n = len(ident)
    mean = lambda x: sum(x) / n
    return dict(n=n, ident=100.0 * sum(ident) / n, recall=mean(recall),
                recall_min=min(recall), dcov=mean(cov_ref) - mean(cov_scr),
                dcov_max=max(cr - cs for cr, cs in zip(cov_ref, cov_scr)),
                read_ref=mean(reads_ref), read_scr=mean(reads_scr))


def recall_report():
    print("== plumbing gate + recall vs full-scan (heavy-tail synthetic) ==")
    ok = True
    for T in (8192, 32768):
        # accumulate over seeds
        for mode, mtag in ((1, f"topp p={TOPP_P}"), (0, f"fixed b={BUDGET_B:.0%}")):
            rows = {}
            for seed in range(5):
                q, kv, bt, sl, npages, MP, scale = build_batch([T], seed=seed)
                st = make_state(1, MP)
                run_stage_a(q, kv, bt, sl, st, 1, scale, mode, screen=False)
                ref = snapshot(st, 1)
                selection_state.clear()
                # plumbing gate: exhaustive shortlist + bf16 rescore == full
                run_stage_a(q, kv, bt, sl, st, 1, scale, mode,
                            screen=True, mult=1 << 20, kbits=16)
                gate = compare(ref, snapshot(st, 1), npages, 1)
                if gate["ident"] != 100.0:
                    ok = False
                    print(f"  [FAIL] GATE T={T} {mtag} seed={seed}: "
                          f"mult=inf/kbits=16 not identical: {gate}")
                for kbits in (16, 4):
                    for mult in (2, 4, 8):
                        run_stage_a(q, kv, bt, sl, st, 1, scale, mode,
                                    screen=True, mult=mult, kbits=kbits)
                        c = compare(ref, snapshot(st, 1), npages, 1)
                        key = (kbits, mult)
                        acc = rows.setdefault(key, dict(
                            n=0, ident=0.0, recall=0.0, recall_min=1.0,
                            dcov=0.0, dcov_max=-1.0, read_ref=0.0,
                            read_scr=0.0))
                        acc["n"] += 1
                        for f in ("ident", "recall", "dcov", "read_ref",
                                  "read_scr"):
                            acc[f] += c[f]
                        acc["recall_min"] = min(acc["recall_min"],
                                                c["recall_min"])
                        acc["dcov_max"] = max(acc["dcov_max"], c["dcov_max"])
            print(f"  T={T} {mtag}  (5 seeds x {N_KV} kv-heads; ref read "
                  f"{rows[(16, 4)]['read_ref'] / rows[(16, 4)]['n'] * 100:.1f}%)")
            print(f"    {'kbits':>5} {'mult':>4} {'ident%':>7} {'recall':>7} "
                  f"{'rec_min':>7} {'dcov':>8} {'dcov_max':>8} {'read%':>6}")
            for (kbits, mult), a in sorted(rows.items()):
                n = a["n"]
                print(f"    {kbits:>5} {mult:>4} {a['ident'] / n:>7.1f} "
                      f"{a['recall'] / n:>7.3f} {a['recall_min']:>7.3f} "
                      f"{a['dcov'] / n:>8.4f} {a['dcov_max']:>8.4f} "
                      f"{a['read_scr'] / n * 100:>6.1f}")
    return ok


# --------------------------------------------------------------------------- #
# 3: tag invalidation (physical block reuse stand-in)                          #
# --------------------------------------------------------------------------- #
def tag_invalidation():
    print("\n== tag invalidation (in-place page rewrite) ==")
    q, kv, bt, sl, npages, MP, scale = build_batch([8192], seed=11)
    st = make_state(1, MP)
    selection_state.clear()
    run_stage_a(q, kv, bt, sl, st, 1, scale, 1, screen=True, mult=4, kbits=4)
    # rewrite a mid-context page's K in place (same physical block id)
    K, _ = _kv_views(kv)
    p_hit = npages[0] // 2
    blk = int(bt[0, p_hit])
    torch.manual_seed(999)
    K[blk] = torch.randn(PAGE, N_KV, D, device=DEV) * 3.0
    # rerun WITH stale state (tags must catch the rewrite) ...
    run_stage_a(q, kv, bt, sl, st, 1, scale, 1, screen=True, mult=4, kbits=4)
    got = snapshot(st, 1)
    env_after = selection_state._META[
        (K.data_ptr(), True)].env[blk].clone()
    # ... vs a from-scratch metadata build on identical content
    selection_state.clear()
    run_stage_a(q, kv, bt, sl, st, 1, scale, 1, screen=True, mult=4, kbits=4)
    want = snapshot(st, 1)
    env_fresh = selection_state._META[(K.data_ptr(), True)].env[blk]
    env_ok = torch.equal(env_after, env_fresh)
    sel_ok = all(sets_of(got, 0, k) == sets_of(want, 0, k)
                 for k in range(N_KV))
    lo_true = K[blk].float().amin(0)                         # (N_KV, D)
    env_lo_ok = torch.allclose(env_fresh[:, 0].float(), lo_true.float(),
                               atol=0.05, rtol=0.02)
    ok = env_ok and sel_ok and env_lo_ok
    print(f"  [{'OK ' if ok else 'FAIL'}] rebuilt-env==fresh-env: {env_ok}, "
          f"selection==fresh: {sel_ok}, env-lo matches content: {env_lo_ok}")
    return ok


# --------------------------------------------------------------------------- #
# 3.5: CERT path (KVCOMP_DYN_CERT): sets must equal the full scan EXACTLY     #
# on every input (that is the certificate's guarantee — rate only moves      #
# latency), across mults / lengths / seeds; report the certificate rate.     #
# --------------------------------------------------------------------------- #
def cert_gate():
    print("\n== CERT path: sets == full-scan EXACTLY (fixed-b, all inputs) ==")
    ok = True
    # page_logit_std sweep: 3 = production-like heavy tail (loose envelope
    # bounds -> certificate rarely fires -> exercises the FALLBACK branch);
    # 30/100 = extreme separation (certificate fires -> exercises the
    # CERTIFIED branch's set-exactness, the soundness-critical case).
    for T, seeds, std in ((8192, range(5), 3.0), (32768, range(3), 3.0),
                          (8192, range(3), 30.0), (8192, range(3), 100.0)):
        for mult in (2, 3, 4):
            rates, ident = [], True
            for seed in seeds:
                q, kv, bt, sl, npages, MP, scale = build_batch(
                    [T], seed=seed, page_logit_std=std)
                st = make_state(1, MP)
                run_stage_a(q, kv, bt, sl, st, 1, scale, 0, screen=False,
                            cert=False)
                ref = snapshot(st, 1)
                selection_state.clear()
                run_stage_a(q, kv, bt, sl, st, 1, scale, 0, cert=True,
                            mult=mult)
                got = snapshot(st, 1)
                same = all(sets_of(ref, 0, k) == sets_of(got, 0, k)
                           for k in range(N_KV))
                ident &= same
                rates.append(st.cert[:1].float().mean().item())
            ok &= ident
            print(f"  [{'OK ' if ident else 'FAIL'}] T={T} std={std:.0f} "
                  f"mult={mult}: sets identical={ident}, cert-rate="
                  f"{sum(rates) / len(rates):.3f}")
    # mixed batch incl. short + padded rows
    q, kv, bt, sl, npages, MP, scale = build_batch([32768, 8205, 301, 0],
                                                   seed=9)
    st = make_state(4, MP)
    run_stage_a(q, kv, bt, sl, st, 4, scale, 0, screen=False, cert=False)
    ref = snapshot(st, 4)
    selection_state.clear()
    run_stage_a(q, kv, bt, sl, st, 4, scale, 0, cert=True, mult=3)
    got = snapshot(st, 4)
    same = all(sets_of(ref, r, k) == sets_of(got, r, k)
               for r in range(3) for k in range(N_KV))
    pad_ok = int(got["cnt"][3].sum()) == 0
    ok &= same and pad_ok
    print(f"  [{'OK ' if same and pad_ok else 'FAIL'}] mixed batch "
          f"(32K/partial/short/padded): sets identical={same}, "
          f"padded empty={pad_ok}")

    # cert-v2 coverage lower bound: SOUND (covlb <= true coverage of the
    # selected set under the FULL-scan probabilities) and non-degenerate
    # (fires somewhere on separated data)
    q, kv, bt, sl, npages, MP, scale = build_batch([16384], seed=21,
                                                   page_logit_std=8.0)
    st = make_state(1, MP)
    run_stage_a(q, kv, bt, sl, st, 1, scale, 0, screen=False, cert=False)
    ref = snapshot(st, 1)                     # full-scan probs = ground truth
    selection_state.clear()
    run_stage_a(q, kv, bt, sl, st, 1, scale, 0, cert=True, mult=4)
    got = snapshot(st, 1)
    covlb = st.covlb[:1].view(N_KV, G).cpu()
    sound = True
    for k in range(N_KV):
        idx = torch.tensor(sorted(sets_of(got, 0, k)), dtype=torch.long)
        true_cov = ref["probs"][0, k][:, idx].sum(-1).cpu()   # (G,)
        sound &= bool((covlb[k] <= true_cov + 1e-5).all())
    fired = bool((covlb > 0.5).any())
    ok &= sound
    print(f"  [{'OK ' if sound else 'FAIL'}] cert-v2 covlb SOUND "
          f"(<= true coverage): {sound}; fires>0.5 somewhere: {fired} "
          f"(mean covlb {covlb.mean():.3f})")
    return ok


def transfer_gate():
    print("\n== TRANSFER mode: conserved total, greedy-optimal reallocation ==")
    import select_pages as SPmod
    ok = True
    ABS = 30
    for T, seed in ((8192, 3), (32768, 1)):
        q, kv, bt, sl, npages, MP, scale = build_batch([T], seed=seed)
        st = make_state(1, MP)
        derive_page_params(sl, st, PAGE, 1, N_SINK, abs_pages=ABS)
        # rigid arm (abs per-head budget, no transfers)
        select_pages_batched(q, kv, bt, sl, st, 1, scale, 0, TOPP_P, N_SINK,
                             screen=False, cert=False, transfer=False)
        keep_r = st.keepg[:1].clone().float()
        cov_r = st.coverage[:1].clone()
        picks_r = int(keep_r.sum())
        # transfer arm (same conserved total)
        SPmod.BUDGET_ABS_ENV = ABS
        select_pages_batched(q, kv, bt, sl, st, 1, scale, 0, TOPP_P, N_SINK,
                             screen=False, cert=False, transfer=True)
        keep_t = st.keepg[:1].clone().float()
        cov_t = st.coverage[:1].clone()
        picks_t = int(keep_t.sum())
        k_total = ABS * N_KV * G
        # torch reference: global top-K on independently computed probs
        m = st.masses[0].float()                       # (n_kv, G, MP)
        pr = torch.softmax(torch.where(torch.isfinite(m), m, -torch.inf)
                           .view(N_KV * G, -1), dim=-1).view(N_KV, G, -1)
        S_hi = int(st.n_sel_hi[0])
        selm = torch.zeros_like(pr, dtype=torch.bool)
        selm[:, :, N_SINK:S_hi] = True
        selm[:, :, npages[0]:] = False
        psel = torch.where(selm, pr, torch.zeros_like(pr))
        tau = psel.reshape(-1).topk(k_total).values[-1]
        ref_keep = (psel > 0) & (psel >= tau)
        same = torch.equal(ref_keep[..., :npages[0]].float(),
                           keep_t[0][..., :npages[0]])
        conserved = abs(picks_t - k_total) <= N_KV * G   # tie slack
        better = float(cov_t.sum() - cov_r.sum()) >= -1e-4
        ok &= same and conserved and better
        print(f"  [{'OK ' if same and conserved and better else 'FAIL'}] "
              f"T={T}: keep==torch-ref {same}; picks {picks_t} vs "
              f"K_total {k_total} (rigid {picks_r}); coverage "
              f"transfer {float(cov_t.mean()):.4f} >= rigid "
              f"{float(cov_r.mean()):.4f}: {better}")
    # graph replay == eager
    q, kv, bt, sl, npages, MP, scale = build_batch([8192], seed=6)
    st = make_state(1, MP)
    derive_page_params(sl, st, PAGE, 1, N_SINK, abs_pages=ABS)
    out = torch.empty(1, H, D, device=DEV, dtype=torch.bfloat16)

    def pipeline():
        derive_page_params(sl, st, PAGE, 1, N_SINK, abs_pages=ABS)
        select_pages_batched(q, kv, bt, sl, st, 1, scale, 0, TOPP_P, N_SINK,
                             screen=False, cert=False, transfer=True)
        sparse_paged_decode_batched(q, kv, bt, sl, st, 1, scale, out)

    g = _capture(pipeline)
    q.copy_(torch.randn_like(q.float()).to(q.dtype))
    g.replay(); torch.cuda.synchronize()
    rep = (st.page_table[:1].clone(), st.page_cnt[:1].clone(), out.clone())
    pipeline(); torch.cuda.synchronize()
    same = (torch.equal(rep[0], st.page_table[:1])
            and torch.equal(rep[1], st.page_cnt[:1])
            and torch.equal(rep[2], out))
    ok &= same
    print(f"  [{'OK ' if same else 'FAIL'}] graph replay == eager: {same}")
    return ok


def cert_graph_safety():
    print("\n== CERT path: CUDA-graph replay == eager after q/KV mutation ==")
    q, kv, bt, sl, npages, MP, scale = build_batch([8192], seed=4)
    st = make_state(1, MP)
    selection_state.clear()
    out = torch.empty(1, H, D, device=DEV, dtype=torch.bfloat16)

    def pipeline():
        derive_page_params(sl, st, PAGE, WIN_PAGES, N_SINK)
        select_pages_batched(q, kv, bt, sl, st, 1, scale, 0, TOPP_P, N_SINK,
                             cert=True, mult=3)
        sparse_paged_decode_batched(q, kv, bt, sl, st, 1, scale, out)

    g = _capture(pipeline)
    ok = True
    K, _ = _kv_views(kv)
    for tag, mutate in (
            ("q-mutation", lambda: q.copy_(
                torch.randn_like(q.float()).to(q.dtype))),
            ("page-rewrite", lambda: K[int(bt[0, npages[0] // 3])].copy_(
                torch.randn(PAGE, N_KV, D, device=DEV).to(K.dtype) * 2.5))):
        torch.manual_seed(hash(tag) % (1 << 31))
        mutate()
        g.replay()
        torch.cuda.synchronize()
        rep = (snapshot(st, 1), out.clone())
        pipeline()
        torch.cuda.synchronize()
        eag = (snapshot(st, 1), out.clone())
        same = (torch.equal(rep[0]["pt"], eag[0]["pt"])
                and torch.equal(rep[0]["cnt"], eag[0]["cnt"])
                and torch.equal(rep[1], eag[1]))
        nan_free = not rep[1].isnan().any()
        ok &= same and nan_free
        print(f"  [{'OK ' if same and nan_free else 'FAIL'}] {tag}: "
              f"replay==eager {same}, nan-free {nan_free}")
    return ok


# --------------------------------------------------------------------------- #
# 4: CUDA-graph capture / replay with in-graph incremental rebuild            #
# --------------------------------------------------------------------------- #
def graph_safety():
    print("\n== CUDA-graph capture: replay == eager after q AND KV mutation ==")
    q, kv, bt, sl, npages, MP, scale = build_batch([8192], seed=3)
    st = make_state(1, MP)
    selection_state.clear()
    out = torch.empty(1, H, D, device=DEV, dtype=torch.bfloat16)

    def pipeline():
        derive_page_params(sl, st, PAGE, WIN_PAGES, N_SINK)
        select_pages_batched(q, kv, bt, sl, st, 1, scale, 1, TOPP_P, N_SINK,
                             screen=True, mult=4, kbits=4)
        sparse_paged_decode_batched(q, kv, bt, sl, st, 1, scale, out)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            pipeline()                       # warmup: allocs + compiles here
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        pipeline()

    ok = True
    K, _ = _kv_views(kv)
    for tag, mutate in (
            ("q-mutation", lambda: q.copy_(torch.randn_like(q.float()).to(q.dtype))),
            ("page-rewrite", lambda: K[int(bt[0, npages[0] // 3])].copy_(
                torch.randn(PAGE, N_KV, D, device=DEV).to(K.dtype) * 2.5))):
        torch.manual_seed(hash(tag) % (1 << 31))
        mutate()
        g.replay()
        torch.cuda.synchronize()
        rep = (snapshot(st, 1), out.clone())
        pipeline()                            # eager rerun, same inputs
        torch.cuda.synchronize()
        eag = (snapshot(st, 1), out.clone())
        same = (torch.equal(rep[0]["pt"], eag[0]["pt"])
                and torch.equal(rep[0]["cnt"], eag[0]["cnt"])
                and torch.equal(rep[0]["masses"], eag[0]["masses"])
                and torch.equal(rep[1], eag[1]))
        nan_free = not rep[1].isnan().any()
        ok &= same and nan_free
        print(f"  [{'OK ' if same and nan_free else 'FAIL'}] {tag}: "
              f"replay==eager {same}, nan-free {nan_free}")
    return ok


# --------------------------------------------------------------------------- #
# padded + mixed-length batch sanity                                           #
# --------------------------------------------------------------------------- #
def mixed_batch():
    print("\n== mixed batch (32K / 8205 partial-page / short 301 / padded 0) ==")
    q, kv, bt, sl, npages, MP, scale = build_batch([32768, 8205, 301, 0],
                                                   seed=5)
    st = make_state(4, MP)
    run_stage_a(q, kv, bt, sl, st, 4, scale, 1, screen=False)
    ref = snapshot(st, 4)
    selection_state.clear()
    run_stage_a(q, kv, bt, sl, st, 4, scale, 1, screen=True, mult=4, kbits=4)
    scr = snapshot(st, 4)
    # short row (r=2): attend-all in both paths -> identical sets; padded row
    # (r=3): cnt 0 in both.
    short_ok = all(sets_of(ref, 2, k) == sets_of(scr, 2, k)
                   for k in range(N_KV))
    pad_ok = int(scr["cnt"][3].sum()) == 0 == int(ref["cnt"][3].sum())
    rec = compare(ref, scr, npages, 3)        # long rows recall (r=0,1 (+2))
    ok = short_ok and pad_ok
    print(f"  [{'OK ' if ok else 'FAIL'}] short-row exact: {short_ok}, "
          f"padded-row empty: {pad_ok}; long-row recall={rec['recall']:.3f} "
          f"ident={rec['ident']:.0f}%")
    return ok


# --------------------------------------------------------------------------- #
# 5: microbench (CUDA-graph replay = the production steady-state cost; the    #
# pipelines run INSIDE full cudagraphs in serving, so eager launch overhead   #
# is not representative)                                                       #
# --------------------------------------------------------------------------- #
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


def microbench():
    print(f"\n== microbench page={PAGE} n_kv={N_KV} G={G} d={D} bf16, "
          f"CUDA-graph replay ({torch.cuda.get_device_name(0)}) ==")
    for n_req, T in ((1, 32768), (1, 51200), (4, 32768), (4, 51200)):
        q, kv, bt, sl, npages, MP, scale = build_batch([T] * n_req, seed=0)
        np0 = npages[0]
        st = make_state(n_req, MP)
        selection_state.clear()
        K, _ = _kv_views(kv)

        derive_page_params(sl, st, PAGE, WIN_PAGES, N_SINK)

        def stage_a(screen, kbits=4):
            select_pages_batched(q, kv, bt, sl, st, n_req, scale, 1, TOPP_P,
                                 N_SINK, screen=screen, mult=4, kbits=kbits)

        # compile + allocate meta, then first-touch build cost (one full
        # K read for the layer, once per request lifetime)
        stage_a(True, 4)
        stage_a(True, 16)
        selection_state.clear()
        meta = selection_state.get_meta(K, need_kq=True)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        e0.record()
        selection_state.refresh(meta, K, bt, sl, n_req)
        e1.record()
        torch.cuda.synchronize()
        t_build = e0.elapsed_time(e1) * 1e3

        g_refresh = _capture(
            lambda: selection_state.refresh(meta, K, bt, sl, n_req))
        t_refresh = bench(g_refresh.replay)
        g_full = _capture(lambda: stage_a(False))
        t_full = bench(g_full.replay)
        g_s4 = _capture(lambda: stage_a(True, 4))
        t_s4 = bench(g_s4.replay)
        g_s16 = _capture(lambda: stage_a(True, 16))
        t_s16 = bench(g_s16.replay)

        # stage B on the topp-screened selection + dense reference
        stage_a(True, 4)
        out = torch.empty(n_req, H, D, device=DEV, dtype=torch.bfloat16)
        g_b = _capture(lambda: sparse_paged_decode_batched(
            q, kv, bt, sl, st, n_req, scale, out))
        t_b = bench(g_b.replay)
        read_frac = st.page_cnt[0].sum().item() / (N_KV * np0)
        n_short = st.shortmask[0, :, :np0].sum().item() / N_KV
        dense_fn, dense_name = dense_reference(q[0], kv, bt[0], np0, T, scale)
        t_dense = bench(dense_fn) * n_req      # per-request kernel, scaled

        # bytes/layer for the whole batch (K reads; Stage A reads no V)
        mb = n_req / 1e6
        b_full = np0 * PAGE * N_KV * D * 2 * mb
        nfull = T // PAGE
        n_always = N_SINK + min(WIN_PAGES, np0)
        b_env = (np0 - n_always) * N_KV * 2 * D * 2 * mb
        b_tag = nfull * N_KV * selection_state.TAGW * 2 * 2 * mb
        b_kq = n_short * N_KV * (PAGE * D // 2 + 2 * D * 2) * mb
        b_k16 = n_short * N_KV * PAGE * D * 2 * mb
        b_alw = n_always * N_KV * PAGE * D * 2 * mb
        b_s4 = b_env + b_tag + b_kq + b_alw
        b_s16 = b_env + b_tag + b_k16 + b_alw
        b_dense = 2 * T * N_KV * D * 2 * mb

        hdr = (f"{'bs=' + str(n_req) + ' T=' + str(T):<20}{'us/layer':>10}"
               f"{'MB(K-bytes)':>12}{'bytes vs full-A':>16}")
        print(hdr)
        print("-" * len(hdr))
        rows = [
            ("StageA full-scan", t_full, b_full, 1.0),
            ("StageA screen i4", t_s4, b_s4, b_full / b_s4),
            ("StageA screen bf16", t_s16, b_s16, b_full / b_s16),
            ("  refresh steady", t_refresh, b_tag, float("nan")),
            ("  first build", t_build, b_full, float("nan")),
            ("StageB (topp95)", t_b, 2 * read_frac * b_full, float("nan")),
            ("dense FA3", t_dense, b_dense, float("nan")),
        ]
        for tag, t, b, x in rows:
            xs = f"{x:>15.1f}x" if x == x else f"{'-':>16}"
            print(f"{tag:<20}{t:>10.1f}{b:>12.1f}{xs}")
        print(f"  [dense = {dense_name} x{n_req}; topp95 attended "
              f"{read_frac * 100:.1f}% of pages; shortlist {n_short:.0f} "
              f"pages/kv (mult=4, "
              f"b={math.ceil(BUDGET_B * (np0 - WIN_PAGES - N_SINK))})]")


def main():
    torch.manual_seed(0)
    ok = recall_report()
    ok &= tag_invalidation()
    ok &= cert_gate()
    ok &= cert_graph_safety()
    ok &= transfer_gate()
    ok &= graph_safety()
    ok &= mixed_batch()
    microbench()
    print(f"\n{'ALL GATES PASSED' if ok else 'GATE FAILURES PRESENT'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
