"""ParisKV parity gate: prove the pure-torch selection reproduces ParisKV's
documented selection, WITHOUT building any .cu and WITHOUT fast-hadamard-transform.

Each check compares against a SHIPPED baselines/ParisKV artifact:
  P1 FWHT            == dense Sylvester Hadamard H_128 (orthonormal @ 1/sqrt(128))
  P2 V_omega         == turboquant/codebooks/..._rabitq_sign.json angular_signs
  P3 magnitude table == codebooks/magnitude_levels_m8_4bit.json (+ polar_cache hardcode)
  P4 unpack_4bit     == rerank.py::_unpack_4bit_codes  (bit-exact)
  P5 RaBitQ rerank   == rerank.py::rerank_rabitq_ref selection (candidate=all)
  P6 6-tier collision== sum of collision.py::update_cache_cnt_ref over the 6 tiers
                        (the shipped single-tier torch reference == fused-CUDA per tier)

Run inside the sm_120 container on a GPU node:
  python -c "import pariskv.test_parity as t; t.main()"
"""
from __future__ import annotations

import importlib.util
import json
import math
import os

import torch

from . import encode as E
from . import select as S

PARIS = os.environ.get(
    "PARISKV_REPO",
    "/lustre/nvwulf/scratch/jungshwang/locks/baselines/ParisKV")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _dense_hadamard(n, device):
    """Sylvester (natural-order) +-1 Hadamard matrix H_n."""
    H = torch.ones(1, 1, device=device)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H


def test_fwht(device):
    n = 128
    # float64: the FWHT IS the Sylvester Hadamard transform exactly (fp32 differs
    # from a dense matmul only by 128-term reduction-order rounding, ~1e-3 rel).
    H = _dense_hadamard(n, device).double()
    x = torch.randn(5, n, device=device, dtype=torch.float64)
    ref = (x @ H.t())                       # H symmetric; H @ x per row
    got = E.fwht(x)
    err = (got - ref).abs().max().item()
    # orthonormal check at 1/sqrt(n) (fp32, the runtime dtype)
    scale = 1.0 / math.sqrt(n)
    xf = x.float()
    rot = E.fwht(xf) * scale
    norm_err = (rot.norm(dim=-1) - xf.norm(dim=-1)).abs().max().item()
    ok = err < 1e-9 and norm_err < 1e-3
    print(f"P1 FWHT: max|fwht-H@x|(f64)={err:.2e}  orthonormal_norm_err(f32)="
          f"{norm_err:.2e}  -> {'PASS' if ok else 'FAIL'}")
    return ok


def test_v_omega(device):
    p = f"{PARIS}/turboquant/codebooks/codebook_d128_m8_Kr1_Kw256_rabitq_sign.json"
    d = json.load(open(p))
    ref = torch.tensor(d["angular_signs"], device=device, dtype=torch.float32)
    ref = torch.where(ref >= 0, 1.0, -1.0)
    got = E.make_v_omega(device)
    ok = torch.equal(got, ref)
    print(f"P2 V_omega centroids vs json angular_signs: shape {tuple(got.shape)} "
          f"bit-exact={ok} -> {'PASS' if ok else 'FAIL'}")
    return ok


def test_mag(device):
    p = f"{PARIS}/codebooks/magnitude_levels_m8_4bit.json"
    d = json.load(open(p))
    thr = torch.tensor(d["thresholds"])
    cen = torch.tensor(d["centers"])
    my_thr = torch.tensor(E.MAG_THRESHOLDS)
    my_cen = torch.tensor(E.MAG_CENTERS)
    dthr = (my_thr - thr).abs().max().item()
    dcen = (my_cen - cen).abs().max().item()
    # our runtime table is polar_cache.py's hardcode; matches json to Monte-Carlo dp
    ok = dthr < 5e-4 and dcen < 5e-4
    print(f"P3 magnitude table vs json: max|Δthr|={dthr:.2e} max|Δcenters|={dcen:.2e} "
          f"(runtime hardcode = polar_cache.py) -> {'PASS' if ok else 'FAIL'}")
    return ok


def test_unpack(device):
    rr = _load(f"{PARIS}/cache_hub/rerank/rerank.py", "paris_rerank_ref")
    packed = torch.randint(0, 256, (3, 4, 7, 5, E.M // 2), device=device, dtype=torch.uint8)
    s_ref, t_ref = rr._unpack_4bit_codes(packed, m=E.M)
    s_got, t_got = E.unpack_4bit(packed, m=E.M)
    ok = torch.equal(s_got.to(s_ref.dtype), s_ref) and torch.equal(t_got, t_ref)
    # round-trip: pack then unpack recovers signs/mags
    sign_bool = torch.randint(0, 2, (2, 6, E.M), device=device).bool()
    mag = torch.randint(0, 8, (2, 6, E.M), device=device)
    rp = E._pack_4bit(sign_bool, mag)
    s2, t2 = E.unpack_4bit(rp, m=E.M)
    rt = torch.equal((s2 > 0), sign_bool) and torch.equal(t2, mag.to(torch.int64))
    print(f"P4 unpack_4bit vs rerank._unpack_4bit_codes bit-exact={ok}; "
          f"pack/unpack round-trip={rt} -> {'PASS' if ok and rt else 'FAIL'}")
    return ok and rt


def test_rerank(device):
    """MY rabitq_rerank top-k over ALL candidates == rerank_rabitq_ref selection
    with candidate_ratio=1.0 (so the coarse filter is a no-op and we test purely
    the RaBitQ inner-product scoring, in fp32 for determinism)."""
    rr = _load(f"{PARIS}/cache_hub/rerank/rerank.py", "paris_rerank_ref")
    bs, kv, Bd, m = 1, 8, E.B, E.M
    kv_len, final_topk = 512, 100
    torch.manual_seed(0)
    sign = torch.randint(0, 2, (bs, kv, Bd, kv_len, m), device=device)
    mag = torch.randint(0, 8, (bs, kv, Bd, kv_len, m), device=device)
    v4 = (sign << 3) | mag
    key_4bit = ((v4[..., 1::2] << 4) | v4[..., 0::2]).to(torch.uint8)      # [bs,kv,B,L,m//2]
    weight = torch.randn(bs, kv, Bd, kv_len, device=device).abs()          # fp32
    q_blocks = torch.randn(bs, kv, Bd, m, device=device)                   # fp32
    q_norm = torch.randn(bs, kv, 1, device=device).abs() + 0.1
    centers = torch.tensor(E.MAG_CENTERS, device=device, dtype=torch.float32)

    # distinct cache_cnt so _coarse_filter keeps all keys in a stable order
    cache_cnt = torch.arange(kv_len, 0, -1, device=device).to(torch.int32)
    cache_cnt = cache_cnt.view(1, 1, kv_len).expand(bs, kv, kv_len).contiguous()
    ref_idx = rr.rerank_rabitq_ref(cache_cnt, key_4bit, weight, q_blocks, q_norm,
                                   centers, candidate_ratio=1.0,
                                   final_topk=final_topk, B=Bd, m=m)        # [bs,kv,topk]

    # MY path: coarse = all keys, rabitq_rerank, top final_topk
    coarse = torch.arange(kv_len, device=device).view(1, kv_len).expand(kv, kv_len)
    approx = S.rabitq_rerank(coarse.contiguous(), q_blocks[0], q_norm[0, :, 0],
                             weight[0], key_4bit[0], centers)               # [kv, L]
    _, rr_idx = torch.topk(approx, final_topk, dim=-1)
    got = torch.gather(coarse, 1, rr_idx)                                  # [kv, topk]

    # compare selected SETS per kv-head (rank ties in the estimator are inherent)
    jac = []
    for h in range(kv):
        a = set(ref_idx[0, h].tolist())
        b = set(got[h].tolist())
        jac.append(len(a & b) / len(a | b))
    mj = sum(jac) / len(jac)
    ok = mj > 0.999
    print(f"P5 RaBitQ rerank vs rerank_rabitq_ref: mean Jaccard(top-{final_topk})="
          f"{mj:.4f} -> {'PASS' if ok else 'FAIL'}")
    return ok


def test_collision(device):
    """MY 6-tier collision_counts == sum over 6 tiers of the shipped single-tier
    reference collision.py::update_cache_cnt_ref (tier cluster-cutoffs derived the
    same way: #clusters whose before-cumsum key-count < tier threshold)."""
    col = _load(f"{PARIS}/cache_hub/collision/collision.py", "paris_collision_ref")
    kv, Bd, K, kv_len = 8, E.B, E.K_OMEGA, 4096
    coll_ratio = 0.25
    torch.manual_seed(1)
    q_blocks = torch.randn(kv, Bd, E.M, device=device)
    v_omega = E.make_v_omega(device)
    codebook = torch.randint(0, K, (kv, Bd, kv_len), device=device, dtype=torch.uint8)
    counts = torch.zeros(kv, Bd, K, device=device, dtype=torch.int32)
    cbl = codebook.to(torch.int64)
    counts.scatter_add_(2, cbl, torch.ones_like(cbl, dtype=torch.int32))

    got = S.collision_counts(q_blocks, v_omega, codebook, counts, kv_len, coll_ratio)  # [kv, L]

    # reference: rank clusters by q.c, per tier cutoff = #clusters with cumcount<thr,
    # sum shipped single-tier update_cache_cnt_ref over the 6 tiers.
    scores = torch.matmul(q_blocks, v_omega.t())
    order = scores.argsort(dim=-1, descending=True)
    counts_sorted = torch.gather(counts.to(torch.int64), -1, order)
    before = torch.cumsum(counts_sorted, -1) - counts_sorted
    tier_counts = [int(math.ceil(kv_len * coll_ratio * r)) for r in S.TIER_RATIOS]
    order_b = order.unsqueeze(0).to(torch.int32)                # [1,kv,B,K]
    cb_b = codebook.unsqueeze(0)                                # [1,kv,B,L]
    ref = torch.zeros(1, kv, kv_len, device=device, dtype=torch.int32)
    for tc in tier_counts:
        ncl = (before < tc).sum(-1).to(torch.int32).unsqueeze(0)   # [1,kv,B]
        ref = ref + col.update_cache_cnt_ref(order_b, ncl, cb_b)
    ok = torch.equal(got, ref[0])
    md = (got.to(torch.int64) - ref[0].to(torch.int64)).abs().max().item()
    print(f"P6 6-tier collision vs sum(update_cache_cnt_ref): max|Δ|={md} "
          f"bit-exact={ok} -> {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    assert torch.cuda.is_available(), "parity gate runs on GPU"
    dev = torch.device("cuda")
    results = [
        test_fwht(dev), test_v_omega(dev), test_mag(dev), test_unpack(dev),
        test_rerank(dev), test_collision(dev),
    ]
    print(f"\nPARITY GATE: {sum(results)}/{len(results)} PASS")
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
