"""ShadowKV parity gate: prove src/shadowkv reproduces the OFFICIAL selection.

Unlike a hand-transcribed reference, this gate LOADS AND EXECUTES the real
``baselines/ShadowKV/models/kv_cache.py::ShadowKVCache`` (the class the official
repo documents at :110 as the accuracy implementation) and diffs our port against
it.  The two unavailable native imports (``kernels.shadowkv`` and the CUDA
gather-gemm in ``models.tensor_op``) are stubbed in sys.modules; ShadowKVCache
itself touches NEITHER on the accuracy path -- every op it runs is pure torch.

Runs entirely on CPU (no GPU burned):
  scripts/container_exec.sh env PYTHONPATH=$ROOT/src python -m shadowkv.test_parity

Checks
  S1 RoPE inverse       unapply(apply(x)) == x  (we must un-RoPE the paged cache
                        to recover the PRE-RoPE keys ShadowKV takes its SVD on)
  S2 low-rank basis     lowrank_basis_gram reconstruction == get_svd reconstruction
  S3 landmarks/outliers our build_landmarks == official prefill_kv_cache state
  S4 CHUNK KEEP-SET     our select_chunks == official get_retrieval_position_ids
  S5 reconstruction     our reconstruct_keys == official get_key_cache
  S6 ANTI-INFLATION     the attended keys are the LOW-RANK rebuild, NOT exact keys
  S7 budget fairness    achieved attended tokens/KV-head <= B on the shared axis
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types

import torch

print = __import__("functools").partial(print, flush=True)  # incremental gate output

from . import reference as R
from . import rope as RP
from .config import ShadowkvConfig

SHADOW = os.environ.get(
    "SHADOWKV_REPO",
    "/lustre/nvwulf/scratch/jungshwang/locks/baselines/ShadowKV")


def _load_official():
    """Import the official kv_cache.py with its native-only deps stubbed out."""
    tensor_op = types.ModuleType("models.tensor_op")
    tensor_op.batch_gather_gemm_rotary_pos_emb_cuda = None      # unused on this path
    models_pkg = types.ModuleType("models")
    models_pkg.__path__ = [f"{SHADOW}/models"]
    kernels_pkg = types.ModuleType("kernels")
    kernels_pkg.shadowkv = None                                  # unused on this path
    sys.modules.setdefault("models", models_pkg)
    sys.modules["models.tensor_op"] = tensor_op
    sys.modules.setdefault("kernels", kernels_pkg)

    path = f"{SHADOW}/models/kv_cache.py"
    spec = importlib.util.spec_from_file_location("official_kv_cache", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Cfg:
    """Minimal stand-in for the HF config the official class reads."""
    def __init__(self, n_layers, n_q, n_kv, head_dim):
        self.num_hidden_layers = n_layers
        self.num_attention_heads = n_q
        self.num_key_value_heads = n_kv
        self.hidden_size = n_q * head_dim


# --------------------------------------------------------------------------- #
# Context length of the fixture. The gate is a SELECTION-identity test, not an
# accuracy measurement, so any L with enough chunks exercises every code path;
# CPU torch.svd on (L, 1024) is the runtime cost, hence the env knob.
PARITY_L = int(os.environ.get("SHADOWKV_PARITY_L", "2048"))


def _fixture(seed=0, L=None, n_kv=8, n_q=32, d=128):
    """A realistic PRE-RoPE key cache: low-rank-ish + noise, RoPE'd for the cache."""
    L = PARITY_L if L is None else L
    g = torch.Generator().manual_seed(seed)
    basis = torch.randn(300, n_kv * d, generator=g)
    coef = torch.randn(L, 300, generator=g)
    pre = (coef @ basis / 20.0 + 0.15 * torch.randn(L, n_kv * d, generator=g))
    pre = pre.view(1, L, n_kv, d).transpose(1, 2).contiguous().to(torch.float32)
    q = torch.randn(1, n_q, 1, d, generator=g)
    v = torch.randn(1, n_kv, L, d, generator=g)
    return pre, q, v


def _rope_pair(L, hf_id, device):
    inv = RP.inv_freq_for_model(hf_id, device) if hf_id else \
        RP.llama3_inv_freq(128, 500000.0,
                           {"rope_type": "llama3", "factor": 8.0,
                            "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                            "original_max_position_embeddings": 8192}, device)
    return inv, torch.arange(L, device=device)


# --------------------------------------------------------------------------- #
def test_rope_inverse(hf_id):
    L, n_kv, d = 512, 8, 128
    inv, pos = _rope_pair(L, hf_id, torch.device("cpu"))
    x = torch.randn(n_kv, L, d)
    y = RP.apply_rope(x, inv, pos)
    back = RP.unapply_rope(y, inv, pos)
    err = (back - x).abs().max().item()
    moved = (y - x).abs().max().item()
    ok = err < 1e-4 and moved > 1e-2
    print(f"S1 RoPE inverse: max|unapply(apply(x))-x|={err:.2e} "
          f"(rotation is non-trivial: max|y-x|={moved:.2f}) -> {'PASS' if ok else 'FAIL'}")
    return ok


def test_lowrank_basis(rank=160):
    pre, _, _ = _fixture()
    n_kv, d = pre.shape[1], pre.shape[3]
    U, SV = R.get_svd(pre, rank, n_kv, d)                 # official torch.svd
    W, SV2 = R.lowrank_basis_gram(pre, rank, n_kv, d)     # runtime reformulation
    pos = torch.arange(pre.shape[2]).view(1, 1, -1).expand(1, n_kv, -1)
    a = R.reconstruct_keys(U, SV, pos)
    b = R.reconstruct_keys(W, SV2, pos)
    rel = ((a - b).norm() / a.norm()).item()
    # both must be the SAME rank-r truncation of the same matrix
    ok = rel < 2e-3
    print(f"S2 low-rank basis: rel||gram_recon - svd_recon||={rel:.2e} "
          f"(rank={rank}) -> {'PASS' if ok else 'FAIL'}")
    return ok


def _run_official(off, pre, q_post, v, k_post, cfg_off):
    """Drive the official ShadowKVCache through prefill + one decode selection."""
    torch.cuda.Stream = lambda *a, **k: None                # CPU-only shim
    L = pre.shape[2]
    kv = off.ShadowKVCache(cfg_off, batch_size=1, max_length=L, device='cpu',
                           dtype=torch.float32,
                           sparse_budget=_run_official.sparse_budget,
                           chunk_size=8, rank=160)
    kv.get_svd(pre, layer_idx=0)                            # PRE-RoPE (base.py:131)
    kv.prefill_kv_cache(v, 0, k_post, q_post)               # POST-RoPE keys
    pos_ids = kv.get_retrieval_position_ids(0, q_post)      # decode selection
    keys = kv.get_key_cache(0, pos_ids, rope_func=lambda x, p: x,
                            cos_sin_cache=None)             # identity rope -> pre-RoPE
    recon = keys[:, :, kv.sparse_start:kv.sparse_end]
    return kv, pos_ids, recon


def test_selection_and_reconstruction(sparse_budget=256, rank=160, chunk=8,
                                      local_chunk=4, outlier=48):
    off = _load_official()
    _run_official.sparse_budget = sparse_budget

    pre, q, v = _fixture()
    b, n_kv, L, d = pre.shape
    n_q = q.shape[1]
    groups = n_q // n_kv
    inv, pos = _rope_pair(L, "", torch.device("cpu"))
    k_post = RP.apply_rope(pre, inv, pos)                   # what the paged cache holds

    kv_off, pos_ids_off, recon_off = _run_official(off, pre, q, v, k_post,
                                                   _Cfg(1, n_q, n_kv, d))

    # ---- OUR port -------------------------------------------------------- #
    k_landmark, k_lm_idx, out_idx, chunks, prefill_local = R.build_landmarks(
        k_post, chunk, local_chunk, outlier)
    select_sets = sparse_budget // chunk
    sel = R.select_chunks(q, k_landmark, k_lm_idx, select_sets, n_kv, groups)
    pos_ids = R.chunks_to_positions(sel, chunk)
    U, SV = R.get_svd(pre, rank, n_kv, d)
    recon = R.reconstruct_keys(U, SV, pos_ids)

    # S3 landmarks / outliers / chunking
    lm_ok = torch.equal(k_lm_idx, kv_off.k_landmark_idx[0])
    lmv = (k_landmark - kv_off.k_landmark[0]).abs().max().item()
    geo_ok = (chunks == kv_off.chunks and prefill_local == kv_off.prefill_local)
    s3 = lm_ok and lmv < 1e-5 and geo_ok
    print(f"S3 landmarks/outliers: idx bit-exact={lm_ok} max|Δlandmark|={lmv:.2e} "
          f"chunks={chunks}=={kv_off.chunks} prefill_local={prefill_local}=="
          f"{kv_off.prefill_local} -> {'PASS' if s3 else 'FAIL'}")

    # S4 CHUNK KEEP-SET OVERLAP (the headline parity number)
    jac, exact = [], []
    for h in range(n_kv):
        a = set(sel[0, h].tolist())
        bb = set(kv_off.selected_chunk_idx[0, 0, h].tolist())
        jac.append(len(a & bb) / len(a | bb))
        exact.append(a == bb)
    mj = sum(jac) / len(jac)
    ids_ok = torch.equal(pos_ids, pos_ids_off)
    s4 = mj > 0.999 and all(exact) and ids_ok
    print(f"S4 CHUNK KEEP-SET vs official: mean Jaccard(top-{select_sets})={mj:.4f} "
          f"set-identical {sum(exact)}/{n_kv} heads; token position_ids bit-exact="
          f"{ids_ok} -> {'PASS' if s4 else 'FAIL'}")

    # S5 low-rank reconstruction
    rel = ((recon - recon_off).norm() / recon_off.norm()).item()
    s5 = rel < 1e-5
    print(f"S5 reconstruction vs official get_key_cache: rel||Δ||={rel:.2e} "
          f"-> {'PASS' if s5 else 'FAIL'}")

    # S6 ANTI-INFLATION: the keys fed to attention must be the LOW-RANK rebuild
    exact_sel = torch.gather(
        pre, 2, pos_ids.unsqueeze(-1).expand(-1, -1, -1, d))
    approx_err = ((recon - exact_sel).norm() / exact_sel.norm()).item()
    off_err = ((recon_off - exact_sel).norm() / exact_sel.norm()).item()
    s6 = approx_err > 1e-3 and abs(approx_err - off_err) < 1e-4
    print(f"S6 ANTI-INFLATION: rel err of attended keys vs EXACT keys "
          f"ours={approx_err:.4f} official={off_err:.4f} (must be >0 and equal; "
          f"attending exact keys would inflate ShadowKV) -> {'PASS' if s6 else 'FAIL'}")
    return s3, s4, s5, s6


def test_budget_fairness():
    """Achieved attended tokens/KV-head must never exceed the shared-axis B."""
    rows, ok = [], True
    for B in (64, 128, 256, 512, 1024, 2048):
        for L in (4096, 16384, 32768):
            cfg = ShadowkvConfig(budget=B)
            sb = cfg.resolve_sparse_budget(L)
            local = cfg.prefill_local(L)
            nout = cfg.n_outlier_chunks(sb)
            achieved = local + nout * cfg.chunk_size + sb
            ok &= (sb == 0) or (achieved <= B)
            if L == 16384:
                rows.append((B, sb, nout * cfg.chunk_size, local, achieved))
    print("S7 budget fairness (ctx 16K): "
          + "; ".join(f"B{b}->sb{s}+out{o}+loc{l}={a}" for b, s, o, l, a in rows))
    print(f"   achieved <= B for every (B, ctx) -> {'PASS' if ok else 'FAIL'}")
    # paper-default note
    p = ShadowkvConfig(budget=0, sparse_budget=2048)
    pa = p.prefill_local(131072) + p.n_outlier_chunks(2048) * 8 + 2048
    print(f"   [note] paper default sparse_budget=2048 truly attends {pa} "
          f"tokens/KV-head ({100*(pa-2048)/2048:.0f}% above nominal)")
    return ok


def main():
    hf = os.environ.get("KVCOMP_SHADOWKV_HF_ID", "")
    res = [test_rope_inverse(hf), test_lowrank_basis()]
    res += list(test_selection_and_reconstruction())
    res.append(test_budget_fairness())
    print(f"\nPARITY GATE: {sum(res)}/{len(res)} PASS")
    if not all(res):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
