"""Parity: the vLLM paged-cache decode (decode.magicpig_sparse_decode) must equal
the validated ground-truth estimator (reference.magicpig_reference) on the same
(q, K, V). CPU, synthetic paged cache, no engine. Run:
    python src/magicpig/test_backend_parity.py
"""
from __future__ import annotations

import math

import torch

from magicpig.config import MagicPIGConfig
from magicpig.decode import get_hash_func, magicpig_sparse_decode
from magicpig.reference import magicpig_reference


def _paged(k, v, block_size):
    """(n_kv,S,d) K,V -> kv_cache (nb,2,block,n_kv,d) + block_table (1,nb)."""
    n_kv, S, d = k.shape
    nb = (S + block_size - 1) // block_size
    kc = torch.zeros(nb, block_size, n_kv, d, dtype=k.dtype)
    vc = torch.zeros(nb, block_size, n_kv, d, dtype=v.dtype)
    for t in range(S):
        kc[t // block_size, t % block_size] = k[:, t, :]
        vc[t // block_size, t % block_size] = v[:, t, :]
    kv_cache = torch.stack([kc, vc], dim=1)          # (nb,2,block,n_kv,d)
    block_table = torch.arange(nb).view(1, nb)
    return kv_cache, block_table


def _one(K, L, S, n_kv=2, groups=4, d=128, block_size=16, sink=4, local=64, seed=3):
    torch.manual_seed(seed)
    H = n_kv * groups
    cfg = MagicPIGConfig(K=K, L=L, num_sink=sink, num_local=local,
                         dense_layers=(), seed=0)
    hf = get_hash_func(d, cfg, device="cpu")
    q = torch.randn(H, d)
    k = torch.randn(n_kv, S, d)
    v = torch.randn(n_kv, S, d)

    # backend
    kv_cache, block_table = _paged(k, v, block_size)
    out_b = torch.zeros(1, H, d)
    magicpig_sparse_decode({}, q.view(1, H, d), kv_cache, block_table,
                           torch.tensor([S]), out_b, 1.0 / math.sqrt(d), cfg, hf)

    # reference with matching frozen boundary P = S-1, raw scores (backend uses raw)
    out_r = magicpig_reference(q, k, v, hf, K=K, L=L, num_sink=sink,
                               num_local=local, center_scores=False,
                               prefill_len=S - 1)
    err = (out_b[0] - out_r).abs().max().item()
    return err


def main():
    cases = [
        dict(K=10, L=150, S=800),     # headline config, real offload
        dict(K=8, L=64, S=400),       # smaller
        dict(K=10, L=150, S=70),      # tiny offload (P-sink-local ~ small)
        dict(K=10, L=150, S=60),      # no offload -> full attention
        dict(K=4, L=256, S=500),      # dense sampling
    ]
    worst = 0.0
    for c in cases:
        e = _one(**c)
        worst = max(worst, e)
        print(f"  K={c['K']:>2} L={c['L']:>3} S={c['S']:>4} : max|backend-ref| = {e:.3e}")
    assert worst < 1e-3, f"backend deviates from reference: {worst}"
    print(f"magicpig backend<->reference parity OK (worst {worst:.3e})")


if __name__ == "__main__":
    main()
