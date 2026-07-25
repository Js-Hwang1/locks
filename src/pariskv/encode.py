"""ParisKV analytic PolarANN encoding + 4-bit RaBitQ codes, in pure torch.

Faithful to baselines/ParisKV/cache_hub/polar_cache.py:
  MultiDimBlockQuantizer (SRHT diagonal signs seed=42, sign codebook),
  polar_cache.batch_encode / _encode_query_blocks (L2-norm -> SRHT rotate ->
  sign product-quantization -> 4-bit RaBitQ magnitude codes + fused weights),
  _pack_4bit_codes / _unpack_4bit_codes.

NO fast_hadamard_transform import: the SRHT rotation is an orthonormal Hadamard
transform, reproduced here as an in-place fast Walsh-Hadamard transform (Sylvester
/ natural order, the same order fast_hadamard_transform uses for power-of-two n),
scaled by 1/sqrt(d). Compute is fp32 (the reference is bf16); this is a numerical
choice that does not change the selection semantics -- the codebook centroids,
magnitude levels, RaBitQ estimator and 6-tier collision logic are bit-identical to
the reference definitions (see test_parity.py). Weights are stored bf16 (as the
reference stores them); codes are packed 4-bit (as the reference stores them).
"""
from __future__ import annotations

import torch

# --- ParisKV Llama codebook geometry (d128_m8_Kr1_Kw256_rabitq_sign) ----------
HEAD_DIM = 128
M = 8                      # block dimension
B = HEAD_DIM // M          # 16 subspaces
K_OMEGA = 256              # 2^m sign clusters per subspace
SRHT_SEED = 42

# 4-bit Lloyd-Max magnitude codebook (1 sign + 3-bit index). EXACTLY the values
# polar_cache.py hardcodes at lines 188-193 (its runtime table; matches
# codebooks/magnitude_levels_m8_4bit.json to 3-4 dp, Monte-Carlo generation).
MAG_THRESHOLDS = (0.0843, 0.1698, 0.2578, 0.3499, 0.4487, 0.5585, 0.6901)
MAG_CENTERS = (0.0420, 0.1266, 0.2130, 0.3025, 0.3973, 0.5001, 0.6169, 0.7633)


def make_srht_signs(d: int, device: torch.device, seed: int = SRHT_SEED) -> torch.Tensor:
    """Seed-42 diagonal +-1 SRHT sign vector, generated EXACTLY as the reference
    (MultiDimBlockQuantizer.__init__): torch.manual_seed then randint(0,2)*2-1 on
    the device, with RNG state saved/restored so external sampling is unaffected."""
    rng_state = torch.get_rng_state()
    cuda_rng_state = (torch.cuda.get_rng_state(device)
                      if device.type == "cuda" else None)
    try:
        torch.manual_seed(seed)
        signs = torch.randint(0, 2, (d,), device=device, dtype=torch.bfloat16) * 2 - 1
    finally:
        torch.set_rng_state(rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state(cuda_rng_state, device)
    return signs.to(torch.float32)


def make_v_omega(device: torch.device) -> torch.Tensor:
    """The 256 sign-pattern centroids of {+-1}^m, in the bitpack convention
    cluster_id c -> centroid[j] = 2*((c>>j)&1)-1. Verified bit-identical to the
    shipped codebook json angular_signs (test_parity.py::test_v_omega)."""
    c = torch.arange(K_OMEGA, device=device)
    j = torch.arange(M, device=device)
    bits = (c.unsqueeze(1) >> j.unsqueeze(0)) & 1          # [256, m]
    return (2 * bits - 1).to(torch.float32)                # [256, m], +-1


def fwht(x: torch.Tensor) -> torch.Tensor:
    """In-place-style fast Walsh-Hadamard transform over the last dim (power of 2),
    natural/Sylvester (Hadamard) order == H_n @ x (un-normalized). Verified equal
    to the dense Sylvester Hadamard matmul in test_parity.py::test_fwht."""
    n = x.shape[-1]
    assert n & (n - 1) == 0, f"fwht needs power-of-two last dim, got {n}"
    shape = x.shape
    y = x
    h = 1
    while h < n:
        y = y.reshape(*shape[:-1], n // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2)
        y = y.reshape(shape)
        h *= 2
    return y


def srht_rotate(x_unit: torch.Tensor, signs: torch.Tensor, scale: float) -> torch.Tensor:
    """Apply the seed-42 SRHT: elementwise sign flip then orthonormal FWHT."""
    return fwht(x_unit * signs) * scale


def _pack_4bit(signs_bool: torch.Tensor, mags: torch.Tensor) -> torch.Tensor:
    """Pack 1-bit sign + 3-bit magnitude into 4 bits, 2 per byte. EXACTLY
    polar_cache._pack_4bit_codes. signs_bool/mags last dim = m; out last dim m//2."""
    v4 = (signs_bool.to(torch.uint8) << 3) | mags.to(torch.uint8)
    v_even = v4[..., 0::2]
    v_odd = v4[..., 1::2]
    return ((v_odd << 4) | v_even).to(torch.uint8).contiguous()


def unpack_4bit(packed: torch.Tensor, m: int = M) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack 4-bit codes into sign (+-1 int8) and magnitude idx (0..7 int64).
    EXACTLY polar_cache._unpack_4bit_codes / rerank.py::_unpack_4bit_codes."""
    v_even = packed & 0x0F
    v_odd = (packed >> 4) & 0x0F
    v4 = torch.stack([v_even, v_odd], dim=-1).view(*packed.shape[:-1], m)
    sign_bits = (v4 >> 3) & 1
    s_sign = (2 * sign_bits - 1).to(torch.int8)
    t_codes = (v4 & 0x7).to(torch.int64)
    return s_sign, t_codes


class Encoder:
    """Holds the seed-42 SRHT signs, V_omega centroids and magnitude tables on a
    device; encodes keys (retrieval index) and queries (per step). One per device,
    shared across layers/sequences (all state is data-independent)."""

    def __init__(self, device: torch.device):
        self.device = device
        self.signs = make_srht_signs(HEAD_DIM, device)                  # [d]
        self.v_omega = make_v_omega(device)                            # [256, m]
        self.thresholds = torch.tensor(MAG_THRESHOLDS, device=device, dtype=torch.float32)
        self.centers = torch.tensor(MAG_CENTERS, device=device, dtype=torch.float32)
        self.scale = 1.0 / (HEAD_DIM ** 0.5)
        self.bit_shifts = (1 << torch.arange(M, device=device, dtype=torch.int64))

    @torch.no_grad()
    def encode_keys(self, keys: torch.Tensor):
        """keys: [n_kv, L, d] (any dtype) -> retrieval index for L keys.

        Returns (codebook, weight, code4, counts):
          codebook [n_kv, B, L] uint8   cluster id per subspace
          weight   [n_kv, B, L] bf16    RaBitQ fused weight (r/alpha)*||k||
          code4    [n_kv, B, L, m//2] uint8   packed 4-bit sign+magnitude
          counts   [n_kv, B, 256] int32       keys per cluster per subspace
        """
        keys = keys.to(torch.float32)
        n_kv, L, d = keys.shape
        key_norm = torch.linalg.vector_norm(keys, ord=2, dim=-1)        # [n_kv, L]
        kn = keys / key_norm.clamp(min=1e-8).unsqueeze(-1)
        Y = srht_rotate(kn, self.signs, self.scale)                    # [n_kv, L, d]
        Yb = Y.view(n_kv, L, B, M)                                     # [n_kv, L, B, m]

        bits = Yb >= 0                                                 # [n_kv, L, B, m]
        codebook = (bits.to(torch.int64) * self.bit_shifts).sum(-1)    # [n_kv, L, B]
        codebook = codebook.to(torch.uint8).permute(0, 2, 1).contiguous()  # [n_kv, B, L]

        block_radii = torch.linalg.vector_norm(Yb, ord=2, dim=-1)      # [n_kv, L, B]
        directions = Yb / block_radii.clamp(min=1e-8).unsqueeze(-1)
        abs_u = directions.abs()
        t_codes = torch.bucketize(abs_u, self.thresholds)              # 0..7
        a_vals = self.centers[t_codes]
        alpha = (a_vals * abs_u).sum(-1).clamp(min=1e-6)               # [n_kv, L, B]
        weight = (block_radii / alpha) * key_norm.unsqueeze(-1)        # [n_kv, L, B]
        weight = weight.permute(0, 2, 1).to(torch.bfloat16).contiguous()  # [n_kv, B, L]

        code4 = _pack_4bit(bits, t_codes.to(torch.uint8))              # [n_kv, L, B, m//2]
        code4 = code4.permute(0, 2, 1, 3).contiguous()                # [n_kv, B, L, m//2]

        # cluster_key_counts: per (kv, subspace) bincount over the L keys.
        counts = torch.zeros(n_kv, B, K_OMEGA, device=self.device, dtype=torch.int32)
        cb_long = codebook.to(torch.int64)                            # [n_kv, B, L]
        counts.scatter_add_(2, cb_long, torch.ones_like(cb_long, dtype=torch.int32))
        return codebook, weight, code4, counts

    @torch.no_grad()
    def encode_query(self, q_avg: torch.Tensor):
        """q_avg: [n_kv, d] mean-pooled group query -> (q_blocks, q_norm).
          q_blocks [n_kv, B, m] fp32 SRHT-rotated unit query blocks
          q_norm   [n_kv] fp32 original query norm (restored in the rerank).
        """
        q_avg = q_avg.to(torch.float32)
        n_kv, d = q_avg.shape
        q_norm = torch.linalg.vector_norm(q_avg, ord=2, dim=-1)        # [n_kv]
        qn = q_avg / q_norm.clamp(min=1e-8).unsqueeze(-1)
        Y = srht_rotate(qn, self.signs, self.scale)                    # [n_kv, d]
        q_blocks = Y.view(n_kv, B, M).contiguous()
        return q_blocks, q_norm
