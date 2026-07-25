"""Ground-truth MagicPIG decode estimator, pure torch (engine-independent).

This is a faithful transcription of the official GPU-native path
``LSHSparseAttnServerMasked.decode`` (baselines/MagicPIG/evaluations/RULER/pred/
attnserver_dist.py:810-885), cross-checked against the C++ kernels
(library/sparse_attention/sparse_attention.cc transform/softmax/wv and
library/lsh/lsh.cc retrieve). It exists so the vLLM backend can be validated
against a small, isolated, obviously-correct implementation -- exactly the role
scratch_quest_gt/run_official_quest.py played for Quest.

The official method = (dense sink+local softmax) merged with (sparse sampled
offload softmax) via flashinfer.merge_state. An LSE merge of two DISJOINT softmax
sets is identically a single softmax over their union, so we implement the whole
decode as ONE masked attention (see ours_doc/MAGICPIG_SPEC.md, "Equivalence").
"""
from __future__ import annotations

import math

import torch


def make_hash_func(head_dim: int, K: int, L: int, device="cpu", dtype=torch.float32,
                   seed: int = 0) -> torch.Tensor:
    """Shared SimHash random projection, torch.randn(head_dim, K*L)
    (attnserver.py:__init__). Seeded for reproducibility; any random Gaussian
    projection is an equally-faithful SimHash."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(head_dim, K * L, generator=g).to(device=device, dtype=dtype)


def simhash_codes(x: torch.Tensor, hash_func: torch.Tensor, K: int, L: int,
                  dtype: torch.dtype = torch.int64) -> torch.Tensor:
    """Pack sign bits into L integer codes (one per table).

    x: (..., d) -> codes: (..., L) `dtype`. Table l uses projection columns
    [l*K:(l+1)*K], bit i weighted 2**i -- matching the official reshape(-1,K) +
    mv(binary_pack=[2**i]) (attnserver.py:388-390 / decode:492-494). `dtype` may be
    int16 when 2**K-1 < 32768 (K<=15) to bound memory on long contexts.
    """
    lead = x.shape[:-1]
    bits = (x @ hash_func) > 0                       # (..., K*L)
    bits = bits.reshape(*lead, L, K).to(dtype)
    weights = (2 ** torch.arange(K, device=x.device, dtype=dtype))
    return (bits * weights).sum(dim=-1)              # (..., L)


@torch.no_grad()
def magicpig_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                       hash_func: torch.Tensor, K: int, L: int,
                       num_sink: int = 4, num_local: int = 64,
                       center_scores: bool = True, prefill_len: int = None,
                       return_stats: bool = False):
    """One decode step (batch=1), GQA-aware.

    q: (H, d)  query (this step), k/v: (n_kv, S, d)  full context incl current.
    Returns out: (H, d)  (and a stats dict if return_stats).

    prefill_len P (default S): the offload middle is FROZEN to [num_sink:P-num_local)
    and everything from P-num_local onward (local + generated tokens) is dense.
    The vLLM backend sets P = S-1 at first decode.

    center_scores=True reproduces the official centered computation exactly.
    center_scores=False uses RAW keys for the q.k scores (centering still used for
    hashing + theta); by shift-invariance the softmax output is identical -- this
    is what the vLLM backend does, and the equality is asserted in _selftest.
    """
    H, d = q.shape
    n_kv, S, _ = k.shape
    groups = H // n_kv
    dev = q.device
    scale = 1.0 / math.sqrt(d)
    qf = q.float()
    kf = k.float()
    P = S if prefill_len is None else prefill_len

    # OFFLOAD = middle [num_sink : P-num_local); if too short there is no offload
    # and every token is dense (full attention).
    off_lo = num_sink
    off_hi = P - num_local
    has_off = off_hi > off_lo

    # --- centering: avg_k = mean over offload keys (per kv-head) (fill:367). If no
    #     offload, avg_k = 0 (pure dense -> exact attention).
    if has_off:
        avg_k = kf[:, off_lo:off_hi, :].mean(dim=1, keepdim=True)   # (n_kv,1,d)
    else:
        avg_k = torch.zeros(n_kv, 1, d, device=dev, dtype=torch.float32)
    k_cent = kf - avg_k                                             # (n_kv,S,d)

    # expand kv-heads to q-heads (GQA): q-head h uses kv-head h//groups
    kv_of_h = torch.arange(H, device=dev) // groups                # (H,)
    k_cent_h = k_cent[kv_of_h]                                     # (H,S,d)
    k_raw_h = kf[kv_of_h]                                          # (H,S,d)
    v_h = v.float()[kv_of_h]                                       # (H,S,d)

    # --- base logits (q.k / sqrt(d)); centered or raw keys (see docstring) ------
    key_for_score = k_cent_h if center_scores else k_raw_h
    logits = torch.einsum("hd,hsd->hs", qf, key_for_score) * scale  # (H,S)

    attended = torch.ones(H, S, dtype=torch.bool, device=dev)      # sink+local always

    stats = {"sampled_frac": 0.0, "offload_len": 0}
    if has_off:
        k_off = k_cent_h[:, off_lo:off_hi, :]                      # (H,M,d) centered
        q_off_score = torch.einsum("hd,hmd->hm", qf, k_off)        # raw dot (centered k)
        knorm = k_off.norm(dim=-1)                                 # (H,M) ||k_centered||
        qnorm = qf.norm(dim=-1, keepdim=True)                      # (H,1)
        cos = q_off_score / (knorm * qnorm + 1e-20)
        cos = cos.clamp(-1.0, 1.0)
        theta = torch.arccos(cos)
        pc = 1.0 - theta / math.pi                                 # per-hyperplane
        p = pc ** K                                                # one full table
        w = 1.0 - (1.0 - p) ** L - L * ((1.0 - p) ** (L - 1)) * p  # P(>=2 collisions)
        correction = -torch.log(w + 1e-4)                          # (H,M)

        # collisions: sampled iff q,k share bucket in >=2 of L tables ------------
        q_codes = simhash_codes(qf, hash_func, K, L)               # (H,L)
        k_codes = simhash_codes(k_cent[:, off_lo:off_hi, :], hash_func, K, L)  # (n_kv,M,L)
        k_codes_h = k_codes[kv_of_h]                               # (H,M,L)
        n_collide = (k_codes_h == q_codes[:, None, :]).sum(dim=-1)  # (H,M)
        sampled = n_collide >= 2                                   # (H,M)

        logits[:, off_lo:off_hi] = logits[:, off_lo:off_hi] + correction
        attended[:, off_lo:off_hi] = sampled
        stats["sampled_frac"] = sampled.float().mean().item()
        stats["offload_len"] = off_hi - off_lo

    logits = logits.masked_fill(~attended, float("-inf"))
    probs = torch.softmax(logits, dim=-1)                          # (H,S)
    out = torch.einsum("hs,hsd->hd", probs, v_h).to(q.dtype)
    return (out, stats) if return_stats else out


@torch.no_grad()
def full_attention_reference(q, k, v):
    """Exact dense attention, same GQA convention (the K=0 / FullKV line)."""
    H, d = q.shape
    n_kv, S, _ = k.shape
    groups = H // n_kv
    kv_of_h = torch.arange(H, device=q.device) // groups
    logits = torch.einsum("hd,hsd->hs", q.float(), k.float()[kv_of_h]) / math.sqrt(d)
    probs = torch.softmax(logits, dim=-1)
    return torch.einsum("hs,hsd->hd", probs, v.float()[kv_of_h]).to(q.dtype)


def _brute_collisions(q_codes, k_codes):
    """(H,L) x (M,L) -> (H,M) collision counts, plain loops (validation only)."""
    H, L = q_codes.shape
    M = k_codes.shape[0]
    out = torch.zeros(H, M, dtype=torch.int64)
    for h in range(H):
        for m in range(M):
            out[h, m] = int((q_codes[h] == k_codes[m]).sum())
    return out


def _selftest():
    torch.manual_seed(1)
    d, n_kv, groups = 128, 2, 3
    H = n_kv * groups
    hf = make_hash_func(d, K=8, L=64, seed=0)

    # GATE 1: no offload (short ctx) -> exact full attention
    S = 60  # < num_sink+num_local=68 -> everything dense
    q = torch.randn(H, d); k = torch.randn(n_kv, S, d); v = torch.randn(n_kv, S, d)
    out = magicpig_reference(q, k, v, hf, K=8, L=64)
    ref = full_attention_reference(q, k, v)
    e1 = (out - ref).abs().max().item()
    assert e1 < 1e-4, f"GATE1 no-offload != full attn: {e1}"

    # GATE 2: L huge / K tiny -> (almost) everything collides >=2 -> ~ full attn
    S = 400
    q = torch.randn(H, d); k = torch.randn(n_kv, S, d); v = torch.randn(n_kv, S, d)
    hf_dense = make_hash_func(d, K=1, L=256, seed=0)
    out, st = magicpig_reference(q, k, v, hf_dense, K=1, L=256, return_stats=True)
    ref = full_attention_reference(q, k, v)
    e2 = (out - ref).abs().max().item()
    assert st["sampled_frac"] > 0.9, f"GATE2 expected dense sampling, got {st['sampled_frac']}"

    # GATE 3: collision mask matches a brute-force count (the >=2 rule)
    off = k[:, 4:S-64, :]
    avg = off.mean(dim=1, keepdim=True)
    qc = simhash_codes(q.float(), hf, 8, 64)                       # (H,L)
    kc = simhash_codes((k - avg)[:, 4:S-64, :].float(), hf, 8, 64) # (n_kv,M,L)
    kv_of_h = torch.arange(H) // groups
    fast = (kc[kv_of_h] == qc[:, None, :]).sum(-1)
    brute = _brute_collisions(qc, kc[0])                            # kv-head 0 only
    ok3 = torch.equal(fast[:groups], brute[:groups])
    assert ok3, "GATE3 collision count mismatch vs brute force"

    # GATE 4: centered-score output == raw-score output (backend equivalence)
    o_cent = magicpig_reference(q, k, v, hf, K=8, L=64, center_scores=True)
    o_raw = magicpig_reference(q, k, v, hf, K=8, L=64, center_scores=False)
    e4 = (o_cent - o_raw).abs().max().item()
    assert e4 < 1e-4, f"GATE4 centered!=raw scores: {e4}"

    # GATE 5: w in (0,1], monotone-ish: more tables L -> more sampled
    fr = []
    for L in (32, 96, 256):
        _, s = magicpig_reference(q, k, v, make_hash_func(d, 4, L, seed=0),
                                  K=4, L=L, return_stats=True)
        fr.append(s["sampled_frac"])
    assert fr[0] <= fr[1] <= fr[2] + 1e-6, f"GATE5 not monotone in L: {fr}"

    print("magicpig reference OK | "
          f"GATE1 nooff-vs-full={e1:.2e} GATE2 dense_frac={st['sampled_frac']:.3f} "
          f"e2={e2:.2e} GATE3 collide-brute=PASS GATE4 cent-vs-raw={e4:.2e} "
          f"GATE5 L-monotone frac={[round(x,3) for x in fr]}")


if __name__ == "__main__":
    _selftest()
