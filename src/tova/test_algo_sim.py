"""Pure-numpy validation of the TOVA eviction-REPLAY algorithm in src/tova/decode.py.

No torch needed. Compares, step by step, the kept-set + attended(candidate)-set
trajectory of:
  (A) BRUTE-FORCE HF-style TOVA: append new token, attend the whole resident set,
      then TOVACache.reduce (topk-C by the CURRENT query's mean-over-heads softmax,
      with the FIRST reduce being the prefill reduce ranking [0,P) by q_{P-1}).
  (B) our decode.py logic re-expressed in numpy (Case A prefill-reduce seeding +
      candidate = kept u {new}; evict when |candidate|>C).
They must agree at EVERY step on both the ATTENDED set and the KEPT set.
"""
import numpy as np

rng = np.random.default_rng(0)


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def score_mean_heads(q, K, scale):
    """q (H,d), K (H,L,d) per-head -> (L,) mean over heads of per-head softmax."""
    logits = np.einsum("hd,hld->hl", q, K) * scale       # (H,L)
    return softmax(logits, axis=-1).mean(axis=0)          # (L,)


def topc_sorted(score, C):
    idx = np.argpartition(-score, C - 1)[:C]              # top-C (unordered)
    # emulate torch.topk + torch.sort(indices): stable top-C then sort positions
    idx = idx[np.argsort(-score[idx])][:C]
    return np.sort(idx)


def brute_hf(K_all, q_prompt_last, q_dec, C, P, scale, H, groups):
    """HF-style: returns list of (attended_set, kept_set) per decode step."""
    kv_of_h = np.arange(H) // groups
    # prefill reduce over [0,P) by the last prompt query
    if P > C:
        Kp = K_all[:, :P, :][kv_of_h]                    # (H,P,d)
        sc = score_mean_heads(q_prompt_last, Kp, scale)
        resident = list(topc_sorted(sc, C))
    else:
        resident = list(range(P))
    out = []
    for t_i, pos in enumerate(range(P, P + len(q_dec))):
        cand = sorted(resident + [pos])                  # attend candidate
        attended = list(cand)
        if len(cand) > C:
            candK = K_all[:, cand, :][kv_of_h]           # (H,|cand|,d)
            sc = score_mean_heads(q_dec[t_i], candK, scale)
            keep_local = topc_sorted(sc, C)
            resident = sorted(int(cand[j]) for j in keep_local)
        else:
            resident = list(cand)
        out.append((attended, list(resident)))
    return out


def ours(K_all, q_prompt_last, q_dec, C, P, scale, H, groups):
    """src/tova/decode.py logic in numpy."""
    kv_of_h = np.arange(H) // groups
    kept = None
    max_pos = -1
    out = []
    for t_i, pos in enumerate(range(P, P + len(q_dec))):
        S = pos + 1                                      # seq_len incl. new token
        q_cur = q_dec[t_i]
        if kept is None:                                 # Case A: first decode step
            Pp = S - 1
            if Pp > C:
                allpos = np.arange(Pp)
                Kpre = K_all[:, :Pp, :][kv_of_h]
                sc = score_mean_heads(q_prompt_last, Kpre, scale)
                K0 = topc_sorted(sc, C)
            else:
                K0 = np.arange(Pp)
            candidate = np.sort(np.concatenate([K0, [S - 1]]))
        else:
            new = np.arange(max_pos + 1, S)
            candidate = np.sort(np.concatenate([kept, new])) if new.size else kept
        max_pos = S - 1
        attended = list(candidate)
        if candidate.size > C:
            Kc = K_all[:, candidate, :][kv_of_h]
            sc = score_mean_heads(q_cur, Kc, scale)
            keep_local = topc_sorted(sc, C)
            kept = np.sort(candidate[keep_local])
        else:
            kept = candidate
        out.append((attended, list(kept)))
    return out


def run(P, C, n_dec, H=8, n_kv=2, d=8, seed=0):
    rng = np.random.default_rng(seed)
    groups = H // n_kv
    total = P + n_dec
    K_all = rng.standard_normal((n_kv, total, d))
    q_prompt_last = rng.standard_normal((H, d))
    q_dec = rng.standard_normal((n_dec, H, d))
    scale = 1.0 / np.sqrt(d)
    a = brute_hf(K_all, q_prompt_last, q_dec, C, P, scale, H, groups)
    b = ours(K_all, q_prompt_last, q_dec, C, P, scale, H, groups)
    ok = True
    for t, ((att_a, kep_a), (att_b, kep_b)) in enumerate(zip(a, b)):
        if att_a != att_b or kep_a != kep_b:
            ok = False
            print(f"  MISMATCH P={P} C={C} step={t}")
            print(f"    attended HF={att_a}\n    attended us={att_b}")
            print(f"    kept     HF={kep_a}\n    kept     us={kep_b}")
            break
    tag = "OK" if ok else "FAIL"
    print(f"[{tag}] P={P:>4} C={C:>4} n_dec={n_dec:>4} H={H} n_kv={n_kv} "
          f"(final kept={len(b[-1][1])})")
    return ok


if __name__ == "__main__":
    allok = True
    # P > C (prefill reduce fires), various budgets and head configs
    allok &= run(P=200, C=64, n_dec=120)
    allok &= run(P=800, C=256, n_dec=300)
    allok &= run(P=50, C=64, n_dec=200)      # P < C: dense then grow past C
    allok &= run(P=64, C=64, n_dec=10)       # P == C boundary
    allok &= run(P=65, C=64, n_dec=5)        # P == C+1 (prefill reduce drops 1)
    allok &= run(P=10, C=2048, n_dec=30)     # never evicts (short reasoning)
    allok &= run(P=300, C=128, n_dec=100, H=32, n_kv=8)   # Qwen3-4B GQA shape
    allok &= run(P=300, C=128, n_dec=100, H=16, n_kv=16)  # MHA
    print("\nALGORITHM PARITY:", "PASS" if allok else "FAIL")
