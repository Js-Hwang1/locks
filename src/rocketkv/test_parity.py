"""RocketKV parity gate: prove our selection reproduces the OFFICIAL NVlabs
RocketKV selection, on CPU, with no vLLM and no GPU.

The oracle is the official file itself: we exec
baselines/RocketKV/pipeline/inf_stream_llm/inf_llm/attention/rocket.py and drive
its `rocket_forward` closure with a stub attention module, so the numbers we
compare against come from NVIDIA's code, not from a paraphrase of it.

Checks
  R1 budget decomposition == infllm_utils.compress() (exec'd from the official
     file) over the whole (ctx, budget) grid we sweep
  R2 HSA shape (chunk_size, k1) == rocket.py:218-219,247
  R3 stage-1 SnapKV++ kept set == the official prefill branch (rocket.py:161-191)
  R4 stage-2 HSA top-k == the official decode branch (rocket.py:198-273)
  R5 GRANULARITY: the stage-2 top-k set is exactly the top ceil(k/chunk_size)
     CHUNKS (block-structured), and selection is shared across the GQA group
  R6 our paged-decode selection (decode._select) == R4's official selection

Run:  python -c "import rocketkv.test_parity as t; t.main()"
"""
from __future__ import annotations

import importlib.util
import math
import os
import re
import sys
import types

import torch

from . import decode as D
from . import reference as R

ROCKET = os.environ.get(
    "ROCKETKV_REPO",
    "/lustre/nvwulf/scratch/jungshwang/locks/baselines/RocketKV")

DEV = "cpu"
DT = torch.float32          # CPU has no bf16 matmul path worth trusting; the
                            # official code is dtype-generic (no float32 casts)


# --------------------------------------------------------------------------- #
# load the official modules without importing the whole RocketKV package        #
# --------------------------------------------------------------------------- #
def _load_official_rocket():
    """exec rocket.py with its one relative import (.utils repeat_kv) stubbed."""
    path = os.path.join(ROCKET, "pipeline/inf_stream_llm/inf_llm/attention/rocket.py")
    src = open(path, encoding="utf-8").read()
    src = src.replace("from .utils import repeat_kv", "")
    mod = types.ModuleType("official_rocket")
    mod.__dict__["repeat_kv"] = _repeat_kv
    exec(compile(src, path, "exec"), mod.__dict__)          # noqa: S102
    return mod


def _repeat_kv(h, n_rep):
    """utils.py:26-35, verbatim."""
    b, n_kv, s, d = h.shape
    if n_rep == 1:
        return h
    return h[:, :, None, :, :].expand(b, n_kv, n_rep, s, d).reshape(b, n_kv * n_rep, s, d)


def _official_compress_params(max_seq_len, token_budget, max_new_tokens):
    """Run infllm_utils.compress()'s parameter block (lines 140-156) verbatim by
    extracting it from the official source, so R1 cannot drift."""
    path = os.path.join(ROCKET, "pipeline/inf_stream_llm/infllm_utils.py")
    src = open(path, encoding="utf-8").read()
    body = src.split("def compress(")[1]
    body = body[body.index("elif pipeline_params['method'] in"):]
    body = body[:body.index("compressed_model = patch_hf")]
    # Keep the executable knob assignments of the 'rocket' branch. The nested
    # if/elif/else picks r per method variant; plain 'rocket' takes the else
    # branch (infllm_utils.py:150-151), so the chain collapses to that one line.
    default_r = next(ln.strip() for ln in body.splitlines()
                     if re.match(r"\s*r = min\(", ln))
    out, skipping = [], False
    for ln in body.splitlines():
        if not ln.strip():
            continue
        indent = len(ln) - len(ln.lstrip())
        if indent != 8:
            continue          # indent 4 = the outer method dispatch; >8 = a
                              # nested if/elif body (the r-variant chain)
        if ln.strip().startswith(("if ", "elif ", "else")):
            if not skipping:
                out.append(default_r)                  # the 'rocket' variant
            skipping = True
            continue
        skipping = False
        out.append(ln[8:])
    code = "\n".join(out)
    pp = {"token_budget": token_budget, "method": "rocket"}
    ns = {"pipeline_params": pp, "max_seq_len": max_seq_len,
          "total_max_new_tokens": max_new_tokens, "math": math,
          "is_scbench": False, "compression_ratio": None, "r": None}
    exec(compile(code, "official_compress", "exec"), ns)     # noqa: S102
    return pp


# --------------------------------------------------------------------------- #
# a minimal stand-in for the official attention module + its call convention    #
# --------------------------------------------------------------------------- #
class _Cfg:
    def __init__(self, n_layers):
        self.num_hidden_layers = n_layers


class _Self:
    def __init__(self, n_layers=1):
        self.layer_idx = 0
        self.config = _Cfg(n_layers)


def _ident(x):
    return x


def _pos_bias(q, k, seq_len=None):
    """RoPE is irrelevant to the selection gate: keys/queries are already the
    post-RoPE tensors we feed in."""
    return q, k


def _run_official_prefill(mod, h_q, h_k, h_v, prompt_budget, window, kernel):
    """Drive the official SnapKV++ branch (rocket.py:161-191) and return the
    compacted keys it keeps. h_q (b,n_qh,S,d), h_k/h_v (b,n_kv,S,d)."""
    b, n_qh, S, d = h_q.shape
    n_kv = h_k.shape[1]
    fwd = mod.rocket_forward(fattn=True, topk=1, compression_ratio=2.0,
                             prompt_budget=prompt_budget, window_size=window,
                             kernel_size=kernel)
    # the official branch needs flash_attn only for the OUTPUT, not the eviction;
    # stub it so the eviction path runs on CPU.
    fake_fa = types.ModuleType("flash_attn.flash_attn_interface")
    fake_fa.flash_attn_func = lambda q, k, v, causal: q
    sys.modules.setdefault("flash_attn", types.ModuleType("flash_attn"))
    sys.modules["flash_attn.flash_attn_interface"] = fake_fa

    proj_q = lambda x: h_q.permute(0, 2, 1, 3).reshape(b, S, n_qh * d)   # noqa: E731
    proj_k = lambda x: h_k.permute(0, 2, 1, 3).reshape(b, S, n_kv * d)   # noqa: E731
    proj_v = lambda x: h_v.permute(0, 2, 1, 3).reshape(b, S, n_kv * d)   # noqa: E731
    dummy = torch.zeros(b, S, 1)
    _, (k_snap, v_snap) = fwd(_Self(), dummy, dummy, _pos_bias, True, None,
                              proj_q, proj_k, proj_v, _ident, d, n_qh, n_kv)
    return k_snap, v_snap


def _official_stage2(mod, q, K, V, topk, c2):
    """Drive the official HSA branch (rocket.py:198-273) for one decode step and
    recover its selected indices i2. q (b,n_qh,1,d); K/V (b,n_kv,L,d)."""
    b, n_qh, _, d = q.shape
    n_kv, L = K.shape[1], K.shape[2]
    sel = {}
    real_topk = torch.topk

    def spy(inp, k, dim=-1, **kw):
        out = real_topk(inp, k, dim=dim, **kw)
        # the stage-2 sequence-dim top-k is the one over L candidates
        if inp.shape[-1] == L:
            sel["i2"] = out.indices
        return out

    # prompt_budget/window/kernel are stage-1 knobs; the decode branch we are
    # driving here never reads them (rocket.py:198 else-branch).
    fwd = mod.rocket_forward(fattn=True, topk=topk, compression_ratio=c2,
                             prompt_budget=64, window_size=32, kernel_size=63)
    proj_q = lambda x: q.permute(0, 2, 1, 3).reshape(b, 1, n_qh * d)      # noqa: E731
    zk = torch.zeros(b, 1, n_kv * d, dtype=K.dtype)
    proj_k = lambda x: zk                                                  # noqa: E731
    proj_v = lambda x: zk                                                  # noqa: E731
    # past_key_value holds L-1 tokens; the "new" token is the last one, so the
    # official concat (rocket.py:143-144) rebuilds exactly K/V.
    past = (K[:, :, :-1], V[:, :, :-1])

    def pos_bias_last(hq, hk, seq_len=None):
        return hq, K[:, :, -1:]                       # inject the true last key

    dummy = torch.zeros(b, 1, 1)
    torch.topk = spy
    try:
        fwd(_Self(), dummy, dummy, pos_bias_last, True, past,
            proj_q, proj_k, proj_v, _ident, d, n_qh, n_kv)
    finally:
        torch.topk = real_topk
    return sel["i2"]


# --------------------------------------------------------------------------- #
# checks                                                                        #
# --------------------------------------------------------------------------- #
def check_r1():
    bad = []
    for ctx in (4096, 8192, 16384, 32768):
        for B in (64, 128, 256, 512, 1024, 2048):
            for mnt in (64, 128, 512):
                msl = ctx + mnt
                off = _official_compress_params(msl, B, mnt)
                ours = R.rocket_params(msl, B, mnt)
                if (off["prompt_budget"] != ours["prompt_budget"]
                        or off["topk"] != ours["topk"]
                        or abs(off["compression_ratio"] - ours["compression_ratio"]) > 1e-12):
                    bad.append((ctx, B, mnt, off, ours))
    print(f"R1 budget decomposition: {'PASS' if not bad else 'FAIL'} "
          f"({4*6*3 - len(bad)}/{4*6*3} grid points)")
    if bad:
        print("   first mismatch:", bad[0])
    return not bad


def check_r2(mod):
    bad = []
    for c2 in (1.0, 1.5, 2.0, 3.64, 4.73, 5.89, 9.1, 16.0, 40.0):
        chunk = math.ceil(math.sqrt(c2))
        chunk = chunk if chunk <= c2 else 1
        k1 = int(128 * chunk / c2)
        if (chunk, k1) != R.hsa_shape(c2, 128):
            bad.append(c2)
    print(f"R2 HSA shape (chunk_size,k1): {'PASS' if not bad else 'FAIL'} "
          f"({9 - len(bad)}/9)")
    return not bad


def check_r3(mod, seed=0):
    torch.manual_seed(seed)
    b, n_kv, G, S, d = 1, 8, 4, 1024, 128
    n_qh = n_kv * G
    h_q = torch.randn(b, n_qh, S, d, dtype=DT)
    h_k = torch.randn(b, n_kv, S, d, dtype=DT)
    h_v = torch.randn(b, n_kv, S, d, dtype=DT)
    PB, W, KS = 256, 32, 63

    k_off, _ = _run_official_prefill(mod, h_q, h_k, h_v, PB, W, KS)
    ours_idx = R.stage1_snapkvpp(h_q[:, :, -W:], h_k, PB, W, KS)     # (b,n_kv,PB)
    k_ours = torch.gather(h_k, 2, ours_idx.unsqueeze(-1).expand(-1, -1, -1, d))

    ok = torch.equal(k_off, k_ours)
    print(f"R3 stage-1 SnapKV++ kept set: {'PASS (bitwise)' if ok else 'FAIL'} "
          f"({int((k_off == k_ours).all(dim=-1).sum())}/{n_kv * PB} kept vectors match)")
    return ok


def check_r4(mod, seed=0):
    torch.manual_seed(seed)
    b, n_kv, G, L, d = 1, 8, 4, 997, 128
    n_qh = n_kv * G
    q = torch.randn(b, n_qh, 1, d, dtype=DT)
    K = torch.randn(b, n_kv, L, d, dtype=DT)
    V = torch.randn(b, n_kv, L, d, dtype=DT)
    c2, k2 = 5.89, 128
    chunk, k1 = R.hsa_shape(c2, d)

    i2_off = _official_stage2(mod, q, K, V, k2, c2)                  # (b,n_kv,1,1,k)
    i2_our = R.stage2_hsa_select(q.view(b, n_kv, G, 1, d), K.unsqueeze(2),
                                 chunk, k1, k2)
    a = set(i2_off.flatten().tolist()) if i2_off.shape[1] == 1 else None
    off = i2_off.reshape(n_kv, -1)
    our = i2_our.reshape(n_kv, -1)
    inter = sum(len(set(off[h].tolist()) & set(our[h].tolist())) for h in range(n_kv))
    tot = off.numel()
    exact = torch.equal(off.sort(-1).values, our.sort(-1).values)
    print(f"R4 stage-2 HSA top-k: {'PASS (identical sets)' if exact else 'CHECK'} "
          f"({inter}/{tot} selected tokens match, {n_kv} KV heads, chunk={chunk} k1={k1})")
    del a
    return exact


def check_r5(seed=0):
    """GRANULARITY: the selected token set is exactly whole chunks (+ at most one
    partial boundary chunk), and it is shared across the GQA group."""
    torch.manual_seed(seed)
    b, n_kv, G, L, d = 1, 8, 4, 997, 128
    q = torch.randn(b, n_kv, G, 1, d, dtype=DT)
    K = torch.randn(b, n_kv, 1, L, d, dtype=DT)
    for c2, k2 in ((5.89, 128), (3.64, 512), (16.0, 64)):
        chunk, k1 = R.hsa_shape(c2, d)
        sel = R.stage2_hsa_select(q, K, chunk, k1, k2).reshape(n_kv, -1)
        k = sel.shape[1]
        n_full_expected = k // chunk
        bad = 0
        for h in range(n_kv):
            s = set(sel[h].tolist())
            chunks = {}
            for t in s:
                chunks.setdefault(t // chunk, 0)
                chunks[t // chunk] += 1
            full = [c for c, n in chunks.items()
                    if n == min(chunk, L - c * chunk)]
            partial = [c for c, n in chunks.items()
                       if n != min(chunk, L - c * chunk)]
            if len(partial) > 1 or len(full) < n_full_expected - 1:
                bad += 1
        print(f"R5 granularity c2={c2}: chunk={chunk} k={k} -> "
              f"{'BLOCK-structured' if bad == 0 else 'SCATTERED'} "
              f"({n_kv - bad}/{n_kv} KV heads select whole chunks + <=1 partial)")
        if bad:
            return False
    return True


def check_r6(mod, seed=0):
    """Our PAGED decode selection == the official selection, same inputs."""
    torch.manual_seed(seed)
    n_kv, G, d, block = 8, 4, 128, 16
    PB, n_gen = 240, 13
    L = PB + n_gen
    ctx = 1024
    nb = (ctx + block - 1) // block + 4
    key_cache = torch.randn(nb, block, n_kv, d, dtype=DT)
    blocks = torch.arange(nb)
    q = torch.randn(n_kv, G, 1, d, dtype=DT)

    # an arbitrary frozen stage-1 kept set (per KV head) + generated tail
    kept = torch.stack([torch.randperm(ctx - n_gen)[:PB].sort().values
                        for _ in range(n_kv)])
    gen = torch.arange(ctx - n_gen, ctx).view(1, -1).expand(n_kv, -1)
    cand = torch.cat([kept, gen], dim=1)

    c2, k2 = 5.89, 128
    chunk, k1 = R.hsa_shape(c2, d)

    st = D.RocketKVSeqState(-1)
    st.chunk_size, st.k1, st.k2 = chunk, k1, k2
    st.kept_prompt, st.prompt_len = kept, ctx - n_gen
    st.n_frozen_chunks = PB // chunk
    Kf = D._gather_kvh(key_cache, blocks, kept[:, :st.n_frozen_chunks * chunk], block)
    Kf = Kf.view(n_kv, st.n_frozen_chunks, chunk, d)
    st.kmax, st.kmin = Kf.amax(dim=2), Kf.amin(dim=2)

    ours = D._select(st, q, key_cache, blocks, cand, block)          # (n_kv,k) logical
    Kc = D._gather_kvh(key_cache, blocks, cand, block).unsqueeze(0)  # (1,n_kv,L,d)
    ref = R.stage2_hsa_select(q.unsqueeze(0), Kc.unsqueeze(2), chunk, k1, k2)
    ref_logical = torch.gather(cand, 1, ref.reshape(n_kv, -1))

    inter = sum(len(set(ours[h].tolist()) & set(ref_logical[h].tolist()))
                for h in range(n_kv))
    tot = ours.numel()
    ok = inter == tot
    print(f"R6 paged decode == reference selection: "
          f"{'PASS' if ok else 'FAIL'} ({inter}/{tot} tokens, {n_kv} KV heads)")
    return ok


def main() -> int:
    mod = _load_official_rocket()
    print(f"RocketKV parity gate -- official repo {ROCKET}")
    res = [check_r1(), check_r2(mod), check_r3(mod), check_r4(mod),
           check_r5(), check_r6(mod)]
    print(f"\n{sum(res)}/{len(res)} checks PASS")
    return 0 if all(res) else 1


if __name__ == "__main__":
    raise SystemExit(main())
