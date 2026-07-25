"""Bitwise parity: src/tova/reference must equal the OFFICIAL TOVACache.reduce.

The official omission logic is a single method, ``TOVACache.reduce``
(baselines/TOVA/src/tova_cache.py:31-51). We import that UNMODIFIED function by
file path and invoke it on a lightweight shim carrying the same
``cache_size / key_cache / value_cache`` attributes it reads -- so the executed
body is byte-for-byte the official code, with no coupling to the installed
transformers ``DynamicCache`` storage layout. CPU-friendly. Run (in container):

    PYTHONPATH=$KVCOMP_ROOT/src python src/tova/test_parity.py
    # or point at a different checkout:
    TOVA_REF=/abs/path/to/baselines/TOVA python src/tova/test_parity.py

Gates:
  (1) select + gather == official reduce, BITWISE, over (key,value) caches (MHA,
      GQA, and the num_keys<=C no-op branch).
  (2) the DECODE scorer (tova_score_from_cache: softmax-per-head then mean-over-
      heads, computed from the resident (q,K) each step) selects EXACTLY the
      positions the official reduce keeps when fed the equivalent softmaxed
      attention -- i.e. the vLLM backend's score is the official omission score.
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))

# OURS (src/tova.reference), imported by file path so `src` need not be on PATH.
_spec = importlib.util.spec_from_file_location("our_tova_ref",
                                               os.path.join(_HERE, "reference.py"))
_our = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_our)
tova_select = _our.tova_select
tova_gather = _our.tova_gather
tova_score_from_cache = _our.tova_score_from_cache

# OFFICIAL TOVACache.reduce, imported UNMODIFIED by file path.
_REF = os.environ.get("TOVA_REF", os.path.join(_ROOT, "baselines", "TOVA"))
_off_path = os.path.join(_REF, "src", "tova_cache.py")
_ospec = importlib.util.spec_from_file_location("official_tova_cache", _off_path)
_off = importlib.util.module_from_spec(_ospec)
_ospec.loader.exec_module(_off)                 # needs transformers (in container)
OfficialTOVACache = _off.TOVACache
_official_reduce = OfficialTOVACache.reduce      # the unmodified official function


class _Shim:
    """Minimal `self` for TOVACache.reduce: only cache_size / key_cache /
    value_cache are read/written (tova_cache.py:38-51)."""
    def __init__(self, cache_size, key, value):
        self.cache_size = cache_size
        self.key_cache = [key]
        self.value_cache = [value]


PASS = True


def _report(name, ok, extra=""):
    global PASS
    PASS = PASS and ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {extra}")


def _official(cache_size, key, value, attn_weights):
    """Run the unmodified official reduce; return (key_c, value_c) or the inputs
    unchanged when num_keys<=C (reduce returns None and mutates nothing)."""
    shim = _Shim(cache_size, key.clone(), value.clone())
    _official_reduce(shim, 0, attn_weights)
    return shim.key_cache[0], shim.value_cache[0]


def _case_select_gather(bsz, n_qh, n_kv, num_keys, C, d, seed):
    torch.manual_seed(seed)
    attn = torch.softmax(torch.randn(bsz, n_qh, 1, num_keys), dim=-1)
    key = torch.randn(bsz, n_kv, num_keys, d)
    val = torch.randn(bsz, n_kv, num_keys, d)

    ko, vo = _official(C, key, val, attn)
    ind = tova_select(attn, C)
    if ind is None:                                  # no-op branch (num_keys<=C)
        ok = (ko.shape == key.shape and torch.equal(ko, key) and torch.equal(vo, val))
        _report(f"no-op  n_qh={n_qh} n_kv={n_kv} keys={num_keys}<=C={C}", ok)
        return
    kc, vc = tova_gather(key, ind), tova_gather(val, ind)
    ek = (kc - ko).abs().max().item()
    ev = (vc - vo).abs().max().item()
    ok = (kc.shape == ko.shape and ek == 0.0 and ev == 0.0)
    _report(f"select+gather  n_qh={n_qh} n_kv={n_kv} keys={num_keys} C={C}",
            ok, f"kept={kc.shape[2]} max|dK|={ek:.1e} max|dV|={ev:.1e}")


def _case_decode_scorer(n_qh, n_kv, L, C, d, seed):
    """The backend's resident-cache scorer must keep the SAME positions the
    official reduce keeps for a q_len==1 decode step (no additive mask)."""
    torch.manual_seed(seed)
    groups = n_qh // n_kv
    kv_of_h = torch.arange(n_qh) // groups
    q = torch.randn(n_qh, d)
    K_kv = torch.randn(n_kv, L, d)
    K_qh = K_kv[kv_of_h]                              # (n_qh, L, d) per-q-head
    scale = 1.0 / math.sqrt(d)

    # ours: score from resident (q, K) -> top-C positions (sorted, as reduce sorts)
    score = tova_score_from_cache(q, K_qh, scale)
    mine = torch.sort(torch.topk(score, C).indices).values

    # official: feed reduce the equivalent softmaxed attention; recover survivors
    # from position markers written into the value cache.
    logits = torch.einsum("hd,hld->hl", q, K_qh) * scale
    attn = torch.softmax(logits, dim=-1).view(1, n_qh, 1, L)
    marker = torch.arange(L, dtype=torch.float32).view(1, 1, L, 1).expand(1, n_kv, L, d).clone()
    _, vo = _official(C, marker.clone(), marker, attn)
    official = vo[0, 0, :, 0].long()                 # sorted survivor positions
    ok = bool(torch.equal(mine, official))
    _report(f"decode scorer  n_qh={n_qh} n_kv={n_kv} L={L} C={C}", ok,
            f"overlap={ (mine.unsqueeze(1)==official.unsqueeze(0)).any(1).float().mean().item():.3f }")


def main():
    # (1) select + gather, incl. MHA / GQA / no-op
    _case_select_gather(1, 32, 8, 400, 128, 128, 0)     # GQA (Qwen3-4B shape)
    _case_select_gather(1, 32, 8, 300, 64, 128, 1)      # GQA smaller budget
    _case_select_gather(2, 16, 16, 1000, 256, 96, 2)    # MHA, bsz=2
    _case_select_gather(1, 8, 8, 64, 128, 64, 3)        # num_keys<=C -> no-op
    _case_select_gather(1, 32, 8, 2049, 2048, 128, 4)   # C=2048 grid top
    # (2) decode-time resident scorer == official aggregation
    _case_decode_scorer(32, 8, 400, 128, 128, 10)
    _case_decode_scorer(32, 8, 900, 256, 128, 11)
    _case_decode_scorer(16, 16, 500, 64, 96, 12)        # MHA

    print("\nPARITY", "PASS" if PASS else "FAIL")
    return 0 if PASS else 1


if __name__ == "__main__":
    sys.exit(main())
