"""Bitwise parity: src/chunkkv/reference.chunkkv_compress == official
ChunkKVPress(SnapKVPress) from UNMODIFIED upstream NVIDIA/kvpress
(third_party/kvpress). CPU. Run:
    CHUNKKV_REF=/abs/third_party/kvpress python src/chunkkv/test_parity.py

The upstream press modules (chunkkv_press.py, snapkv_press.py, scorer_press.py,
base_press.py, utils.py) are executed byte-for-byte as shipped; only the
package __init__ (pipeline/attention-patch machinery, irrelevant to selection)
is bypassed so the test runs on any transformers version that provides the
Llama attention helpers.

The seam is the post-RoPE observation-window queries: both sides derive them
with the UPSTREAM helpers (get_prerope_query_states + rotate_half + the same
cos/sin), so any mismatch is in the score/chunk-selection logic itself.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import types

import torch
from torch import nn

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("our_chunkkv_ref",
                                               os.path.join(_HERE, "reference.py"))
_our = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_our)
chunkkv_compress = _our.chunkkv_compress

REF = os.environ.get(
    "CHUNKKV_REF",
    os.path.abspath(os.path.join(_HERE, "..", "..", "third_party", "kvpress")))

# import the upstream press modules WITHOUT executing kvpress/__init__.py
# (which drags in the transformers pipeline machinery): pre-register the
# package skeletons, then import the unmodified submodules normally.
for name, path in (("kvpress", os.path.join(REF, "kvpress")),
                   ("kvpress.presses", os.path.join(REF, "kvpress", "presses"))):
    if name not in sys.modules:
        m = types.ModuleType(name)
        m.__path__ = [path]  # type: ignore[attr-defined]
        sys.modules[name] = m
sys.path.insert(0, REF)

_chunk_mod = importlib.import_module("kvpress.presses.chunkkv_press")
_snap_mod = importlib.import_module("kvpress.presses.snapkv_press")
_utils_mod = importlib.import_module("kvpress.utils")
ChunkKVPress = _chunk_mod.ChunkKVPress
SnapKVPress = _snap_mod.SnapKVPress
get_prerope_query_states = _utils_mod.get_prerope_query_states
from transformers.models.llama.modeling_llama import rotate_half  # noqa: E402


class _Cfg:
    num_attention_heads = 32
    num_key_value_heads = 8


class _Module(nn.Module):
    """Llama-like attention mock: exactly the attributes the upstream press
    reads (config, head_dim, q_proj)."""

    def __init__(self, hidden=4096, n_qh=32, d=128, dtype=torch.float32):
        super().__init__()
        self.config = _Cfg()
        self.head_dim = d
        self.q_proj = nn.Linear(hidden, n_qh * d, bias=False, dtype=dtype)


def _rope(S: int, d: int, dtype, theta: float = 500000.0):
    inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    ang = torch.outer(torch.arange(S, dtype=torch.float32), inv)      # (S, d/2)
    emb = torch.cat([ang, ang], dim=-1)
    return emb.cos().to(dtype)[None], emb.sin().to(dtype)[None]       # (1, S, d)


def _one(S, cr, C, W=64, kernel=5, dtype=torch.float32, seed=0):
    torch.manual_seed(seed)
    n_kv, n_qh, d, hidden = 8, 32, 128, 4096
    module = _Module(hidden, n_qh, d, dtype)
    hidden_states = torch.randn(1, S, hidden, dtype=dtype)
    keys = torch.randn(1, n_kv, S, d, dtype=dtype)
    values = torch.randn(1, n_kv, S, d, dtype=dtype)
    cos, sin = _rope(S, d, dtype)
    kwargs = {"position_embeddings": (cos, sin)}

    # ---- official upstream press, unmodified -------------------------------
    press = ChunkKVPress(press=SnapKVPress(compression_ratio=cr, window_size=W,
                                           kernel_size=kernel), chunk_length=C)
    ko, vo = press.compress(module, hidden_states, keys.clone(), values.clone(),
                            None, kwargs)

    # ---- our reference, fed the SAME post-RoPE window queries --------------
    q = get_prerope_query_states(module, hidden_states[:, -W:])
    cw, sw = cos[:, -W:], sin[:, -W:]
    q = (q * cw.unsqueeze(1)) + (rotate_half(q) * sw.unsqueeze(1))
    kc, vc, kept = chunkkv_compress(q, keys, values, cr, C, W, kernel)

    ek = (kc - ko).abs().max().item() if kc.shape == ko.shape else float("inf")
    ev = (vc - vo).abs().max().item() if vc.shape == vo.shape else float("inf")
    return ek, ev, kc.shape == ko.shape, kc.shape[-2], int(kept.numel())


def main():
    cases = [
        # official registration config (SnapKVPress defaults + chunk 20)
        dict(S=4096, cr=0.9, C=20),
        dict(S=4096, cr=0.5, C=20),
        dict(S=4096, cr=0.9, C=20, dtype=torch.bfloat16),
        dict(S=997, cr=0.9, C=20),            # trailing partial chunk (997 % 20)
        dict(S=997, cr=0.5, C=20, seed=1),
        # paper-preferred chunk size 10 (Table 10) + window/kernel variants
        dict(S=2000, cr=0.95, C=10),
        dict(S=2048, cr=0.75, C=10, W=32, kernel=7),
        dict(S=1234, cr=0.9375, C=16),        # LOCKS page-DOF-like chunk
        dict(S=8000, cr=0.9, C=20, seed=2),
        dict(S=8000, cr=0.96875, C=20, seed=3),   # 2048/64K-style deep ratio
    ]
    worst, n_ok = 0.0, 0
    for c in cases:
        ek, ev, ok, kept, n_idx = _one(**c)
        worst = max(worst, ek, ev)
        n_ok += bool(ok and ek == 0.0 and ev == 0.0)
        print(f"  S={c['S']:>5} cr={c['cr']:<7} C={c['C']:>2} "
              f"W={c.get('W', 64):>2} k={c.get('kernel', 5)} "
              f"dt={str(c.get('dtype', torch.float32)).split('.')[-1]:<8} "
              f"-> kept={kept:>5} idx={n_idx:>5} shape_ok={ok} "
              f"max|dK|={ek:.2e} max|dV|={ev:.2e}")
    assert worst == 0.0, f"ChunkKV reference deviates from official: {worst}"
    print(f"ChunkKV reference == official kvpress ChunkKVPress(SnapKVPress) "
          f"BITWISE, {n_ok}/{len(cases)} cases (worst {worst:.2e})")


if __name__ == "__main__":
    main()
