"""register() -- the vLLM general-plugin entry point for the MagicPIG backend.

Builds the single :class:`MagicPIGConfig` from the environment and patches
``CudaPlatform.get_attn_backend_cls`` so vLLM's FlashAttention choice is replaced
by :class:`MagicPIGAttentionBackend` (a FlashAttentionBackend subclass, so every
non-sparse-decode path inherits stock FA, including the resident K+V cache shape).

``KVCOMP_MAGICPIG_DISABLE=1`` makes register() inert. Mirrors src/quest/backend/
register.py exactly; get_name() stays "FLASH_ATTN" (inherited).
"""
from __future__ import annotations

import os

from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend

from ..config import MagicPIGConfig, set_active
from .attn import MagicPIGAttentionImpl

_APPLIED = False
_ANNOUNCED = False


class MagicPIGAttentionBackend(FlashAttentionBackend):
    """FlashAttentionBackend with the MagicPIG impl swapped in (builder and KV
    cache shape inherited unchanged; only the decode attention impl differs)."""

    @staticmethod
    def get_impl_cls() -> type[MagicPIGAttentionImpl]:
        return MagicPIGAttentionImpl


_FA_PATH = "vllm.v1.attention.backends.flash_attn.FlashAttentionBackend"
_OUR_PATH = f"{__name__}.MagicPIGAttentionBackend"


def register() -> None:
    """vLLM general-plugin entry point (runs in every engine process)."""
    global _APPLIED
    if _APPLIED or os.environ.get("KVCOMP_MAGICPIG_DISABLE"):
        return

    cfg = MagicPIGConfig.from_env()
    set_active(cfg)

    from vllm.platforms import cuda
    target = next(k for k in cuda.CudaPlatform.__mro__
                  if "get_attn_backend_cls" in k.__dict__)
    orig = target.__dict__["get_attn_backend_cls"].__func__

    def get_attn_backend_cls(cls, *args, **kwargs):
        path = orig(cls, *args, **kwargs)
        if path == _FA_PATH:
            global _ANNOUNCED
            if not _ANNOUNCED:
                _ANNOUNCED = True
                print(f"[magicpig] ACTIVE K={cfg.K} L={cfg.L} sink={cfg.num_sink} "
                      f"local={cfg.num_local} dense_layers={list(cfg.dense_layers)} "
                      f"-> {_OUR_PATH}", flush=True)
            return _OUR_PATH
        return path

    target.get_attn_backend_cls = classmethod(get_attn_backend_cls)
    _APPLIED = True
    print("[magicpig] registered (patched CudaPlatform.get_attn_backend_cls)",
          flush=True)
