"""register() -- the vLLM general-plugin entry point for the TOVA backend.

Mirrors src/rkv / src/triattention: patches CudaPlatform.get_attn_backend_cls so
the FlashAttention choice is replaced by TOVAAttentionBackend (a
FlashAttentionBackend subclass -> non-decode paths inherit stock FA, resident K+V
cache shape). KVCOMP_TOVA_DISABLE=1 makes register() inert. get_name() stays
"FLASH_ATTN".
"""
from __future__ import annotations

import os

from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend

from ..config import TOVAConfig, set_active
from .attn import TOVAAttentionImpl

_APPLIED = False
_ANNOUNCED = False


class TOVAAttentionBackend(FlashAttentionBackend):
    @staticmethod
    def get_impl_cls() -> type[TOVAAttentionImpl]:
        return TOVAAttentionImpl


_FA_PATH = "vllm.v1.attention.backends.flash_attn.FlashAttentionBackend"
_OUR_PATH = f"{__name__}.TOVAAttentionBackend"


def register() -> None:
    global _APPLIED
    if _APPLIED or os.environ.get("KVCOMP_TOVA_DISABLE"):
        return
    cfg = TOVAConfig.from_env()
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
                print(f"[tova] ACTIVE cache_size={cfg.budget} "
                      f"dense_layers={cfg.dense_layers} -> {_OUR_PATH}", flush=True)
            return _OUR_PATH
        return path

    target.get_attn_backend_cls = classmethod(get_attn_backend_cls)
    _APPLIED = True
    print("[tova] registered (patched CudaPlatform.get_attn_backend_cls)", flush=True)
