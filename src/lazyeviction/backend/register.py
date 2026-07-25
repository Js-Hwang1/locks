"""register() -- the vLLM general-plugin entry point for the LazyEviction backend.

Mirrors src/rkv / src/triattention: patches CudaPlatform.get_attn_backend_cls so the
FlashAttention choice is replaced by LazyEvictAttentionBackend (a
FlashAttentionBackend subclass -> non-decode paths inherit stock FA, resident K+V
cache shape). KVCOMP_LAZYEVICT_DISABLE=1 makes register() inert. get_name() stays
"FLASH_ATTN".
"""
from __future__ import annotations

import os

from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend

from ..config import LazyEvictConfig, set_active
from .attn import LazyEvictAttentionImpl

_APPLIED = False
_ANNOUNCED = False


class LazyEvictAttentionBackend(FlashAttentionBackend):
    @staticmethod
    def get_impl_cls() -> type[LazyEvictAttentionImpl]:
        return LazyEvictAttentionImpl


_FA_PATH = "vllm.v1.attention.backends.flash_attn.FlashAttentionBackend"
_OUR_PATH = f"{__name__}.LazyEvictAttentionBackend"


def register() -> None:
    global _APPLIED
    if _APPLIED or os.environ.get("KVCOMP_LAZYEVICT_DISABLE"):
        return
    cfg = LazyEvictConfig.from_env()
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
                print(f"[lazyeviction] ACTIVE budget={cfg.budget} "
                      f"window={cfg.resolved_window} alpha={cfg.alpha} "
                      f"-> {_OUR_PATH}", flush=True)
            return _OUR_PATH
        return path

    target.get_attn_backend_cls = classmethod(get_attn_backend_cls)
    _APPLIED = True
    print("[lazyeviction] registered (patched CudaPlatform.get_attn_backend_cls)",
          flush=True)
