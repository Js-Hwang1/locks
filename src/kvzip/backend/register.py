"""register() -- vLLM general-plugin entry point for the KVzip backend.
Mirrors src/snapkv/backend/register.py. KVCOMP_KVZIP_DISABLE=1 makes it inert."""
from __future__ import annotations

import os

from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend

from ..config import KVzipConfig, set_active
from .attn import KVzipAttentionImpl

_APPLIED = False
_ANNOUNCED = False


class KVzipAttentionBackend(FlashAttentionBackend):
    @staticmethod
    def get_impl_cls() -> type[KVzipAttentionImpl]:
        return KVzipAttentionImpl


_FA_PATH = "vllm.v1.attention.backends.flash_attn.FlashAttentionBackend"
_OUR_PATH = f"{__name__}.KVzipAttentionBackend"


def register() -> None:
    global _APPLIED
    if _APPLIED or os.environ.get("KVCOMP_KVZIP_DISABLE"):
        return
    cfg = KVzipConfig.from_env()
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
                print(f"[kvzip] ACTIVE budget={cfg.budget} n_sink={cfg.n_sink} "
                      f"-> {_OUR_PATH}", flush=True)
            return _OUR_PATH
        return path

    target.get_attn_backend_cls = classmethod(get_attn_backend_cls)
    _APPLIED = True
    print("[kvzip] registered (patched CudaPlatform.get_attn_backend_cls)", flush=True)
