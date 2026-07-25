"""register() -- vLLM general-plugin entry point for the ChunkKV backend.
Mirrors src/snapkv/backend/register.py. KVCOMP_CHUNKKV_DISABLE=1 makes it inert."""
from __future__ import annotations

import os

from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend

from ..config import ChunkKVConfig, set_active
from .attn import ChunkKVAttentionImpl

_APPLIED = False
_ANNOUNCED = False


class ChunkKVAttentionBackend(FlashAttentionBackend):
    @staticmethod
    def get_impl_cls() -> type[ChunkKVAttentionImpl]:
        return ChunkKVAttentionImpl


_FA_PATH = "vllm.v1.attention.backends.flash_attn.FlashAttentionBackend"
_OUR_PATH = f"{__name__}.ChunkKVAttentionBackend"


def register() -> None:
    global _APPLIED
    if _APPLIED or os.environ.get("KVCOMP_CHUNKKV_DISABLE"):
        return
    cfg = ChunkKVConfig.from_env()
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
                print(f"[chunkkv] ACTIVE budget={cfg.budget} "
                      f"chunk={cfg.chunk_length} window={cfg.window_size} "
                      f"kernel={cfg.kernel_size} -> {_OUR_PATH}", flush=True)
            return _OUR_PATH
        return path

    target.get_attn_backend_cls = classmethod(get_attn_backend_cls)
    _APPLIED = True
    print("[chunkkv] registered (patched CudaPlatform.get_attn_backend_cls)",
          flush=True)
