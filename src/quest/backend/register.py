"""register() -- the vLLM general-plugin entry point for the Quest backend.

Builds the single :class:`QuestConfig` from the environment and patches
``CudaPlatform.get_attn_backend_cls`` so that wherever vLLM would pick the
FlashAttention backend it gets :class:`QuestAttentionBackend` instead -- a
FlashAttentionBackend subclass, so every non-sparse-decode path inherits stock
FA (including the KV-cache shape: Quest keeps K AND V resident).

``KVCOMP_QUEST_DISABLE=1`` makes register() inert (a stock-FA / FullKV line).
This mirrors ``locks.backend.register`` but stripped: no mem / K-only /
lookahead patches (Quest is pure decode-time selection over a resident K+V
cache).  get_name() is deliberately inherited (-> "FLASH_ATTN") so vLLM's
AttentionBackendEnum resolves the registered name; only the impl is swapped.
"""
from __future__ import annotations

import os

from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend

from ..config import QuestConfig, set_active
from .attn import QuestAttentionImpl

_APPLIED = False
_ANNOUNCED = False


class QuestAttentionBackend(FlashAttentionBackend):
    """FlashAttentionBackend with the Quest impl swapped in.

    The builder and KV-cache shape are inherited unchanged: Quest reads the
    stock resident K+V paged cache; only the decode attention impl differs.
    get_name() stays "FLASH_ATTN" (inherited) so vLLM 0.24 resolves the backend
    name in AttentionBackendEnum."""

    @staticmethod
    def get_impl_cls() -> type[QuestAttentionImpl]:
        return QuestAttentionImpl


_FA_PATH = "vllm.v1.attention.backends.flash_attn.FlashAttentionBackend"
_OUR_PATH = f"{__name__}.QuestAttentionBackend"


def register() -> None:
    """vLLM general-plugin entry point (runs in every engine process)."""
    global _APPLIED
    if _APPLIED or os.environ.get("KVCOMP_QUEST_DISABLE"):
        return

    cfg = QuestConfig.from_env()
    set_active(cfg)

    from vllm.platforms import cuda
    # 0.24: get_attn_backend_cls is defined on CudaPlatformBase (CudaPlatform is
    # the Nvml/NonNvml alias). Patch the class in the MRO that defines it.
    target = next(k for k in cuda.CudaPlatform.__mro__
                  if "get_attn_backend_cls" in k.__dict__)
    orig = target.__dict__["get_attn_backend_cls"].__func__

    def get_attn_backend_cls(cls, *args, **kwargs):
        path = orig(cls, *args, **kwargs)
        if path == _FA_PATH:
            global _ANNOUNCED
            if not _ANNOUNCED:
                _ANNOUNCED = True
                bp = (f"{cfg.budget_pages}pg" if cfg.budget_pages is not None
                      else f"{cfg.budget}tok")
                print(f"[quest] ACTIVE budget={bp} page={cfg.page} "
                      f"min_pages={cfg.min_pages} dense_layers={cfg.dense_layers}"
                      f" -> {_OUR_PATH}", flush=True)
            return _OUR_PATH
        return path

    target.get_attn_backend_cls = classmethod(get_attn_backend_cls)
    _APPLIED = True
    print("[quest] registered (patched CudaPlatform.get_attn_backend_cls)",
          flush=True)
