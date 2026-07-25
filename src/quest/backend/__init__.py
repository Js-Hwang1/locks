"""vLLM integration for the standalone Quest backend.

  attn.py      QuestAttentionImpl   -- dense delegate + genuinely-sparse decode
  register.py  QuestAttentionBackend + register() (patches get_attn_backend_cls)

QuestAttentionBackend is a FlashAttentionBackend subclass: every non-pure-decode
path (prefill, mixed, the leading dense layers, cascade, profiling) inherits
stock FA; only pure single-token decode on layers >= dense_layers runs Quest
page selection over the resident K+V paged cache.
"""
from __future__ import annotations

from .attn import QuestAttentionImpl  # noqa: F401
from .register import QuestAttentionBackend, register  # noqa: F401

__all__ = ["register", "QuestAttentionBackend", "QuestAttentionImpl"]
