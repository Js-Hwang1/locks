"""vLLM integration for the standalone ParisKV backend.

  attn.py      PariskvAttentionImpl -- dense delegate + genuinely-sparse decode
  register.py  PariskvAttentionBackend + register() (patches get_attn_backend_cls)
"""
from __future__ import annotations

from .attn import PariskvAttentionImpl  # noqa: F401
from .register import PariskvAttentionBackend, register  # noqa: F401

__all__ = ["register", "PariskvAttentionBackend", "PariskvAttentionImpl"]
