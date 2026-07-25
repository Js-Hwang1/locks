"""RocketKV (Behnam et al., ICML 2025; arXiv:2502.14051) as a standalone,
genuinely-sparse vLLM decode backend. See config.py for the method summary and
reference.py for the line-by-line transcription of NVlabs/RocketKV @ 63637c8."""
from .config import RocketKVConfig, get_active, set_active  # noqa: F401
