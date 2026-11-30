"""Re-export the shared benchmark runner configuration.

The implementation remains in ``vllm/integration/runner_common.py`` so existing
runner imports continue to resolve to the same module. This wrapper also
exposes it through ``from benchmarks.common import runner_common``.
"""
import os
import sys

_IMPL = os.path.join(
    os.environ.get("KVCOMP_ROOT",
                   os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))),
    "vllm", "integration")
if _IMPL not in sys.path:
    sys.path.insert(0, _IMPL)

from runner_common import *          # noqa: F401,F403,E402  (re-export the API)
import runner_common as _rc          # noqa: E402

# forward the module's public names (including any not covered by *)
for _name in dir(_rc):
    if not _name.startswith("_"):
        globals()[_name] = getattr(_rc, _name)
