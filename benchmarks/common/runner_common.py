"""benchmarks/common/runner_common.py -- discoverable re-export of the
authoritative runner config module.

The battle-tested implementation lives at vllm/integration/runner_common.py
(configure_env, leaf_dir, make_llm, ... -- the single method->plugin/env
mapping every runner calls). It is NOT moved here: ~40 sweep scripts and a
function-level circular import (runner_common <-> run_longbench_vllm.ensure_
plugin) reference the old path, and a physical move must be validated on-GPU.

This shim makes the config reachable from the clean benchmarks/ tree:

    from benchmarks.common import runner_common as rc   # same object

so new code can discover it here while the impl stays put. When the parent
does the physical relocation (on a node where the circular import can be
tested), swap this file's body for the real module and leave a shim at the
old path instead.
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
