#!/usr/bin/env python3
"""benchmarks/longbenchv1/run_longbench.py -- discoverable LongBench-v1 entry.

Delegates to the authoritative runner at
vllm/integration/run_longbench_vllm.py (unchanged; ~40 sweep scripts and the
runner_common<->ensure_plugin circular import still reference that path). This
gives the clean benchmarks/{bench}/ layout without an untested body-move.

For the ONE-command interface prefer:
    python benchmarks/run.py --method <m> --bench longbenchv1 --subset <s> --budget <B>
which assembles the sm_120 container env for you. This file is the bare runner
(you must supply the env block yourself, as the sweep scripts do).

Args are identical to the underlying runner (--subset required, --method,
--budget, --tag, ...). Results land at the unchanged
results/{model}-vllm/{tag}/longbench/{subset}/... convention.
"""
import os
import sys

_IMPL = os.path.join(
    os.environ.get("KVCOMP_ROOT",
                   os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))),
    "vllm", "integration")
if _IMPL not in sys.path:
    sys.path.insert(0, _IMPL)

from run_longbench_vllm import main   # noqa: E402

if __name__ == "__main__":
    main()
