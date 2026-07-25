#!/usr/bin/env python3
"""benchmarks/ruler/run_ruler.py -- discoverable RULER entry.

Delegates to the authoritative runner at vllm/integration/run_ruler_vllm.py
(unchanged; the sweep scripts still reference that path). Clean layout without
an untested body-move.

Prefer the one-command interface:
    python benchmarks/run.py --method <m> --bench ruler --length 16384 \
        --subset all --budget <B>
which assembles the sm_120 container env. This file is the bare runner
(--length {4096,8192,16384,32768}, --subset all|<task>, --method, --budget,
--tag, ...). Results: results/{model}-vllm/{tag}/ruler/{length}/{task}/...
"""
import os
import sys

_IMPL = os.path.join(
    os.environ.get("KVCOMP_ROOT",
                   os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))),
    "vllm", "integration")
if _IMPL not in sys.path:
    sys.path.insert(0, _IMPL)

from run_ruler_vllm import main   # noqa: E402

if __name__ == "__main__":
    main()
