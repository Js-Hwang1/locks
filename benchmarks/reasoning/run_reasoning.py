#!/usr/bin/env python3
"""benchmarks/reasoning/run_reasoning.py -- discoverable reasoning entry
(math500 / aime24 / aime25).

Delegates to the authoritative runner at
vllm/integration/run_reasoning_vllm.py (unchanged; sweep scripts reference that
path). Clean layout without an untested body-move.

Prefer the one-command interface:
    python benchmarks/run.py --method <m> --bench aime25 --budget <B>
    python benchmarks/run.py --method <m> --bench math500 --budget <B>
which assembles the sm_120 container env AND the Qwen3-4B thinking sampling
protocol (temp 0.6 / top-p 0.95 / top-k 20, thinking ON, per-subset max tokens).
This file is the bare runner (--subset math500|aime24|aime25, --method,
--budget, ...). Results: results/qwen3-4B-vllm/{tag}/reasoning/{subset}/...
"""
import os
import sys

_IMPL = os.path.join(
    os.environ.get("KVCOMP_ROOT",
                   os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))),
    "vllm", "integration")
if _IMPL not in sys.path:
    sys.path.insert(0, _IMPL)

from run_reasoning_vllm import main   # noqa: E402

if __name__ == "__main__":
    main()
