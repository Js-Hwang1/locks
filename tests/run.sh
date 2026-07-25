#!/usr/bin/env bash
# Run the LOCKS-fast test suite inside the canonical NGC container.
#
# Usage:
#   tests/run.sh                      # GPU 1, full suite
#   tests/run.sh 1 -m kernels         # only the kernel bitwise gates
#   tests/run.sh 1 -m edge            # only the edge-case gates
#   tests/run.sh 1 -m 'not serving'   # everything except the slow engine gates
#   tests/run.sh 1 tests/test_serving_single.py -x
#
# First arg is the GPU index (default 1 = the GPU granted on h200x4-04); the
# rest are passed straight through to pytest. Env block is the canonical one
# from scratch_dram_repro/run_eq.sh + $KVCOMP_ROOT/src on PYTHONPATH (for
# `locks`). The hand-CUDA kernels build once (~2-3 min) at first use and cache.
set -u
cd "$(dirname "$0")/.."

GPU=1
if [[ "${1:-}" =~ ^[0-9]+$ ]]; then GPU=$1; shift; fi

# container_exec.sh runs --cleanenv: forward the test-sizing knobs explicitly
# (LOCKS_TEST_GPU_UTIL lets the serving gates share a GPU with another job).
UTIL="${LOCKS_TEST_GPU_UTIL:-0.55}"
BLOCKS="${LOCKS_TEST_GPU_BLOCKS:-12000}"

CUDA_VISIBLE_DEVICES=$GPU scripts/container_exec.sh bash -lc '
  export LOCKS_TEST_GPU_UTIL='"$UTIL"' LOCKS_TEST_GPU_BLOCKS='"$BLOCKS"'
  export HOME=/tmp/kvcomp_home
  mkdir -p /tmp/kvcomp_home /tmp/kvcomp_cache24/triton
  export KVCOMP_VLLM_SITE=/tmp/kvcomp_vllm24
  export LD_LIBRARY_PATH=$(ls -d /tmp/kvcomp_vllm24/nvidia/*/lib 2>/dev/null | tr "\n" ":")${LD_LIBRARY_PATH:-}
  export XDG_CACHE_HOME=/tmp/kvcomp_cache24 VLLM_CACHE_ROOT=/tmp/kvcomp_cache24/vllm
  export TRITON_CACHE_DIR=/tmp/kvcomp_cache24/triton HF_HOME=$KVCOMP_ROOT/hf_cache
  export TRITON_LIBCUDA_PATH=/.singularity.d/libs
  export PYTHONPATH=/tmp/kvcomp_vllm24:$KVCOMP_ROOT/src
  export VLLM_LOGGING_LEVEL=WARNING
  python -m pytest "$@"
' pytest "$@"
echo "[tests/run.sh] gpu=$GPU rc=$? args=[$*]"
