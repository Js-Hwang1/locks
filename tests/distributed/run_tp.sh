#!/usr/bin/env bash
# LOCKS multi-GPU (tensor-parallel) correctness gate.
#
# Usage:
#   tests/distributed/run_tp.sh 2       # TP=2 on THIS node (h200x4-04), GPUs 2,3
#   tests/distributed/run_tp.sh 4       # TP=4 on h200x4-02 (ssh h200x4-02-ib)
#   tests/distributed/run_tp.sh all     # 2 (local) then 4 (remote)
#
# Runs pytest INSIDE the NGC container with the canonical env (from
# scratch_dram_repro/run_eq.sh) + $KVCOMP_ROOT/src on PYTHONPATH for the `locks`
# package. The pytest process spawns one isolated vLLM subprocess per config
# (fresh vLLM init per TP config); those children inherit the exported env.
#
# GPU / node policy (updated 2026-07-05):
#   * h200x4-04 (THIS node): sibling agents use GPUs 0,1 -> TP=2 takes 2,3.
#   * h200x4-02 (idle, Lustre-shared repo, /tmp stack bootstrapped): TP=4 uses
#     GPUs 0,1,2,3. Reach it via `ssh h200x4-02-ib`.
#   * TP=8 is OUT OF SCOPE (only 4 GPUs/node; would need multi-node TP).
#     h200x8-03 is NOT used.
set -u
cd "$(dirname "$0")/../.." # repo root
REPO=$(pwd)
REMOTE_NODE=h200x4-02-ib

run_local() { # $1=tp  $2=CUDA_VISIBLE_DEVICES  (runs pytest on THIS node)
  local tp=$1 gpus=$2
  echo "[run_tp] === TP=$tp on $(hostname) GPUs=$gpus ==="
  CUDA_VISIBLE_DEVICES=$gpus scripts/container_exec.sh bash -lc '
    set -u
    export HOME=/tmp/kvcomp_home
    mkdir -p /tmp/kvcomp_home /tmp/kvcomp_cache24/triton /tmp/locks_tp_results
    export KVCOMP_VLLM_SITE=/tmp/kvcomp_vllm24
    export LD_LIBRARY_PATH=$(ls -d /tmp/kvcomp_vllm24/nvidia/*/lib 2>/dev/null | tr "\n" ":")${LD_LIBRARY_PATH:-}
    export XDG_CACHE_HOME=/tmp/kvcomp_cache24 VLLM_CACHE_ROOT=/tmp/kvcomp_cache24/vllm
    export TRITON_CACHE_DIR=/tmp/kvcomp_cache24/triton HF_HOME=$KVCOMP_ROOT/hf_cache
    export TRITON_LIBCUDA_PATH=/.singularity.d/libs
    export PYTHONPATH=/tmp/kvcomp_vllm24:$KVCOMP_ROOT/src
    export VLLM_LOGGING_LEVEL=WARNING
    export LOCKS_TP='"$tp"'
    python -m pytest tests/distributed/test_tp_fast.py -p no:cacheprovider -v -s
  '
  local rc=$?
  echo "[run_tp] === TP=$tp DONE rc=$rc ==="
  return $rc
}

run_remote() { # $1=tp  $2=gpus  (dispatch to h200x4-02)
  local tp=$1 gpus=$2
  echo "[run_tp] checking $REMOTE_NODE stack ..."
  if ! ssh "$REMOTE_NODE" 'ls -d /tmp/kvcomp_vllm24 /tmp/kvcomp_home >/dev/null 2>&1 && echo READY' \
        2>/dev/null | grep -q READY; then
    echo "[run_tp] $REMOTE_NODE /tmp stack not ready -- aborting (do NOT fall back to another node)" >&2
    return 3
  fi
  echo "[run_tp] dispatching TP=$tp to $REMOTE_NODE (GPUs=$gpus) ..."
  ssh "$REMOTE_NODE" "cd '$REPO' && bash tests/distributed/run_tp.sh __here $tp $gpus"
}

case "${1:-2}" in
  __here) run_local "$2" "$3" ;;          # internal: run locally with given GPUs
  2)      run_local 2 "2,3" ;;            # h200x4-04
  4)      run_remote 4 "0,1,2,3" ;;       # h200x4-02
  local)  run_local 2 "2,3" ;;
  all)
    rc=0
    run_local  2 "2,3"      || rc=$?
    run_remote 4 "0,1,2,3"  || rc=$?
    exit $rc ;;
  *) echo "usage: $0 [2|4|all]" >&2; exit 2 ;;
esac
