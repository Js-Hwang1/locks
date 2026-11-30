#!/usr/bin/env bash
# Execute a command inside the pinned NGC/Singularity runtime.
#
# Expected setup:
#   bash scripts/setup_ngc_container.sh
#
# Usage:
#   scripts/container_exec.sh python scripts/_sanity_imports.py
#   KVCOMP_RUNTIME=singularity scripts/run_matrix_queue.sh 0 logs/snapkv_queue
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

IMAGE_TAG="${KVCOMP_NGC_IMAGE_TAG:-25.08-py3}"
SIF="${KVCOMP_CONTAINER_SIF:-$ROOT/env/container/ngc-pytorch-${IMAGE_TAG}.sif}"
OVERLAY="${KVCOMP_CONTAINER_OVERLAY:-$ROOT/env/container/kvcomp-pydeps-${IMAGE_TAG}.ext3}"
VENV="${KVCOMP_CONTAINER_VENV:-/opt/kvcomp/venv}"
NLTK_OVERLAY="${KVCOMP_CONTAINER_NLTK:-/opt/kvcomp/nltk_data}"
HOME_DIR="${KVCOMP_CONTAINER_HOME:-$ROOT/tmp/container_home}"

if [ ! -f "$SIF" ]; then
  echo "container image missing: $SIF" >&2
  echo "run: bash scripts/setup_ngc_container.sh" >&2
  exit 2
fi
if [ ! -f "$OVERLAY" ]; then
  echo "container overlay missing: $OVERLAY" >&2
  echo "run: bash scripts/setup_ngc_container.sh" >&2
  exit 2
fi

mkdir -p "$ROOT/env/container/cache" "$HOME_DIR"
export SINGULARITY_CACHEDIR="${SINGULARITY_CACHEDIR:-$ROOT/env/container/cache}"
export SINGULARITY_TMPDIR="${SINGULARITY_TMPDIR:-/tmp/kvcomp-singularity-$USER}"
mkdir -p "$SINGULARITY_TMPDIR"

binds=("$ROOT:$ROOT")
for p in "${HF_HOME:-}" "${KVCOMP_DATA_DIR:-}" "${TMPDIR:-$ROOT/tmp}"; do
  if [ -n "$p" ]; then
    mkdir -p "$p"
    binds+=("$p:$p")
  fi
done

env_args=()
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  env_args+=(--env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
fi
# --cleanenv strips host env, so opt-in toggles must be forwarded explicitly.
# KVCOMP_BATCH gates the additive batched eval path (runner.py); forwarded ONLY
# when set, so the default (unset) per-row path is byte-unchanged for existing configurations.
if [ -n "${KVCOMP_BATCH:-}" ]; then
  env_args+=(--env "KVCOMP_BATCH=$KVCOMP_BATCH")
fi
# ea-transport (methods/ea_transport.py): leave-one-task-out + bank override.
if [ -n "${KVCOMP_LOTO_TASK:-}" ]; then
  env_args+=(--env "KVCOMP_LOTO_TASK=$KVCOMP_LOTO_TASK")
fi
if [ -n "${KVCOMP_QLAW_BANK:-}" ]; then
  env_args+=(--env "KVCOMP_QLAW_BANK=$KVCOMP_QLAW_BANK")
fi
if [ -n "${KVCOMP_DISTILL_CKPT:-}" ]; then
  env_args+=(--env "KVCOMP_DISTILL_CKPT=$KVCOMP_DISTILL_CKPT")
fi
if [ -n "${KVCOMP_PART_DEBUG:-}" ]; then
  env_args+=(--env "KVCOMP_PART_DEBUG=$KVCOMP_PART_DEBUG")
fi
# LongBench-v2 official protocol: middle truncation (generate.py::_truncate_ctx).
if [ -n "${KVCOMP_TRUNC_MODE:-}" ]; then
  env_args+=(--env "KVCOMP_TRUNC_MODE=$KVCOMP_TRUNC_MODE")
fi
# Record sharding across independent model instances (runner.py KVCOMP_RECORD_SLICE).
if [ -n "${KVCOMP_RECORD_SLICE:-}" ]; then
  env_args+=(--env "KVCOMP_RECORD_SLICE=$KVCOMP_RECORD_SLICE")
fi
# ChunkKV hyperparameters (src/chunkkv/config.py reads these INSIDE the container;
# default chunk=20/window=64 = official kvpress; paper-matched sweep needs 10/32).
# Forwarded ONLY when set, so unset => byte-unchanged official-config runs.
if [ -n "${KVCOMP_CHUNKKV_CHUNK:-}" ]; then
  env_args+=(--env "KVCOMP_CHUNKKV_CHUNK=$KVCOMP_CHUNKKV_CHUNK")
fi
if [ -n "${KVCOMP_CHUNKKV_WINDOW:-}" ]; then
  env_args+=(--env "KVCOMP_CHUNKKV_WINDOW=$KVCOMP_CHUNKKV_WINDOW")
fi
if [ -n "${KVCOMP_CHUNKKV_KERNEL:-}" ]; then
  env_args+=(--env "KVCOMP_CHUNKKV_KERNEL=$KVCOMP_CHUNKKV_KERNEL")
fi

exec singularity exec --nv --cleanenv --no-home \
  --home "$HOME_DIR:/home/kvcomp" \
  --pwd "$ROOT" \
  --overlay "$OVERLAY:ro" \
  --bind "$(IFS=,; echo "${binds[*]}")" \
  "${env_args[@]}" \
  --env "KVCOMP_INSIDE_CONTAINER=1" \
  --env "KVCOMP_ROOT=$ROOT" \
  --env "HF_TOKEN=${HF_TOKEN:-}" \
  --env "HF_HOME=${HF_HOME:-$ROOT/hf_cache}" \
  --env "KVCOMP_DATA_DIR=${KVCOMP_DATA_DIR:-$ROOT/data}" \
  --env "KVPRESS_DIR=${KVPRESS_DIR:-$ROOT/third_party/kvpress}" \
  --env "NLTK_DATA=$NLTK_OVERLAY" \
  --env "PYTHONNOUSERSITE=1" \
  --env "PYTHONUNBUFFERED=1" \
  --env "PYTHONPATH=$ROOT/src" \
  --env "PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
  "$SIF" \
  bash -lc "source '$VENV/bin/activate' && cd '$ROOT' && exec \"\$@\"" bash "$@"
