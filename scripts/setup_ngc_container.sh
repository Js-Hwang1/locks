#!/bin/bash
# Rebuild the NGC container image + kvcomp-pydeps overlay that container_exec.sh
# requires. RECONSTRUCTED 2026-07-28 after the cluster update/outage wiped
# env/container/*.sif + *.ext3 off scratch (no backup survived). Run ON A
# COMPUTE NODE (the Lustre login-node watchdog SIGKILLs large scratch writes).
#
#   ssh <compute-node> "bash /lustre/.../OPT/scripts/setup_ngc_container.sh"
#
# Produces:
#   env/container/ngc-pytorch-25.08-py3.sif      (public NGC base, anon pull)
#   env/container/kvcomp-pydeps-25.08-py3.ext3   (venv at /opt/kvcomp/venv,
#                                                 --system-site-packages -> SIF torch)
# The vLLM 0.24 stack itself is NOT in the overlay; it is pip-installed node-local
# into /tmp/kvcomp_vllm24 by scripts/bootstrap_vllm24_node.sh (PYTHONPATH shadow).
# Reasoning scorers (src/kvcomp/benchmarks/reasoning.py) are pure stdlib, so the
# overlay dep set does not affect byte-identical math500/aime26 scoring.
set -euo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
C=$R/env/container
IMAGE_TAG="${KVCOMP_NGC_IMAGE_TAG:-25.08-py3}"
SIF=$C/ngc-pytorch-${IMAGE_TAG}.sif
OVL=$C/kvcomp-pydeps-${IMAGE_TAG}.ext3
mkdir -p "$C" /tmp/sing_tmp /tmp/sing_cache
export SINGULARITY_TMPDIR=/tmp/sing_tmp SINGULARITY_CACHEDIR=/tmp/sing_cache

if [ ! -f "$SIF" ]; then
  echo "[setup] pulling base NGC image (anonymous) ..."
  ( cd "$C" && singularity pull --disable-cache "$(basename "$SIF")" \
      "docker://nvcr.io/nvidia/pytorch:${IMAGE_TAG}" )
fi

if [ ! -f "$OVL" ]; then
  echo "[setup] building overlay venv ..."
  # `singularity overlay create` makes the upper/+work/ layout that --overlay :ro
  # requires at run time (a bare mkfs.ext3 fails to mount ro). --create-dir
  # pre-makes /opt/kvcomp USER-OWNED so the non-root venv build can write there
  # (this node has no fakeroot UID mapping; /opt is root-owned in the base SIF).
  # /opt/kvcomp holds the venv; $R is pre-created so container_exec's $ROOT:$ROOT
  # bind mount has a destination inside the :ro overlay (base image has no /lustre).
  singularity overlay create --size 6144 --create-dir /opt/kvcomp --create-dir "$R" "$OVL"
  singularity exec --overlay "$OVL" "$SIF" bash -c '
    set -e
    mkdir -p /opt/kvcomp/nltk_data
    python -m venv --system-site-packages /opt/kvcomp/venv
    source /opt/kvcomp/venv/bin/activate
    python -m pip install --no-input -q --upgrade pip setuptools wheel
    python -c "import sys,torch; print(\"VENV-OK\", sys.version.split()[0], torch.__version__)"
  '
fi
echo "[setup] done: $SIF + $OVL"
