#!/usr/bin/env bash
# Download the missing roster models into the shared HF cache the compute nodes read.
# RUN ON A LOGIN NODE (internet). Compute nodes are offline (HF_HUB_OFFLINE=1).
#
#   export HF_TOKEN=hf_...        # needed for gated Llama-3.1-405B
#   nohup bash scripts/download_models.sh > dl_models.log 2>&1 &   # 405B is ~810GB, hours
#
# Notes:
#   * 405B is FULL bf16 (meta-llama/Llama-3.1-405B-Instruct), NOT the FP8 variant:
#     8x141GB = 1128GB VRAM > 2B/param x 405B = 810GB weights, so it fits resident.
#   * We exclude the duplicate original/*.pth consolidated shards (Llama ships both).
#   * Resumable: re-run to continue an interrupted download.
set -u
export HF_HOME="${HF_HOME:-/lustre/nvwulf/scratch/jungshwang/ICLR27/OPT/hf_cache}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"   # faster; pip install hf_transfer
mkdir -p "$HF_HOME"
TOKARG=""; [ -n "${HF_TOKEN:-}" ] && TOKARG="--token $HF_TOKEN"

echo "HF_HOME=$HF_HOME"
echo "free on target FS:"; df -h "$HF_HOME" | tail -1
echo "hf_transfer: ${HF_HUB_ENABLE_HF_TRANSFER}  (install with: pip install hf_transfer)"
command -v huggingface-cli >/dev/null || { echo "ERROR: huggingface-cli not found (pip install -U huggingface_hub)"; exit 1; }

# Full roster (all vLLM-0.24 arch-verified). model -> approx size | role.
# Base stays Llama-3.1-8B; Qwen roles use Qwen3; wide range adds Llama-4 + megas.
MODELS=(
  "THUDM/glm-4-9b-chat-1m|~18GB|1M long-ctx: SCBench / InfiniteBench / 1M latency"
  "Qwen/Qwen2.5-7B-Instruct-1M|~15GB|1M backup / latency"
  "Qwen/Qwen3-32B|~66GB|capability (dense, practical)"
  "Qwen/Qwen3-Coder-30B-A3B-Instruct|~61GB|SWE-bench (MoE coder)"
  "Qwen/Qwen3-235B-A22B-Instruct-2507|~470GB|capability flagship (MoE)"
  "Qwen/Qwen2.5-Coder-32B-Instruct|~65GB|SWE-bench fallback"
  "meta-llama/Llama-4-Scout-17B-16E-Instruct|~217GB|extreme long-ctx (10M), latest Llama (gated)"
  "deepseek-ai/DeepSeek-V3-0324|~689GB|SoTA open MoE mega"
  "zai-org/GLM-4.6|~714GB|latest GLM MoE mega"
  "meta-llama/Llama-4-Maverick-17B-128E-Instruct|~803GB|latest Llama flagship (gated)"
  "meta-llama/Llama-3.1-405B-Instruct|~810GB bf16|mega -Mem headline, dense (gated)"
  "Qwen/Qwen3-8B|~16GB|base-scale QK-norm dense (generality vs Llama-3.1-8B)"
  "deepseek-ai/DeepSeek-R1|~689GB|reasoning flagship (AIME / reasoning suite)"
  "moonshotai/Kimi-K2-Instruct|~1029GB|1T-param mega (Moonshot; DeepseekV3 arch)"
)
# Base (Llama-3.1-8B), SWA (Gemma-3-12B), Qwen2.5-72B, Qwen3-4B are already cached.
# NOT included (feasible but non-standard attention -> LOCKS applies only to their
# full-attn layers; treat as future work, not generality rows): MiniMax-M2,
# Qwen3-Next-80B (linear/hybrid attention).

for ENTRY in "${MODELS[@]}"; do
  M="${ENTRY%%|*}"; REST="${ENTRY#*|}"; SZ="${REST%%|*}"; ROLE="${REST#*|}"
  echo ""; echo "======================================================================"
  echo "=== $M  ($SZ)   role: $ROLE"
  echo "======================================================================"
  huggingface-cli download "$M" $TOKARG \
    --exclude "original/*" "*.pth" "*.gguf" "consolidated*" \
    && echo "OK: $M" || echo "FAILED: $M  (check gating/HF_TOKEN, disk, or network)"
done
echo ""; echo "=== ALL DONE. Verify each model is loadable on a compute node with HF_HUB_OFFLINE=1. ==="
