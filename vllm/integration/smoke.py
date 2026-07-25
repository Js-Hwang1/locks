"""vLLM engine smoke: load qwen3-4B, greedy-generate a few tokens.

Run (self-contained stack on node-local /tmp — see reference-cluster-fs-watchdog):
  CUDA_VISIBLE_DEVICES=<gpu> scripts/container_exec.sh bash -lc '\
    export LD_LIBRARY_PATH=$(ls -d /tmp/kvcomp_vllm/nvidia/*/lib | tr "\n" ":")$LD_LIBRARY_PATH; \
    export XDG_CACHE_HOME=/tmp/kvcomp_cache VLLM_CACHE_ROOT=/tmp/kvcomp_cache/vllm; \
    PYTHONPATH=/tmp/kvcomp_vllm python vllm/integration/smoke.py'

NOTE: must be a real file — vLLM's engine core uses multiprocessing 'spawn',
which re-imports __main__ and cannot do so from a heredoc/stdin script.
"""
from vllm import LLM, SamplingParams


def main() -> None:
    llm = LLM(model="Qwen/Qwen3-4B", gpu_memory_utilization=0.5,
              max_model_len=8192, enforce_eager=True)
    out = llm.generate(["The capital of France is"],
                       SamplingParams(temperature=0, max_tokens=8))
    print("VLLM_GEN_OK:", out[0].outputs[0].text.strip()[:50])


if __name__ == "__main__":
    main()
