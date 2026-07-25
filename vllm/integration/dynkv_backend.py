"""vLLM attention-backend scaffold for dynamic block-sparse KV (dyn-rescore).

STATUS: scaffold. Binding happens after the isolated vLLM install validates
(tmp/vllm_pkgs; import + tiny-generate smoke), because vLLM's backend ABI
moves between minor versions — every TODO below is a deliberate binding point
to pin against the INSTALLED version, not against memory.

Serving semantics to reproduce EXACTLY (validated in the research harness,
RULER-4K cr0.9 = 92.38 = ceiling; int4-selection 92.13; 8K/16K sweeps in
flight):

  prefill : untouched (default FA path); context length T recorded.
  decode  : per step, per (layer, KV head):
            1. stage-1 shortlist over context blocks of B=32
               (envelope kernel; SKIPPED when mult*b >= nb -> full key scan)
            2. stage-2 EXACT block log-mass over candidates
               (block_rescore_exact; optionally on int4 keys: kbits=4 config
               = the ~5-6x HBM-resident mode, quality cost measured -0.25)
            3. per-KV-HEAD top-b block tables (head-shared tables measured
               -7.2 @cr0.9 / -28.6 @cr0.99: per-head is NON-NEGOTIABLE)
            4. sparse_paged_decode over [sinks | selected blocks | suffix];
               NO remainder token (rank-1 beta refuted: cwe 95->83.6).
  suffix  : question + generated tokens always fully attended.

Integration map (vLLM >= 0.11, V1 engine):
  * subclass the FlashAttention backend; override the DECODE path only.
    TODO(bind): exact class = vllm.v1.attention.backends.flash_attn.* in the
    installed tree; keep prefill delegate untouched.
  * vLLM's KV cache is paged with per-REQUEST block tables; our per-HEAD
    tables are the Quest-style extension. Two options, decided by profiling:
      (a) keep vLLM pages as storage, run our Triton kernels with per-head
          index tensors derived each step (kernels already take paged-lite
          layout; only the page-address computation changes);
      (b) upstream-style: extend the block table to a head dimension.
    Start with (a): zero core-vLLM changes.
  * config via env (KVCOMP_DYN_BUDGET, KVCOMP_DYN_MULT, KVCOMP_DYN_KBITS,
    KVCOMP_DYN_BLOCK) so the eval runner can sweep without code edits.
  * determinism parity for reproduction: greedy sampling (temperature=0),
    same chat template/truncation as the harness (engine/generate.py's
    _build_prompt_ids), eos set matched. Reproduction gate = RULER-4K
    13-task table within noise of the harness numbers, then 8K/16K/32K.

Eval runner plan (vllm/integration/run_ruler_vllm.py, written after binding):
  load records via kvcomp.benchmarks.ruler -> build prompts identically ->
  vLLM offline LLM(...) generate with max_tokens per record -> score with the
  same bench.score -> results/qwen3-4B-vllm/<method>/... for side-by-side.
"""

# Intentionally import-free: this file documents the binding contract and is
# replaced by the working backend once `import vllm` validates in
# tmp/vllm_pkgs. The Triton kernels it will call are already correct and
# benchmarked: see vllm/kernels/sparse_attn.py and vllm/test_kernels.py.
