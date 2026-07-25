# Dynamic block-sparse KV kernels (vLLM-shaped)

Custom Triton kernels for the decode-time dynamic-KV framework measured in this
repo: per-step, per-(KV-head) top-b **block** selection at PagedAttention
granularity, with the (Z,U) **remainder-mass correction** for everything not
selected. Targets the measured frontier:

    per-step budget   dyn-quest (naive index)   dyn-oracle (ceiling)   FullKV
    10%  (cr 0.90)          78.0                      92.4              93.7
     5%  (cr 0.95)          70.0                      91.2              93.7
     1%  (cr 0.99)          24.2                      88.4              93.7

Pipeline per decode step, per layer (kernels in `kernels/`):

  1. `block_score_envelope`   q x per-block (lo, hi) key envelopes -> block scores
                              (stage-1 shortlist; centroid / learned-linear
                              variants reuse the same dot kernel on transformed q)
  2. `block_rescore_exact`    EXACT log-mass (logsumexp of q.k) over the shortlist
                              candidates only (stage-2; kills the envelope's
                              discrimination failure at ~m*b block-key reads)
  3. topk (torch)             final b blocks per KV head -> block table
  4. `sparse_paged_decode`    online-softmax attention over
                              [sinks | selected blocks | suffix | remainder slot]
                              with per-KV-head block tables, GQA-native.
                              The remainder slot is ONE virtual token per KV head
                              carrying (beta = log estimated unselected mass,
                              v_rem = its mean value) — the (Z,U) correction that
                              recovers the diffuse-tail tasks (cwe/fwe/qa) which
                              hard truncation loses even at the oracle ceiling.

## Layout ("paged-lite") and the mapping into real vLLM

Here K/V are contiguous per layer, `(KV_heads, T, d)`, and block i = rows
[i*B, (i+1)*B); a block table is `(KV_heads, b)` int32 of block ids. In vLLM,
pages are physically scattered and the block table is per-request: the kernels
change ONLY in the page-address computation (`page_ptr = pages[table[j]]`
instead of `base + table[j]*B*d`). Integration points (vLLM >= 0.11, V1 engine):

  * a custom attention backend whose `forward_decode` runs steps 1-4;
  * per-KV-head tables are the Quest-style extension — if the head-shared
    ablation (`dyn-shared`, measured in the harness) holds the ceiling, the
    STANDARD per-request block table suffices and no core vLLM change is needed;
  * stage-2 rescore reads keys only (values are fetched only for winners), so
    the cold tier (CPU/quantized) pays one key-read per candidate block.

## Files

  kernels/sparse_attn.py   the three Triton kernels + fp32 PyTorch references
  test_kernels.py          correctness vs reference + microbench at T = 51,200

Run inside the container:
  scripts/container_exec.sh python vllm/test_kernels.py
