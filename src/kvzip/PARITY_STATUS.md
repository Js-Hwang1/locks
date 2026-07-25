# src/kvzip scorer — parity status (updated 2026-07-22)

## Verdict: parity vs kvpress is EXACT, SINGLE-CHUNK **and MULTI-CHUNK**.
## Multi-chunk closed 2026-07-22: corr = 1.00000, max|d| = 0.0000.

### What is established
`scratch_kvzip_fix/compare_direct.py` runs OUR `KVzipScorer` and kvpress's
`KVzipPress` over the same 709-token context and compares `score_val` directly.
Result (`scratch_kvzip_fix/t_compare2.log`):

    corr=1.0000
    L0  kv0: mine needle-span=[0.002,0.002,0.001,0.002]  ref = same
             mine top6=[3,1,0,2,708,706]                 ref = same
    L15 kv0: mine needle-span=[0.233,0.338,0.848,0.289]  ref = same
             mine top6=[3,1,0,2,363,366]                 ref = same
    L31 kv0: mine needle-span=[0.008,0.015,0.013,0.010]  ref = same
             mine top6=[3,1,0,2,708,705]                 ref = same

Identical values AND identical rankings at three layers. The scoring math is
byte-faithful to kvpress: `get_prerope_query_states` layout, RoPE application,
`sink = min(n_sink, start_idx)`, `Ksub = cat([keys[:,:,:sink], keys[:,:,s0:s1],
keys[:,:,-q:]])`, `matmul(Q,Ksub)/sqrt(d)`, causal mask on the trailing q x q
block, `softmax(-1)`, slice `[..., sink:sink+ctx_len]`, `amax(dim=(-3,-2))`.

### What the OLD version of this file said, and why it was wrong
It reported "corr~0.01, mine 12x smaller, over-scoring recent positions" and
called it an open runtime-state divergence. That was `t_compare.log`
(corr=0.0413), taken BEFORE kvpress was driven through a proper pipeline-style
prefill. `t_compare2.log`, from the same day with the corrected kvpress driver,
is the 1.0000 run above. The failure was in the COMPARISON HARNESS, not in the
scorer. This file asserted the opposite for four days.

### Multi-chunk: CLOSED 2026-07-22
`scratch_kvzip_fix/compare_full.py --stage {ours,ref,cmp} --length 8192` on the
real ns3 record (L > chunk_size 2048, i.e. 4 reconstruction chunks, so the
per-chunk `(s0,s1)` window, the position drift across chunks, and the
`set_kv(keys[:, :, :ctx_len], ...)` slice-back are all exercised):

    [MULTI-CHUNK scorer parity] corr(mine,kvpress)=1.00000  max|d|=0.0000
    [GLOBAL cr0.9 (kvpress) on OUR scores]     units_full_span=1%  units_any=33%
    [GLOBAL cr0.9 on KVPRESS scores]           units_full_span=1%  units_any=33%

The last two lines are an independent check: run the SAME global-top-k eviction
on our scores and on kvpress's and the retained sets behave identically.

Two things had blocked this for four days, and BOTH earlier diagnoses were wrong.
  * "It needs a bigger GPU." It OOM'd on a 96GB b40x4 and then again on a 140GB
    H200, consuming 138 GiB at L=8192 for an 8B model. The real cause: the
    harness never wrapped the kvpress pass in `torch.no_grad()`. `model.eval()`
    disables dropout, not autograd, and `KVzipPress` does its real work on
    context-manager EXIT (`_perform_kvzip_compression` re-runs the model once per
    reconstruction chunk), so every chunk pass retained activations for all 32
    layers. kvpress's own pipeline wraps its prefill in no_grad; ours did not.
  * "Run the two scorers on two GPUs." Unnecessary once no_grad is in place, but
    they are now staged into separate processes anyway (`--stage`), which halves
    peak memory and makes each side re-runnable on its own.

### What is still OPEN
1. **kvpress is not the official implementation.** Parity here is against
   NVIDIA/kvpress `presses/kvzip_press.py`, which itself deviates from
   snu-mllab/KVzip in three named ways: `n_sink = 4` (official uses the WHOLE
   system prompt as the sink and never force-scores it), `chunk_size = 2048`
   (official: 2000), and a `kvzip_plus_normalization` flag that does not exist
   upstream. Our port inherits all three. See the audit report, 2026-07-22.
