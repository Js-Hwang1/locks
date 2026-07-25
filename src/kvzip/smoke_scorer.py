#!/usr/bin/env python3
"""KVzip scorer smoke + integrity check (src/kvzip/reference.py).

Faithfulness is functional: at a TIGHT budget, KVzip's context-reconstruction score
must RETAIN a distinctive needle (it is exactly what the model needs to reproduce the
context) and rank it far above generic filler. We assert:
  (1) runs end-to-end; kept-set shape = (nKV, B) per layer;
  (2) needle tokens are kept in the large majority of (layer, KV-head) units;
  (3) mean needle score >> mean filler score.
Env: MODEL (HF path), KVCOMP_KVZIP_BUDGET. Needs transformers ~4.57 (kvpress_tf).
"""
import os, sys
import torch

sys.path.insert(0, os.path.join(os.environ["KVCOMP_ROOT"], "src"))
from kvzip.config import KVzipConfig
from kvzip.reference import KVzipScorer
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ["MODEL"]
B = int(os.environ.get("KVCOMP_KVZIP_BUDGET", "64"))

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()

NEEDLE = "The special access code for the vault is 48173-QZ."
FILLER = "The weather today is mild and the sky is clear. "
NF = int(os.environ.get("NFILL", "120"))   # NFILL small => single-chunk (<2048), isolates the reset
context = (FILLER * NF) + NEEDLE + " " + (FILLER * NF)
input_ids = tok.apply_chat_template([{"role": "user", "content": context}],
                                    add_generation_prompt=True, tokenize=True,
                                    return_tensors="pt")
L = input_ids.shape[1]
# locate the needle token span (search the '48173' marker)
needle_ids = tok.encode("48173-QZ", add_special_tokens=False)
flat = input_ids[0].tolist()
npos = []
for i in range(len(flat) - len(needle_ids) + 1):
    if flat[i:i + len(needle_ids)] == needle_ids:
        npos = list(range(i, i + len(needle_ids))); break
print(f"[smoke] L={L} budget B={B} needle_tokens={needle_ids} at pos={npos}", flush=True)
assert npos, "needle not found in tokenization"

cfg = KVzipConfig(budget=B, n_sink=4)
scorer = KVzipScorer(model, cfg)
kept = scorer.kept_indices(input_ids)   # {layer: [LongTensor per kv-head]}
nL = len(kept); nKV = len(kept[0])
print(f"[smoke] ran OK. layers={nL} nKV={nKV} kept/unit={kept[0][0].numel()} (want {min(B,L)})")

# (2) needle retention across (layer, kv-head) units
nset = set(npos)
units, hit = 0, 0
for l in range(nL):
    for kvh in range(nKV):
        units += 1
        if nset & set(kept[l][kvh].tolist()):
            hit += 1
ret = hit / units
# (3) needle vs filler mean score
sv = scorer.score_val[:, 0]                            # (nL, nKV, L)
needle_score = sv[..., npos].mean().item()
fill_pos = [p for p in range(cfg.n_sink + 5, L - 5) if p not in nset][:len(npos) * 40]
filler_score = sv[..., fill_pos].mean().item()
print(f"[integrity] needle retained in {hit}/{units} = {ret:.3f} of units")
print(f"[integrity] mean score  needle={needle_score:.4f}  filler={filler_score:.4f}  "
      f"ratio={needle_score/max(filler_score,1e-9):.1f}x")
ok = ret >= 0.8 and needle_score > 2 * filler_score
print(f"[integrity] {'PASS' if ok else 'FAIL'} "
      f"(want needle retained >=0.80 AND needle score > 2x filler)")

# ---- PARITY vs the KVpress reference implementation (same input, same scores) ----
if os.environ.get("PARITY", "0") == "1":
    import kvpress.presses.kvzip_press as kzp
    saved = {}
    _orig = kzp.KVzipPress.compress_post
    def _patched(self, model):
        saved["score"] = self.score_val.detach().float().clone()
        return _orig(self, model)
    kzp.KVzipPress.compress_post = _patched
    press = kzp.KVzipPress(compression_ratio=1.0 - min(B, L) / L, n_sink=cfg.n_sink)
    with press(model):
        model(input_ids=input_ids.to("cuda"), num_logits_to_keep=1)
    ref = saved["score"][:, 0]                         # (nL, nKV, L)  kvpress scores
    mine = scorer.score_val[:, 0].float()
    # compare on the scored (non-sink) context positions
    m = mine[..., cfg.n_sink:]; r = ref[..., cfg.n_sink:]
    maxabs = (m - r).abs().max().item()
    corr = torch.corrcoef(torch.stack([m.flatten(), r.flatten()]))[0, 1].item()
    print(f"[parity] vs KVpress: max|Δscore|={maxabs:.5f}  corr={corr:.6f}  "
          f"{'MATCH' if maxabs < 1e-2 and corr > 0.999 else 'DIVERGE'}")
    # ---- DEBUG: where does each think the important tokens are? (find misalignment)
    for l in (0, 15, 31):
        for kvh in (0, 3):
            mt = mine[l, kvh].topk(6).indices.tolist()
            rt = ref[l, kvh].topk(6).indices.tolist()
            print(f"  L{l} kv{kvh}  mine_top={mt}  kvpress_top={rt}  "
                  f"mine@needle={mine[l,kvh,npos].mean():.3f} ref@needle={ref[l,kvh,npos].mean():.3f}")
    # per-position corr after trying a head-permutation guess (transpose G<->kv?)
    print(f"  shapes mine={tuple(mine.shape)} ref={tuple(ref.shape)}")
    print(f"  overall mine.mean={mine.mean():.4f} ref.mean={ref.mean():.4f} "
          f"mine.nonzero%={(mine>0).float().mean():.3f} ref.nonzero%={(ref>0).float().mean():.3f}")
