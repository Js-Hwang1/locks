#!/usr/bin/env python3
"""Diagnose the KVzip scorer's multi-chunk failure: needle in a LATER chunk.
Prints per-chunk cache positions (drift?) and whether the needle survives at B=256.
Env: MODEL, KVCOMP_KVZIP_BUDGET (default 256). transformers ~4.57 (kvpress_tf), NO kvpress import."""
import os, sys
import torch

sys.path.insert(0, os.path.join(os.environ["KVCOMP_ROOT"], "src"))
from kvzip.config import KVzipConfig
from kvzip.reference import KVzipScorer
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ["MODEL"]
B = int(os.environ.get("KVCOMP_KVZIP_BUDGET", "256"))
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()

FILLER = "The weather today is mild and the sky is clear. "
NEEDLE = "The special access code for the vault is 48173-QZ."
# ~7000-token context (3-4 chunks of 2048); needle at ~70% => a LATER chunk.
context = (FILLER * 450) + " " + NEEDLE + " " + (FILLER * 190)
input_ids = tok.apply_chat_template([{"role": "user", "content": context}],
                                    add_generation_prompt=True, tokenize=True, return_tensors="pt")
L = input_ids.shape[1]
needle_ids = tok.encode("48173-QZ", add_special_tokens=False)
flat = input_ids[0].tolist()
npos = []
for i in range(len(flat) - len(needle_ids) + 1):
    if flat[i:i + len(needle_ids)] == needle_ids:
        npos = list(range(i, i + len(needle_ids))); break
print(f"[diag] L={L} (chunks~{(L//2048)+1}) needle at pos={npos} ({100*npos[0]/L:.0f}% through) B={B}", flush=True)

cfg = KVzipConfig(budget=B, n_sink=4)
scorer = KVzipScorer(model, cfg)
scorer._dbg = True                                  # print per-chunk cache positions
kept = scorer.kept_indices(input_ids)               # {layer: (nKV, B)}

nL = len(kept); nKV = len(kept[0])
nset = set(npos)
units = hit = 0
for l in range(nL):
    for kvh in range(nKV):
        units += 1
        if nset & set(kept[l][kvh].tolist()):
            hit += 1
sv = scorer.score_val[:, 0]                          # (nL, nKV, L)
needle_sc = sv[..., npos].mean().item()
# scores of the LAST 200 context positions (recency region)
recent_sc = sv[..., L - 205:L - 5].mean().item()
# scores of a mid filler region NOT the needle
mid = [p for p in range(cfg.n_sink + 5, L - 5) if p not in nset]
early_sc = sv[..., mid[:200]].mean().item()
print(f"[diag] needle retained in {hit}/{units} = {hit/units:.3f} of (layer,kv) units")
print(f"[diag] mean score  needle={needle_sc:.4f}  recent200={recent_sc:.4f}  early200={early_sc:.4f}")
print(f"[diag] needle/recent ratio = {needle_sc/max(recent_sc,1e-9):.2f} "
      f"(want >>1; <1 == recency bias missing the needle)")
