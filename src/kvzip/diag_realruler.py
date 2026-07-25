#!/usr/bin/env python3
"""Decisive localization: on REAL RULER records of the failing subsets, does our
scorer KEEP the answer tokens? If yes -> scorer is fine, the custom decode/runner
is the bug. Env: MODEL, KVCOMP_ROOT, KVCOMP_DATA_DIR. transformers 4.57, NO kvpress."""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.environ["KVCOMP_ROOT"], "src"))
from kvzip.config import KVzipConfig
from kvzip.reference import KVzipScorer
from kvcomp.benchmarks import ruler
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ["MODEL"]
B = int(os.environ.get("KVCOMP_KVZIP_BUDGET", "2048"))
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()

cfg = KVzipConfig(budget=B, n_sink=4)
scorer = KVzipScorer(model, cfg)

for task in ["niah_single_1", "niah_single_3", "niah_multikey_3", "niah_multivalue"]:
    recs = ruler.load(f"16384:{task}", model="llama3.1-8B", fraction=0.02, seed=0)
    r = recs[0]
    ans = r["answer"] if isinstance(r["answer"], str) else " ".join(map(str, r["answer"]))
    # build the SAME context the runner prefills (context only, as the scorer sees it)
    ids = tok.apply_chat_template([{"role": "user", "content": r["context"]}],
                                  add_generation_prompt=True, tokenize=True, return_tensors="pt")
    flat = ids[0].tolist()
    # locate answer token spans in the context (RULER needle values live in-context)
    atoks = tok.encode(str(ans).split(",")[0].strip(), add_special_tokens=False)
    apos = [i for i in range(len(flat) - len(atoks) + 1) if flat[i:i + len(atoks)] == atoks]
    kept = scorer.kept_indices(ids)
    nL = len(kept); nKV = len(kept[0])
    if not apos:
        print(f"{task}: answer '{ans[:30]}' NOT found as tokens in context (extraction/format) L={ids.shape[1]}")
        continue
    aset = set(range(apos[0], apos[0] + len(atoks)))
    hit = sum(1 for l in range(nL) for kvh in range(nKV) if aset & set(kept[l][kvh].tolist()))
    print(f"{task}: answer='{ans[:24]}' at ctx-pos {apos[0]} ({100*apos[0]/ids.shape[1]:.0f}%) "
          f"-> kept in {hit}/{nL*nKV} = {hit/(nL*nKV):.2f} of units (B={B})", flush=True)
