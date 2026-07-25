#!/usr/bin/env python3
"""Decisive: build the scorer input EXACTLY as run_kvzip_ruler.py does (build_prompt_texts
context portion, NOT apply_chat_template), score real ns3/mk3, check answer retention.
High retention => scorer/input fine => bug is the DECODE. Low => the bespoke score input."""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.environ["KVCOMP_ROOT"], "src"))
from kvzip.config import KVzipConfig
from kvzip.reference import KVzipScorer
from kvcomp.benchmarks import ruler
from kvcomp.prompting import build_prompt_texts
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = os.environ["MODEL"]; B = int(os.environ.get("KVCOMP_KVZIP_BUDGET", "2048"))
CAP = 40960; MAX_CTX = 31000
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                                             attn_implementation="sdpa").to("cuda").eval()
scorer = KVzipScorer(model, KVzipConfig(budget=B, n_sink=4))

for task in ["niah_single_1", "niah_single_3", "niah_multikey_3"]:
    r = ruler.load(f"16384:{task}", model="llama3.1-8B", fraction=0.02, seed=0)[0]
    ctx_text, q_text = build_prompt_texts(tok, r["context"], r["question"], r.get("answer_prefix", ""), False)
    q_ids = tok.encode(q_text, add_special_tokens=False)
    fit = min(MAX_CTX, CAP - len(q_ids) - int(r["max_new_tokens"]) - 8)
    ctx_ids = tok.encode(ctx_text, add_special_tokens=False)[:fit]     # EXACT bespoke ctx_ids
    ans = r["answer"] if isinstance(r["answer"], str) else str(r["answer"][0])
    atoks = tok.encode(ans.split(",")[0].strip(), add_special_tokens=False)
    apos = [i for i in range(len(ctx_ids) - len(atoks) + 1) if ctx_ids[i:i + len(atoks)] == atoks]
    kept = scorer.kept_indices(torch.tensor([ctx_ids], device="cuda"))
    nL = len(kept); nKV = len(kept[0])
    if not apos:
        print(f"{task}: answer '{ans[:24]}' NOT in bespoke ctx_ids (len={len(ctx_ids)}) -> TRUNCATED"); continue
    aset = set(range(apos[0], apos[0] + len(atoks)))
    hit = sum(1 for l in range(nL) for kvh in range(nKV) if aset & set(kept[l][kvh].tolist()))
    print(f"{task}: ans at pos {apos[0]}/{len(ctx_ids)} -> kept {hit}/{nL*nKV}={hit/(nL*nKV):.2f} (B={B})", flush=True)
