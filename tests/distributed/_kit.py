"""Self-contained kit for the LOCKS multi-GPU (tensor-parallel) correctness gate.

This module is SELF-CONTAINED: it does NOT import the sibling ``tests/_kit.py``
(the single-GPU kernel kit). It is always loaded under a UNIQUE module name via
:func:`importlib` (see ``conftest.py`` / ``test_tp_fast.py``) so the shared file
basename ``_kit.py`` never collides with the sibling in ``sys.modules``.

Two roles:

  * imported by ``conftest.py`` / ``test_tp_fast.py`` -> orchestration + pure
    assertion helpers (log parsing, token-dump comparison). Module-top imports
    are deliberately lightweight (no torch / vllm) so this loads instantly on the
    host, outside a GPU.

  * run as a SCRIPT -- one fresh process per vLLM config, so vLLM initialises
    cleanly and each tensor-parallel config is fully isolated::

        python _kit.py build-prompts --out prompts.json --length 8192 ...
        python _kit.py run --tp 2 --mode dense --mns 1 --use-cuda 1 \
                           --prompt-file prompts.json --out dump.json

Under TP, each worker holds only its shard of the KV heads, so the per-worker r8
selector mirror is ``1/TP`` the single-GPU size and the split model frees GPU
memory; the ``num_gpu_blocks_override`` cap from ``scratch_r8g/run_r8.py`` is kept
(bounds the eigh build transient) but can be relaxed relative to single-GPU.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

# tests/distributed/_kit.py -> parents[2] == repo root.
REPO = Path(__file__).resolve().parents[2]
KIT_PATH = str(Path(__file__).resolve())

# meta-llama/Llama-3.1-8B-Instruct: 32 q-heads, n_kv=8 -> TP up to 8 divides
# n_kv=8 cleanly (TP=2 -> 4 kv/worker, TP=4 -> 2 kv, TP=8 -> 1 kv).
GLOBAL_N_KV = 8


# ==========================================================================
#  Plugin install (writes the locks dist-info so the entry point loads).
#  Copied verbatim in spirit from scratch_r8g/run_r8.py so the two agree.
# ==========================================================================
def install_locks_plugin() -> None:
    import shutil

    site = Path(os.environ.get("KVCOMP_VLLM_SITE", "/tmp/kvcomp_vllm24"))
    shutil.rmtree(site / "dynkv_plugin-0.1.dist-info", ignore_errors=True)
    di = site / "locks-0.1.dist-info"
    di.mkdir(parents=True, exist_ok=True)
    (di / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: locks\nVersion: 0.1\n")
    (di / "entry_points.txt").write_text(
        "[vllm.general_plugins]\nlocks = locks.backend.register:register\n")
    (di / "RECORD").write_text("")
    stub = site / "flash_attn"
    stub.mkdir(exist_ok=True)
    (stub / "__init__.py").write_text(
        'raise ModuleNotFoundError("flash_attn stubbed out (locks)")\n')


# ==========================================================================
#  build-prompts : construct the SHARED RULER prompt token ids ONCE (CPU only).
#  Every config in a session reads this same file, so all compared configs use
#  byte-identical inputs (a hard CLAUDE rule).
# ==========================================================================
def _build_prompts(*, length, nreq, gen, subsets, model, hf_id):
    import yaml
    from transformers import AutoTokenizer

    from kvcomp.benchmarks import ruler
    from kvcomp.prompting import build_prompt_texts

    cfg = yaml.safe_load(
        (REPO / "configs" / "models" / f"{model}.yaml").read_text())
    thinking = bool(cfg.get("enable_thinking", False))
    tok = AutoTokenizer.from_pretrained(hf_id)

    subs = [s for s in subsets.split(",") if s]
    per = (nreq + len(subs) - 1) // len(subs)
    records = []
    for t in subs:
        recs = ruler.load(f"{length}:{t}", model=model, fraction=1.0, seed=0)
        records.extend(recs[:per])
    records = records[:nreq]

    token_ids, max_len = [], 0
    for r in records:
        ctx_text, q_text = build_prompt_texts(
            tok, r["context"], r["question"], r.get("answer_prefix", ""),
            thinking)
        q_ids = tok.encode(q_text, add_special_tokens=False)
        ctx_ids = tok.encode(ctx_text, add_special_tokens=False)
        ids = (ctx_ids + q_ids)[: length - gen - 8]
        token_ids.append(ids)
        max_len = max(max_len, len(ids) + gen + 8)
    return {
        "token_ids": token_ids,
        "max_len": int(max_len),
        "meta": {"length": length, "nreq": len(token_ids), "gen": gen,
                 "subsets": subsets, "prompt_lens": [len(x) for x in token_ids]},
    }


def build_prompts_main(args) -> None:
    data = _build_prompts(length=args.length, nreq=args.nreq, gen=args.gen,
                          subsets=args.subsets, model=args.model,
                          hf_id=args.hf_id)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(data))
    print(f"[tp-kit] built {data['meta']['nreq']} prompts len={args.length} "
          f"gen={args.gen} lens={data['meta']['prompt_lens']} -> {args.out}",
          flush=True)


# ==========================================================================
#  run : one vLLM generation at tensor_parallel_size=<tp>, one MODE, one mns.
#  mode fullkv  -> LOCKS_DISABLE=1 -> stock FlashAttention (the reference line).
#  mode dense   -> LOCKS-fast r8, budget=1.0 -> r8 selects ALL pages (must match
#                  fullkv token-for-token modulo greedy-argmax batch noise).
#  --use-cuda toggles cfg.use_cuda (CUDA Hopper kernels vs Triton reference) at
#  matched config -> the reliable bitwise gate.
# ==========================================================================
def run_main(args) -> None:
    install_locks_plugin()

    if args.mode == "fullkv":
        os.environ["LOCKS_DISABLE"] = "1"
        os.environ.pop("LOCKS_CONFIG", None)
    else:  # dense
        os.environ.pop("LOCKS_DISABLE", None)
        os.environ["LOCKS_CONFIG"] = json.dumps({
            "variant": "fast",
            "budget": 1.0,               # dense: select ALL pages
            "sink_pages": args.sink,
            "window_pages": args.window,
            "use_cuda": bool(args.use_cuda),
        })
    os.environ.pop("LOCKS_FORCE_BRIDGE", None)

    # vllm/integration on the path mirrors run_r8.py (harmless if unused).
    sys.path.insert(0, str(REPO / "vllm" / "integration"))

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    pf = json.loads(Path(args.prompt_file).read_text())
    token_ids = pf["token_ids"]
    prompts = [TokensPrompt(prompt_token_ids=ids) for ids in token_ids]
    max_model_len = min(pf["max_len"], 32768)

    sp = SamplingParams(temperature=0, max_tokens=args.gen, ignore_eos=True)
    llm = LLM(
        model=args.hf_id,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_util,
        max_model_len=max_model_len,
        enforce_eager=args.eager,
        max_num_seqs=args.mns,
        # Reproducibility: prefix caching makes a repeated in-process generate()
        # serve the prefill from cache, a DIFFERENT numerical path than the fresh
        # prefill, which flips near-tie greedy argmaxes (a determinism false
        # negative). Off -> every generate() re-prefills identically -> the
        # repeat=2 determinism check is exact and all runs are reproducible.
        enable_prefix_caching=False,
        # Cap the KV pool so the per-worker r8 mirror + eigh transient fit.
        # fullkv has no r8 state -> let vLLM size the pool.
        num_gpu_blocks_override=(args.gpu_blocks if args.mode != "fullkv"
                                 else None),
    )

    runs = {}
    for r in range(1, args.repeat + 1):
        outs = llm.generate(prompts, [sp] * len(prompts))
        runs[f"run{r}"] = {i: list(o.outputs[0].token_ids)
                           for i, o in enumerate(outs)}

    dump = {
        "meta": {"mode": args.mode, "tp": args.tp, "mns": args.mns,
                 "use_cuda": bool(args.use_cuda), "eager": args.eager,
                 "repeat": args.repeat, "gen": args.gen,
                 "nreq": len(prompts), "gpu_blocks": args.gpu_blocks,
                 "prompt_lens": pf["meta"]["prompt_lens"]},
        "runs": runs,
        # keep a flat "tokens" alias == run1 for convenience.
        "tokens": runs["run1"],
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(dump))
    print(f"[tp-kit] DONE mode={args.mode} tp={args.tp} mns={args.mns} "
          f"use_cuda={bool(args.use_cuda)} repeat={args.repeat} "
          f"nreq={len(prompts)} -> {args.out}", flush=True)


# ==========================================================================
#  Orchestration helpers (imported by conftest / tests).
#  Each vLLM config is a SEPARATE subprocess (one fresh vLLM init per config).
# ==========================================================================
def build_prompts(prompt_file, *, length=8192, nreq=8, gen=24,
                  subsets="niah_multikey_2,niah_multikey_3,vt,qa_1",
                  model="llama3.1-8B",
                  hf_id="meta-llama/Llama-3.1-8B-Instruct",
                  force=False):
    """Build the shared prompt file once (subprocess; CPU only). Idempotent."""
    prompt_file = Path(prompt_file)
    if prompt_file.exists() and prompt_file.stat().st_size > 0 and not force:
        return prompt_file
    prompt_file.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, KIT_PATH, "build-prompts",
           "--out", str(prompt_file), "--length", str(length),
           "--nreq", str(nreq), "--gen", str(gen), "--subsets", subsets,
           "--model", model, "--hf-id", hf_id]
    log = prompt_file.with_suffix(".build.log")
    with open(log, "w") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                            env=os.environ.copy()).returncode
    if rc != 0 or not prompt_file.exists():
        raise RuntimeError(
            f"build-prompts failed (rc={rc}); see {log}\n"
            + _tail(log, 40))
    return prompt_file


class Artifact:
    """A completed run: the token dump + the captured (multi-worker) log."""

    def __init__(self, dump_path, log_path):
        self.dump_path = Path(dump_path)
        self.log_path = Path(log_path)
        self.dump = json.loads(self.dump_path.read_text())
        self.logtext = self.log_path.read_text(errors="replace")

    def tokens(self, run="run1"):
        # keys are stringified ints in JSON -> normalise to int-indexed dict.
        return {int(k): v for k, v in self.dump["runs"][run].items()}

    @property
    def meta(self):
        return self.dump["meta"]


def run_config(*, tp, mode, mns, use_cuda=True, repeat=1, prompt_file,
               results_dir, gen=24, gpu_blocks=6000, gpu_util=0.55,
               eager=False, sink=1, window=1, force=False,
               hf_id="meta-llama/Llama-3.1-8B-Instruct"):
    """Run ONE config as an isolated subprocess; return an :class:`Artifact`.

    Idempotent: an existing, well-formed dump is reused (fast re-asserts).
    The subprocess' combined stdout+stderr -> ``<key>.log``; because the vLLM
    TP workers inherit the parent stdout fd, EVERY worker's ``[locks] ...`` line
    (prefixed ``(Worker_TP<rank> pid=...)``) lands in that log -- which is how the
    worker-coverage assertion sees all ranks."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    key = _key(mode, mns, use_cuda, repeat)
    dump_path = results_dir / f"{key}.json"
    log_path = results_dir / f"{key}.log"

    if not (dump_path.exists() and dump_path.stat().st_size > 0 and not force):
        cmd = [sys.executable, KIT_PATH, "run",
               "--tp", str(tp), "--mode", mode, "--mns", str(mns),
               "--use-cuda", "1" if use_cuda else "0",
               "--repeat", str(repeat), "--gen", str(gen),
               "--gpu-blocks", str(gpu_blocks), "--gpu-util", str(gpu_util),
               "--sink", str(sink), "--window", str(window),
               "--prompt-file", str(prompt_file), "--out", str(dump_path),
               "--hf-id", hf_id]
        if eager:
            cmd.append("--eager")
        with open(log_path, "w") as fh:
            fh.write("# CMD: " + " ".join(cmd) + "\n")
            fh.flush()
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                env=os.environ.copy()).returncode
        if rc != 0 or not dump_path.exists():
            raise RuntimeError(
                f"run_config({key}) failed (rc={rc}); see {log_path}\n"
                + _tail(log_path, 60))
    return Artifact(dump_path, log_path)


def _key(mode, mns, use_cuda, repeat):
    if mode == "fullkv":
        return f"fullkv_mns{mns}"
    be = "cuda" if use_cuda else "triton"
    rp = f"_x{repeat}" if repeat > 1 else ""
    return f"dense_{be}_mns{mns}{rp}"


def _tail(path, n):
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except Exception:
        return ""
    return "\n".join(lines[-n:])


# ==========================================================================
#  Pure comparison / parsing helpers (no GPU).
# ==========================================================================
def first_divergence(a, b):
    """Index of the first differing token, or None if one is a prefix of the
    other AND they are equal-length (exact). Returns the position where they
    differ; if lengths differ within the common prefix-equal region, returns the
    shorter length."""
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    if len(a) != len(b):
        return n
    return None


def compare_tokens(toks_a, toks_b):
    """Compare two {req -> [tokens]} dicts over the shared request ids.

    Returns (n_exact, n_total, mismatches) where mismatches is a list of
    (req_id, first_divergence_index)."""
    reqs = sorted(set(toks_a) & set(toks_b))
    n_exact = 0
    mismatches = []
    for q in reqs:
        d = first_divergence(toks_a[q], toks_b[q])
        if d is None:
            n_exact += 1
        else:
            mismatches.append((q, d))
    return n_exact, len(reqs), mismatches


_RANK_ACTIVE = re.compile(r"Worker_TP(\d+).*?\[locks\] fast decode path ACTIVE")
_PID_ACTIVE = re.compile(r"pid=(\d+)\)[^\n]*\[locks\] fast decode path ACTIVE")
_R8_NKV = re.compile(r"R8State ALLOCATED[^\n]*?n_kv=(\d+)")
_R8_RANK_NKV = re.compile(r"Worker_TP(\d+)[^\n]*R8State ALLOCATED[^\n]*?n_kv=(\d+)")


def active_ranks(logtext):
    """Set of TP ranks whose worker printed '[locks] fast decode path ACTIVE'.

    Prefers the vLLM per-worker log prefix ``(Worker_TP<rank> ...)``; falls back
    to distinct PIDs if the prefix is absent."""
    ranks = {int(m) for m in _RANK_ACTIVE.findall(logtext)}
    if ranks:
        return ranks
    # fallback: distinct pids that ran the fast path (rank unknown -> synthesise)
    pids = sorted({int(p) for p in _PID_ACTIVE.findall(logtext)})
    return set(range(len(pids)))


def active_count(logtext):
    """Raw count of '[locks] fast decode path ACTIVE' emissions (one/worker)."""
    return logtext.count("[locks] fast decode path ACTIVE")


def r8_nkv_by_rank(logtext):
    """{tp_rank -> n_kv} parsed from the per-worker 'R8State ALLOCATED' lines."""
    out = {int(r): int(n) for r, n in _R8_RANK_NKV.findall(logtext)}
    if out:
        return out
    # fallback: no rank prefix -> index the plain n_kv occurrences in order.
    return {i: int(n) for i, n in enumerate(_R8_NKV.findall(logtext))}


def marker_ranks(logtext, marker):
    """Set of TP ranks whose worker log line contains ``marker`` (e.g. the CUDA
    'ACTIVE' announcements). Used to assert a kernel backend engaged in ALL TP
    ranks, not just rank 0."""
    pat = re.compile(r"Worker_TP(\d+)[^\n]*" + re.escape(marker))
    return {int(m) for m in pat.findall(logtext)}


def selection_backend(logtext):
    """'cuda' if the CUDA selection kernels announced ACTIVE, else 'triton'
    (covers both the use_cuda=False path and a CUDA build-failure fallback)."""
    if "[locks] selection kernels: CUDA" in logtext:
        return "cuda"
    return "triton"


def decode_backend(logtext):
    if "[locks] decode kernel: CUDA" in logtext:
        return "cuda"
    return "triton"


def registered_count(logtext):
    """How many processes ran register() (main + EngineCore + every worker)."""
    return logtext.count("[locks] registered (patched CudaPlatform")


# ==========================================================================
#  Script entry point.
# ==========================================================================
def _main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="_kit.py")
    sub = ap.add_subparsers(dest="cmd", required=True)

    bp = sub.add_parser("build-prompts")
    bp.add_argument("--out", required=True)
    bp.add_argument("--length", type=int, default=8192)
    bp.add_argument("--nreq", type=int, default=8)
    bp.add_argument("--gen", type=int, default=24)
    bp.add_argument("--subsets",
                    default="niah_multikey_2,niah_multikey_3,vt,qa_1")
    bp.add_argument("--model", default="llama3.1-8B")
    bp.add_argument("--hf-id", default="meta-llama/Llama-3.1-8B-Instruct")

    rn = sub.add_parser("run")
    rn.add_argument("--tp", type=int, required=True)
    rn.add_argument("--mode", required=True, choices=("fullkv", "dense"))
    rn.add_argument("--mns", type=int, default=1)
    rn.add_argument("--use-cuda", type=int, default=1)
    rn.add_argument("--repeat", type=int, default=1)
    rn.add_argument("--gen", type=int, default=24)
    rn.add_argument("--sink", type=int, default=1)
    rn.add_argument("--window", type=int, default=1)
    rn.add_argument("--gpu-blocks", type=int, default=6000)
    rn.add_argument("--gpu-util", type=float, default=0.55)
    rn.add_argument("--eager", action="store_true")
    rn.add_argument("--prompt-file", required=True)
    rn.add_argument("--out", required=True)
    rn.add_argument("--hf-id", default="meta-llama/Llama-3.1-8B-Instruct")

    args = ap.parse_args(argv)
    if args.cmd == "build-prompts":
        build_prompts_main(args)
    elif args.cmd == "run":
        run_main(args)


if __name__ == "__main__":
    _main()
