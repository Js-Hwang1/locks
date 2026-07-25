#!/usr/bin/env python3
"""benchmarks/kvzip_sweep.py -- PULL-QUEUE driver for the KVzip SCORE phase.

WHY THE SCORE PHASE IS THE ONE THING OUTSIDE benchmarks/run.py. KVzip is
query-agnostic EVICTION: the kept-set is produced by a torch reconstruction pass
(transformers + src/kvzip/reference.py), which is not a vLLM run at all. There is
no engine for run.py to configure and no decode activation for its gate to check,
so routing it through run.py would be ceremony around a pass that has none of the
things run.py exists to guarantee. The DECODE phase is a normal vLLM run and DOES
go through run.py (registry: kvzip is no longer a stub; runner_by_leaf points at
run_kvzip_{ruler,longbench}.py --phase decode), so it gets the same post-run
correctness gate as every other arm. Drive decode with benchmarks/sweep.py.

Scheduling here mirrors sweep.py: one worker per GPU, PULLING the next job the
instant it frees. The previous launcher used a wave barrier (wait for all N, then
start N more), which idles every GPU that finishes early -- rejected.

SCORE is budget-independent: one reconstruction pass per record writes the
kept-set for EVERY budget, so it is paid once for the whole grid. Resumable at
two levels: this driver skips a subset with a .SCORED marker, and the runner
itself skips any record whose kept-set is already on disk.

  python benchmarks/kvzip_sweep.py --gpus h200x8-03:5,h200x8-03:6   # score
  python benchmarks/sweep.py --method kvzip --tag kvzip \
      --max-num-seqs 1 --bench ruler,longbenchv1                    # decode
"""
from __future__ import annotations

import argparse
import glob
import os
import queue
import shlex
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KSDIR = os.path.join(ROOT, "results", "_kvzip_keptsets")
HF_ID = os.path.join(ROOT, "models", "Llama-3.1-8B-Instruct")

RULER_TASKS = ["niah_single_1", "niah_single_2", "niah_single_3",
               "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
               "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe",
               "qa_1", "qa_2"]
LB_SUBSETS = ["narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa",
              "musique", "dureader", "gov_report", "qmsum", "multi_news",
              "trec", "triviaqa", "samsum", "passage_retrieval_en"]

_lock = threading.Lock()


def log(m: str) -> None:
    with _lock:
        print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


# --------------------------------------------------------------------------- #
def _score_dir(kind: str, length, subset: str) -> str:
    return (os.path.join(KSDIR, str(length), subset) if kind == "ruler"
            else os.path.join(KSDIR, "longbench", subset))


def score_done(kind: str, length, subset: str, n_expected: int) -> bool:
    """A per-SUBSET marker written by this driver after the runner returns 0.

    Counting rec<i>.pt files instead would need the record count up front, and
    LongBench subsets differ in size -- a count-based check would call a
    half-scored subset done. The runner is itself per-record resumable, so a
    subset with no marker is simply re-entered and skips what it already has."""
    return os.path.exists(os.path.join(_score_dir(kind, length, subset), ".SCORED"))


def mark_scored(kind: str, length, subset: str) -> None:
    d = _score_dir(kind, length, subset)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, ".SCORED"), "w").close()


def run_job(node: str, gpu: int, job: dict, a) -> tuple[bool, str]:
    runner = ("run_kvzip_ruler.py" if job["kind"] == "ruler"
              else "run_kvzip_longbench.py")
    cmd = ["python3", f"vllm/integration/{runner}", "--phase", a.phase,
           "--subset", job["subset"], "--hf-id", HF_ID, "--ksdir", KSDIR,
           "--fraction", str(job["fraction"]), "--seed", "0"]
    if job["kind"] == "ruler":
        cmd += ["--length", str(job["length"])]
    inner = ("export HOME=/tmp/kvcomp_home KVCOMP_VLLM_SITE=/tmp/kvcomp_vllm24 "
             "XDG_CACHE_HOME=/tmp/kvcomp_cache24 "
             "VLLM_CACHE_ROOT=/tmp/kvcomp_cache24/vllm "
             "TRITON_CACHE_DIR=/tmp/kvcomp_cache24/triton "
             "TRITON_LIBCUDA_PATH=/.singularity.d/libs "
             f"HF_HOME={ROOT}/hf_cache FLASHINFER_DISABLE_VERSION_CHECK=1 "
             "VLLM_LOGGING_LEVEL=WARNING VLLM_ATTENTION_BACKEND=FLASH_ATTN; "
             "mkdir -p /tmp/kvcomp_home /tmp/kvcomp_cache24/triton; "
             'export LD_LIBRARY_PATH=$(ls -d /tmp/kvcomp_vllm24/nvidia/*/lib '
             '2>/dev/null | tr "\\n" ":")${LD_LIBRARY_PATH:-}; '
             f"export PYTHONPATH=/tmp/kvcomp_vllm24:{ROOT}/src:{ROOT}/vllm/integration; "
             + " ".join(shlex.quote(c) for c in cmd))
    remote = (f"cd {shlex.quote(ROOT)} && CUDA_VISIBLE_DEVICES={gpu} "
              f"{ROOT}/scripts/container_exec.sh bash -lc {shlex.quote(inner)}")
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", f"{node}-ib", remote],
                       capture_output=True, text=True)
    os.makedirs(os.path.join(ROOT, ".sweep_logs"), exist_ok=True)
    with open(os.path.join(ROOT, ".sweep_logs", job["name"] + ".log"), "w") as fh:
        fh.write(remote + "\n" + "=" * 70 + "\n" + r.stdout + "\n" + r.stderr)
    return r.returncode == 0, (r.stderr.strip().splitlines() or ["-"])[-1][:120]


def worker(node: str, gpu: int, q: "queue.Queue[dict]", a, st: dict) -> None:
    while True:
        try:
            job = q.get_nowait()
        except queue.Empty:
            return
        try:
            if score_done(job["kind"], job.get("length"), job["subset"],
                          job["n_expected"]):
                with _lock:
                    st["skip"] += 1
                log(f"SKIP  {job['name']}")
                continue
            t0 = time.time()
            ok, tail = run_job(node, gpu, job, a)
            if ok:
                mark_scored(job["kind"], job.get("length"), job["subset"])
            with _lock:
                st["ok" if ok else "fail"] += 1
                n = st["ok"] + st["fail"] + st["skip"]
            log(f"{'OK  ' if ok else 'FAIL'} {job['name']:<32} "
                f"{int(time.time()-t0):>5}s {node}:gpu{gpu}  [{n}/{st['total']}]"
                + ("" if ok else f"  :: {tail}"))
        finally:
            q.task_done()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="score", choices=["score"],
                    help="score only; DECODE goes through benchmarks/run.py "
                         "(via benchmarks/sweep.py --method kvzip)")
    ap.add_argument("--gpus", required=True, help="node:gpu,node:gpu,...")
    ap.add_argument("--bench", default="ruler,longbenchv1")
    ap.add_argument("--lengths", default="16384,32768")
    ap.add_argument("--ruler-fraction", type=float, default=0.1)
    ap.add_argument("--lb-fraction", type=float, default=1.0)
    a = ap.parse_args()

    jobs: list[dict] = []
    if "ruler" in a.bench:
        for L in (int(x) for x in a.lengths.split(",")):
            for t in RULER_TASKS:
                jobs.append(dict(kind="ruler", length=L, subset=t,
                                 fraction=a.ruler_fraction, n_expected=50,
                                 name=f"kvzip-{a.phase}-r{L//1024}K-{t}"))
    if "longbench" in a.bench:
        for s in LB_SUBSETS:
            jobs.append(dict(kind="lb", length=None, subset=s,
                             fraction=a.lb_fraction, n_expected=1,
                             name=f"kvzip-{a.phase}-lb-{s}"))

    gpus = [(g.split(":")[0], int(g.split(":")[1])) for g in a.gpus.split(",") if g]
    log(f"phase={a.phase}  jobs={len(jobs)}  GPUs={len(gpus)} -> {gpus}")
    q: "queue.Queue[dict]" = queue.Queue()
    for j in jobs:
        q.put(j)
    st = {"ok": 0, "fail": 0, "skip": 0, "total": len(jobs)}
    t0 = time.time()
    ths = [threading.Thread(target=worker, args=(n, g, q, a, st), daemon=True)
           for n, g in gpus]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    log(f"DONE phase={a.phase} ok={st['ok']} fail={st['fail']} skip={st['skip']} "
        f"in {(time.time()-t0)/60:.1f} min")
    return 1 if st["fail"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
