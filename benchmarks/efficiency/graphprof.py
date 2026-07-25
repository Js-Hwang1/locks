#!/usr/bin/env python3
"""TRUE-exposure profile: nsys with --cuda-graph-trace=graph (whole-graph
spans, NO node serialization).  Complements profiler.py (whose node trace
serializes graph execution: per-kernel durations valid, concurrency and
exposure conclusions NOT -- the sec-21b/K8b trap).

Per (arm, ctx): one bare engine run with the cudaProfilerApi fence around
--steps steady decode steps, then a sqlite pass that reports, per step:
  prologue span   (plain kernel launches between graph execs)
  graph span      (the captured decode graph, one exec per step)
  host gap        (idle between the previous graph end and the next start)
so the step decomposes as wall = graph + exposed-prologue + host-gap, all
REAL (concurrent streams overlap naturally in this trace mode).

    python benchmarks/efficiency/graphprof.py --arm locks-mem --ctx 16k --gpu 0
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import statistics as st
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e2e import ROOT, MODEL_DEFAULT, parse_ctx, arm_setup, run_in_container  # noqa: E402


def analyze(sq: str, tag: str) -> None:
    db = sqlite3.connect(sq)
    cur = db.cursor()
    tables = {r[0] for r in cur.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    # graph execs: CUPTI_ACTIVITY_KIND_GRAPH_TRACE (one row per exec);
    # plain kernels: CUPTI_ACTIVITY_KIND_KERNEL
    spans = []          # (start, end, kind)  kind: 'graph' | kernel name
    if "CUPTI_ACTIVITY_KIND_GRAPH_TRACE" in tables:
        for s0, s1 in cur.execute(
                "SELECT start, end FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE "
                "ORDER BY start"):
            spans.append((s0, s1, "graph"))
    q = """SELECT k.start, k.end, s.value
           FROM CUPTI_ACTIVITY_KIND_KERNEL k
           JOIN StringIds s ON k.demangledName = s.id ORDER BY k.start"""
    for r in cur.execute(q):
        spans.append((r[0], r[1], r[2]))
    spans.sort()
    if not spans:
        print(f"[{tag}] no rows; tables: {sorted(tables)}")
        return
    # step windows: split at each graph span
    graphs = [s for s in spans if s[2] == "graph"]
    plains = [s for s in spans if s[2] != "graph"]
    if len(graphs) < 4:
        print(f"[{tag}] {len(graphs)} graph spans, {len(plains)} plain "
              f"kernels -- graph grouping failed? first names: "
              f"{[p[2][:40] for p in plains[:5]]}")
        return
    gdur = [(g[1] - g[0]) / 1e3 for g in graphs]
    steps = []
    for i in range(1, len(graphs)):
        prev_end = graphs[i - 1][1]
        start = graphs[i][0]
        inter = [p for p in plains if prev_end <= p[0] < start]
        # exposed prologue = union of plain-kernel busy inside the window
        ivs = sorted((p[0], p[1]) for p in inter)
        busy = 0
        ce = None
        for a, b in ivs:
            if ce is None or a > ce:
                busy += b - a
                ce = b
            elif b > ce:
                busy += b - ce
                ce = b
        wall = start - prev_end
        steps.append((wall / 1e3, busy / 1e3, (wall - busy) / 1e3,
                      len(inter)))
    n = len(steps)
    med = lambda xs: st.median(xs)
    print(f"[{tag}] graph execs {len(graphs)}  med graph {med(gdur):8.1f}us"
          f" | inter-graph wall {med([s[0] for s in steps]):8.1f}us"
          f" (prologue busy {med([s[1] for s in steps]):7.1f}, idle "
          f"{med([s[2] for s in steps]):7.1f}, {med([s[3] for s in steps]):.0f} kernels)"
          f" | step total {med(gdur) + med([s[0] for s in steps]):8.1f}us")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--ctx", default="16k")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--out", default="results/nsys_graphtrace")
    ap.add_argument("--env", action="append", default=[], metavar="K=V")
    ap.add_argument("--analyze-only", default="")
    a = ap.parse_args()
    if a.analyze_only:
        analyze(a.analyze_only, "reanalyze")
        return
    ndir = os.path.join(ROOT, a.out)
    os.makedirs(os.path.join(ndir, "logs"), exist_ok=True)
    for C in parse_ctx(a.ctx):
        be, fav, env, util = arm_setup(a.arm, C, 8, 1, "gt", a.gpu)
        env |= dict(kv.split("=", 1) for kv in a.env)
        tag = f"gt_{a.arm}_ctx{C}"
        base = os.path.join(ndir, tag)
        inner = ["python", "benchmarks/efficiency/profiler.py", "--inner",
                 "--arm", a.arm, "--model", MODEL_DEFAULT, "--backend", be,
                 "--fa-version", str(fav), "--ctx", str(C), "--batch", "1",
                 "--tp", "1", "--steps", str(a.steps), "--gpu-util", str(util)]
        argv = ["nsys", "profile", "--force-overwrite=true",
                "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                "--trace=cuda", "--cuda-graph-trace=graph",
                "--sample=none", "--cpuctxsw=none", "-o", base] + inner
        log = os.path.join(ndir, "logs", f"{tag}.log")
        print(f"=== graphprof {tag} ===", flush=True)
        rc = run_in_container(argv, env, a.gpu, log, 2400, None, bare=True)
        txt = open(log, errors="replace").read()
        if rc != 0 or "PROFILE_OK" not in txt:
            print(f"  FAIL rc={rc}; log tail:")
            print("".join(txt.splitlines(keepends=True)[-5:]))
            continue
        rc = run_in_container(["nsys", "export", "--type", "sqlite",
                               "--force-overwrite=true",
                               "-o", base + ".sqlite", base + ".nsys-rep"],
                              {}, a.gpu, log + ".exp", 900, bare=True)
        if rc != 0:
            print(f"  export FAIL rc={rc}")
            continue
        analyze(base + ".sqlite", tag)


if __name__ == "__main__":
    main()
