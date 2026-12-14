"""Table II report from the run folders: python scripts/report.py [--dir results] [--out results/table2.md]

Reads <dir>/table2_1000/*/table2.json (1000 trials, 10 blocks) and <dir>/table2_100/*/table2.json (step-size grids).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_jax_bench.stats import mean_se  # noqa: E402

PAPER = {  # Table II, pulses to consistently hold 3 dB SINR ("blank": the cell is empty in the paper)
    ("exp3", "stat"): "9e3", ("ame", "stat"): "1.5e3", ("ome", "stat"): "8",
    ("ome", "smsp"): "1.2e3", ("ome", "snj"): "2.2e3",
    ("exp3", "smsp"): "blank", ("exp3", "snj"): "blank", ("ame", "smsp"): "blank", ("ame", "snj"): "blank",
}
NAME = {"exp3": "OMD-IWE (Exp3)", "ame": "OMD-AME", "ome": "OMD-OME"}
JAM = {"stat": "stationary", "smsp": "SMSP (deterministic)", "snj": "SNJ (stochastic)"}
HIST = {("ab", 0): "no history", ("a", 1): "own previous pulse", ("ab", 2): "2 (pulse, jam) pairs",
        ("ab", 1): "1 (pulse, jam) pair", ("a", 2): "own 2 previous pulses"}


def load(d):
    out = []
    for f in sorted(glob.glob(os.path.join(d, "*", "table2.json"))):
        j = json.load(open(f))
        for r in j["res"].values():
            out.append(dict(algo=j["args"]["algo"], mode=j["args"]["mode"], N=j["args"]["N"],
                            trials=j["args"]["trials"], **r))
    return out


def fmt(n):
    return "not reached" if n is None else str(n)


def hist_name(r):
    if r["algo"] != "ome":
        return "-"
    return HIST.get((r["mode"], r["k"]), f"{r['mode']} k={r['k']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    L = []
    big = load(os.path.join(a.dir, "table2_1000"))
    if big:
        L += ["## Table II at the paper's trial count (1000 trials, 10000 pulses)", "",
              "n3 = pulses until the trial-averaged SINR holds 3 dB (trailing 10-pulse mean, to the end of the run). "
              "Blocks: the 1000 trials split into 10 groups of 100; mean and standard error over the groups that hold 3 dB.", "",
              "| Learner | Jammer | History | eta | Paper | n3, 1000 trials | n3 per block of 100 (mean +- SE, blocks holding) |",
              "|---|---|---|---|---|---|---|"]
        for r in sorted(big, key=lambda r: (r["kind"] != "stat", ["stat", "smsp", "snj"].index(r["kind"]),
                                            ["exp3", "ame", "ome"].index(r["algo"]), r["mode"] == "ab", r["eta"])):
            b = [x for x in r["n3_blocks"] if x is not None]
            if len(b) > 1:
                m, se = mean_se(b)
                blk = f"{m:.0f} +- {se:.0f} ({len(b)}/{len(r['n3_blocks'])})"
            else:
                blk = f"{len(b)}/{len(r['n3_blocks'])} blocks hold 3 dB"
            L.append(f"| {NAME[r['algo']]} | {JAM[r['kind']]} | {hist_name(r)} | {r['eta']:g} | "
                     f"{PAPER.get((r['algo'], r['kind']), '-')} | {fmt(r['n3'])} | {blk} |")
        L.append("")
    grid = load(os.path.join(a.dir, "table2_100"))
    if grid:
        L += ["## Step-size and history grids (100 trials, 10000 pulses)", "",
              "Pulses to hold 3 dB at each step size eta (\"-\": not reached within 10000 pulses).", "",
              "| Learner | History | Jammer | Paper | n3 by eta |", "|---|---|---|---|---|"]
        keys = []
        for r in grid:
            kk = (r["algo"], hist_name(r), r["kind"])
            if kk not in keys:
                keys.append(kk)
        order = {"exp3": 0, "ame": 1, "ome": 2}
        for kk in sorted(keys, key=lambda x: (order[x[0]], x[2] != "stat", x[1], ["stat", "smsp", "snj"].index(x[2]))):
            rs = sorted([r for r in grid if (r["algo"], hist_name(r), r["kind"]) == kk], key=lambda r: r["eta"])
            cells = "; ".join(f"{r['eta']:g}: {'-' if r['n3'] is None else r['n3']}" for r in rs)
            L.append(f"| {NAME[kk[0]]} | {kk[1]} | {JAM[kk[2]]} | {PAPER.get((kk[0], kk[2]), '')} | {cells} |")
        L.append("")
    txt = "\n".join(L)
    print(txt)
    if a.out:
        open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
