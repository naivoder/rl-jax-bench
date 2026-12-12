"""Results table: Tables II-IV of the paper against the runs in --dir (default results).

Reads qlearn_<mode>_<channels>ch.json (scripts/repro.py) and fixed_baseline.json
(scripts/fixed_baseline.py). Verdict on the relative difference: <= 1 % MATCH, <= 5 % CLOSE, else DIVERGENT.
Writes <dir>/table.md and prints it.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from rl_jax_bench import stats  # noqa: E402

SIGMAS = ["0", "1e-4", "1e-3"]


def verdict(ours, paper):
    rel = abs(ours - paper) / paper
    return "MATCH" if rel <= 0.01 else "CLOSE" if rel <= 0.05 else "DIVERGENT"


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(HERE, "..", "results"))
    args = ap.parse_args()
    paper = json.load(open(os.path.join(HERE, "..", "src", "configs", "paper_numbers.json")))
    fixed = load(f"{args.dir}/fixed_baseline.json")
    rows = ["| Quantity | Paper | This reproduction | Verdict |", "|---|---|---|---|"]
    for name, mode, ch, key in (("Table II, PC, single channel", "pc", 1, "table_ii_pc_single_channel"),
                                ("Table III, PCAM, single channel", "pcam", 1, "table_iii_pcam_single_channel"),
                                ("Table IV, PCAM, two channels", "pcam", 2, "table_iv_pcam_two_channels")):
        run = load(f"{args.dir}/qlearn_{mode}_{ch}ch.json")
        for s in SIGMAS:
            if run is not None:
                tot = run["by_sigma_j2"][str(float(s))]["total_per_seed"]
                m, se = stats.mean_se(tot)
                rows.append(f"| {name}, Q-learning, sigma_J^2 = {s} | {paper[key]['rl'][s]:.2f} | "
                            f"{m:.0f} ± {se:.0f} (n = {len(tot)}) | {verdict(m, paper[key]['rl'][s])} |")
            if fixed is not None:
                f = [r for r in fixed["rows"] if r["mode"] == mode and r["channels"] == ch and r["sigma_j2"] == float(s)][0]
                if "exact" in f:
                    ours, txt = f["exact"], f"{f['exact']:.2f} (exact)"
                else:
                    ours, txt = f["sampled"], f"{f['sampled']:.0f} ± {f['sampled_se']:.0f} (sampled)"
                rows.append(f"| {name}, fixed baseline, sigma_J^2 = {s} | {paper[key]['fixed'][s]:.2f} | {txt} | "
                            f"{verdict(ours, paper[key]['fixed'][s])} |")
    if fixed is not None and fixed.get("period_sweep"):
        rows += ["", "Fixed baseline, two channels, PCAM, sigma_J^2 = 0, by channel-change period (paper: "
                 f"{paper['table_iv_pcam_two_channels']['fixed']['0']:.2f}):", "",
                 "| Period (slots) | Best modulation | Total (sampled) |", "|---|---|---|"]
        rows += [f"| {r['period']} | {r['mod']:.0f} | {r['sampled']:.0f} ± {r['sampled_se']:.0f} |"
                 for r in fixed["period_sweep"]]
    out = "\n".join(rows)
    open(f"{args.dir}/table.md", "w").write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
