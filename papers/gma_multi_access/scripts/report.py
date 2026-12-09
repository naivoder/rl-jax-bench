"""Regenerate the README tables and figures from the evaluation json files.

  python scripts/report.py --eval results --out results
Reads <eval>/fig5.json, fig6.json, fig4.json (from scripts/evaluate.py) and data/paper_figures.json; writes
<out>/tables.md, <out>/fig5.png, <out>/fig6.png.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
from rl_jax_bench import stats  # noqa: E402


def fmt(x):
    m, se = stats.mean_se(x)
    return f"{m:.3f}" if se is None else f"{m:.3f} ± {se:.3f}"


def per_seed_avg(rows, key):
    """Average over tasks, per seed."""
    return np.mean([rows[t][key] for t in rows], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="results")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    paper = json.load(open(os.path.join(ROOT, "data", "paper_figures.json")))
    f5 = json.load(open(os.path.join(args.eval, "fig5.json")))
    R = f5["rows"]
    tasks = paper["fig5_at_slot_2000"]["tasks"]
    lines = []
    ns, nd = f5["seeds"], f5["dlma_runs"]
    lines += ["Average over the six test tasks (Fig. 9, M = 3), GMA mean ± SE over %d training seeds:" % ns, "",
              "| Quantity | Paper | slots 300-2000 | last 500 slots |", "|---|---|---|---|"]
    for lab, row, pk in (("zero-shot (no update)", "gma_zero_shot", "m3_zero_shot"), ("few-shot (Fig. 5 schedule)", "gma_few_shot", "m3_few_shot")):
        lines.append(f"| GMA {lab} | ~{paper['fig9'][pk]:.3f} | {fmt(per_seed_avg(R[row], 'from300'))} | {fmt(per_seed_avg(R[row], 'last500'))} |")
    for lab, row in (("Optimal", "optimal"), ("DLMA from scratch", "dlma")):
        ref = paper["fig9"]["optimal"] if row == "optimal" else float(np.mean(paper["fig5_at_slot_2000"]["dlma"]))
        lines.append(f"| {lab} | ~{ref:.3f} | {np.mean([np.mean(R[row][t]['from300']) for t in tasks]):.3f} | "
                     f"{np.mean([np.mean(R[row][t]['last500']) for t in tasks]):.3f} |")
    lines += ["", "Per task, last 500 slots (the paper's 500-slot average at slot 2000), mean ± SE over seeds / runs:", "",
              "| Task | GMA paper | GMA few-shot | GMA zero-shot | DLMA paper | DLMA (%d runs) | Optimal paper | Optimal |" % nd,
              "|---|---|---|---|---|---|---|---|"]
    P = paper["fig5_at_slot_2000"]
    for i, t in enumerate(tasks):
        lines.append(f"| {t} | ~{P['gma_m3'][i]:.3f} | {fmt(R['gma_few_shot'][t]['last500'])} | {fmt(R['gma_zero_shot'][t]['last500'])} | "
                     f"~{P['dlma'][i]:.2f} | {fmt(R['dlma'][t]['last500'])} | ~{P['optimal'][i]:.3f} | {R['optimal'][t]['last500'][0]:.3f} |")
    if os.path.exists(os.path.join(args.eval, "fig6.json")):
        f6 = json.load(open(os.path.join(args.eval, "fig6.json")))["rows"]
        lines += ["", "Dynamic run (Fig. 6), mean over the last 500 slots of each 2,000-slot segment:", "",
                  "| Segment | Optimal | GMA (16 updates per change) | GMA zero-shot | DLMA |", "|---|---|---|---|---|"]
        for j, name in enumerate(["TDMA(4)", "TDMA(2)+q(0.1)", "TDMA(3)+q(0.2)", "FW(2)"]):
            def seg(row):
                curves = [np.asarray(f6[row]["dynamic"]["curve"])[40 * j + 30: 40 * j + 40].mean()]
                return curves[0]
            lines.append(f"| {name} | {seg('optimal'):.3f} | {seg('gma_few_shot'):.3f} | {seg('gma_zero_shot'):.3f} | {seg('dlma'):.3f} |")
        lines += ["", "(The segment values average the per-slot curve over streams and seeds; the paper prints no numbers for Fig. 6.)"]
    if os.path.exists(os.path.join(args.eval, "fig4.json")):
        f4 = json.load(open(os.path.join(args.eval, "fig4.json")))["rows"]
        lines += ["", "The eight training tasks (2,000 slots, slots 300-2000), mean ± SE over seeds:", "",
                  "| Task | GMA few-shot | GMA zero-shot | Optimal |", "|---|---|---|---|"]
        for t in f4["optimal"]:
            lines.append(f"| {t} | {fmt(f4['gma_few_shot'][t]['from300'])} | {fmt(f4['gma_zero_shot'][t]['from300'])} | {f4['optimal'][t]['from300'][0]:.3f} |")
    os.makedirs(args.out, exist_ok=True)
    open(os.path.join(args.out, "tables.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(2, 3, figsize=(11, 5.5), sharex=True)
    t = np.arange(len(f5["rows"]["optimal"][tasks[0]]["curve"])) * 50 + 50
    for a, name in zip(ax.ravel(), tasks):
        for row, lab in (("gma_few_shot", "GMA few-shot"), ("gma_zero_shot", "GMA zero-shot"), ("dlma", "DLMA from scratch"),
                         ("optimal", "Optimal")):
            a.plot(t, R[row][name]["curve"], label=lab, ls="--" if row == "optimal" else "-")
        a.set_title(name, fontsize=9)
    ax[1, 0].set_xlabel("slot")
    ax[0, 0].legend(fontsize=7)
    fig.suptitle("Sum throughput per 50-slot block on the six test tasks")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig5.png"), dpi=110)
    if os.path.exists(os.path.join(args.eval, "fig6.json")):
        fig, a = plt.subplots(figsize=(8, 3.5))
        for row, lab in (("gma_few_shot", "GMA (16 updates per change)"), ("dlma", "DLMA from scratch"), ("optimal", "Optimal")):
            c = f6[row]["dynamic"]["curve"]
            a.plot(np.arange(len(c)) * 50 + 50, c, label=lab, ls="--" if row == "optimal" else "-")
        a.set_xlabel("slot")
        a.set_ylabel("sum throughput")
        a.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "fig6.png"), dpi=110)


if __name__ == "__main__":
    main()
