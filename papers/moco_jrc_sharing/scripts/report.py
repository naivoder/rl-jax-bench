"""Table and figure from the regret runs.

    python scripts/report.py --runs-dir results --out results

Reads <runs-dir>/regret.json (the paper's experiment, seed 0) and any <runs-dir>/regret_seed*.json (further
independent batches of runs), writes <out>/table.md and <out>/fig_regret.png.
"""
import argparse
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from rl_jax_bench.stats import mean_se  # noqa: E402

PAPER = json.load(open(os.path.join(HERE, "..", "src", "configs", "paper_fig2.json")))
METHODS = ["SAA", "OBW", "DP-OCO", "MOCO"]
COL = {"SAA": "C0", "OBW": "C1", "DP-OCO": "C2", "MOCO": "C3"}
TITLE = {"markov": "Markov scenario (regret vs optimal policy)", "adv": "Counter scenario (regret vs optimal myopic policy)"}


def verdict(ours, paper):
    """MATCH: within 25 % of the value read off the figure (the reading itself is good to about 3 % of the axis)."""
    d = 100 * (ours / paper - 1)
    if abs(d) <= 25:
        return "MATCH (%+.0f %%)" % d
    return "%s (%+.0f %%)" % ("LOWER" if d < 0 else "HIGHER", d)


def main(runs_dir, out):
    main_run = json.load(open(os.path.join(runs_dir, "regret.json")))
    extra = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(runs_dir, "regret_seed*.json")))]
    batches = [main_run] + extra
    n_runs = main_run["args"]["runs"]
    lines = ["| Scenario | Method | Paper (Fig. 2, slot 1000) | This reproduction (mean ± SE over %d runs) | "
             "Batches (mean ± SE over %d batches of %d runs) | Verdict |" % (n_runs, len(batches), n_runs),
             "|---|---|---|---|---|---|"]
    for sc in ["markov", "adv"]:
        for m in METHODS:
            r = main_run[sc][m]
            fin = [b[sc][m]["final"] for b in batches]
            bm, bse = mean_se(fin)
            lines.append(f"| {sc} | {m} | ~{PAPER[sc][m]} | {r['final']:.0f} ± {r['final_se']:.0f} | "
                         f"{bm:.0f} ± {bse if bse is not None else float('nan'):.0f} | {verdict(r['final'], PAPER[sc][m])} |")
    if "adv_immediate" in main_run:
        lines += ["", "Counter scenario with the counter updated by the same-slot action (`--immediate`), seed 0, "
                  "%d runs:" % n_runs, "", "| Method | Regret at slot 1000 (mean ± SE) | Paper |", "|---|---|---|"]
        for m in METHODS:
            r = main_run["adv_immediate"][m]
            lines.append(f"| {m} | {r['final']:.0f} ± {r['final_se']:.0f} | ~{PAPER['adv'][m]} |")
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "table.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, sc in zip(axs, ["markov", "adv"]):
        for m in METHODS:
            r = main_run[sc][m]
            y, se = np.array(r["curve_mean"]), np.array(r["curve_se"])
            x = np.arange(len(y)) * 10
            ax.plot(x, y, color=COL[m], label=m)
            ax.fill_between(x, y - 1.96 * se, y + 1.96 * se, color=COL[m], alpha=0.2)
            ax.plot(PAPER["curve_slots"], PAPER["curves"][sc][m], "o", color=COL[m], mfc="none")
        ax.set_title(TITLE[sc], fontsize=9)
        ax.set_xlabel("time slot")
        ax.set_ylabel("cumulative regret (32 channels)")
    axs[0].legend(fontsize=8)
    fig.text(0.01, 0.01, "lines: this reproduction (mean, 95 % band); circles: values read off the paper's Fig. 2", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_regret.png"), dpi=130)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="results")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    main(a.runs_dir, a.out)
