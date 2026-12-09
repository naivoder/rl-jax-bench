"""Regenerate results/table.md (the tables of the README) from the small files in results/.

  python scripts/report.py [results_dir]

Reads results/paper_lr<lr>.json (written by scripts/run_paper.py; lr in {0.01, 1e-3, 1e-4, 1e-5}) and, if present,
results/check.json (a reduced-budget re-run).

Our entries are the mean over seeds. The standard error is computed from the stored standard deviation over seeds
(population form, as stored): SE = sd / sqrt(n - 1); Scenario 1 uses the per-seed values directly. The paper prints
its numbers as "mean (+/- x)" without saying what x is; they are shown as printed.
Verdict rule (fixed here): MATCH if our mean is within 0.05 of the paper's; CLOSE if within the paper's own +/- of it;
otherwise DIVERGENT (the seed spread of our runs is not used: collapsed runs have a wide spread and would match anything). Scenario 1: MATCH at or above the text's 95 %, CLOSE at or above 90 %.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rl_jax_bench.stats import mean_se  # noqa: E402

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
LRS = ["0.01", "1e-3", "1e-4", "1e-5"]

# Published numbers (Tables IV, V, VI; mean, +/- as printed). Fig. 1 / text: more than 95 % success.
PAPER = {
    "IV": {"nopre": (1.06, 0.23), "pre": (1.07, 0.26), "packnet": (1.12, 0.20)},
    "V": {"nopre": (0.080, 0.226), "pre": (0.079, 0.451), "packnet": (0.829, 0.597)},
    "VI": {"nopre": (1.367, 0.179), "pre": (1.365, 0.124), "packnet": (1.405, 0.101)},
}
NAME = {"nopre": "No pretraining", "pre": "Pretrained", "packnet": "PackNet"}
TABLE = {"IV": "Table IV (Env 1 -> Env 2, mean over the 500 epochs)",
         "V": "Table V (Env 2 -> Env 1, frozen networks)", "VI": "Table VI (Env 2 -> Env 3, mean over the 500 epochs)"}


def load(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None


def entry(res, tab, v):
    """(mean, se) of one table entry from a paper.json."""
    n = res["n_seeds"] if "n_seeds" in res else len(res["scenario1"]["per_seed"])
    if tab == "IV":
        d = res["table_IV_env2"][v]
    elif tab == "VI":
        d = res["table_VI_env3"][v]
    else:
        d = res["table_V_env1_after_env2"]["eps0.0"]["packnet_m1" if v == "packnet" else v]
    return d["mean"], d["sd"] / np.sqrt(n - 1), n


def verdict(ours, paper, pm):
    d = abs(ours - paper)
    return "MATCH" if d <= 0.05 else "CLOSE" if d <= pm else "DIVERGENT"


def cell(res, tab, v):
    m, se, n = entry(res, tab, v)
    return f"{m:.3f} ± {se:.3f} ({n})", m, se


def main():
    res = {lr: load(f"paper_lr{lr}.json") for lr in LRS}
    res = {k: v for k, v in res.items() if v}
    lines = []
    cols = [k for k in ("0.01", "1e-4") if k in res]
    lines.append("| Quantity | Paper | " + " | ".join(f"lr {k}: ours (mean ± SE, n seeds)" for k in cols) + " | "
                 + " | ".join(f"verdict lr {k}" for k in cols) + " |")
    lines.append("|---|---|" + "---|" * (2 * len(cols)))
    row = ["Scenario 1 DQN success probability (Fig. 1)", "> 0.95 (text)"]
    vs = []
    for k in cols:
        m, se = mean_se(res[k]["scenario1"]["per_seed"])
        row.append(f"{m:.3f} ± {se:.3f} ({len(res[k]['scenario1']['per_seed'])})")
        vs.append("MATCH" if m >= 0.95 else "CLOSE" if m >= 0.90 else "DIVERGENT")
    lines.append("| " + " | ".join(row + vs) + " |")
    for tab in ("IV", "V", "VI"):
        for v in ("nopre", "pre", "packnet"):
            pm, ps = PAPER[tab][v]
            lab = f"{TABLE[tab]}, {NAME[v]}" + (" (Env 1 mask)" if tab == "V" and v == "packnet" else "")
            row, vs = [lab, f"{pm:.3f} (± {ps:.3f})"], []
            for k in cols:
                c, m, se = cell(res[k], tab, v)
                row.append(c)
                vs.append(verdict(m, pm, ps))
            lines.append("| " + " | ".join(row + vs) + " |")
    out = ["## Main table", ""] + lines
    extra = [k for k in ("1e-3", "1e-5") if k in res]
    if extra:
        out += ["", "## Other learning rates (ours: mean ± SE (n seeds))", "",
                "| Quantity | " + " | ".join(f"lr {k}" for k in extra) + " |", "|---|" + "---|" * len(extra)]
        m_s = [mean_se(res[k]["scenario1"]["per_seed"]) for k in extra]
        out.append("| Scenario 1 success | " + " | ".join(f"{m:.3f} ± {se:.3f}" for m, se in m_s) + " |")
        for tab in ("IV", "V", "VI"):
            for v in ("nopre", "pre", "packnet"):
                out.append(f"| {TABLE[tab]}, {NAME[v]} | " + " | ".join(cell(res[k], tab, v)[0] for k in extra) + " |")
    chk = load("check.json")
    if chk:
        out += ["", f"## Reduced-budget re-run (check that the scripts run): lr {chk['lr']}, {chk['epochs']} epochs per "
                    f"environment, Scenario 1 {chk['s1_epochs']} epochs, {chk['n_seeds']} seeds", "",
                "| Quantity | " + " | ".join(NAME[v] for v in NAME) + " |", "|---|---|---|---|"]
        out.append(f"| Scenario 1 success | {chk['scenario1']['success_mean']:.3f} | | |")
        for tab in ("IV", "V", "VI"):
            out.append(f"| {TABLE[tab].split(',')[0]} | " + " | ".join(f"{entry(chk, tab, v)[0]:.3f}" for v in NAME) + " |")
    text = "\n".join(out) + "\n"
    open(os.path.join(R, "table.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
