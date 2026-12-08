"""Regenerate the results table (results/table.md) from the small result files in results/.

  python scripts/report.py [results_dir]
Needs results/eval_rppo.json, eval_ppo.json, eval_random.json, eval_rppo_random_phase.json,
eval_ppo_random_phase.json and train_summary.json (written by scripts/evaluate.py and
scripts/summarize_training.py). If results/check_*.json exist, the reduced-budget re-run table is added.

Verdict rule (fixed here): per schedule, SJNR MATCH within 0.5 dB and CLOSE within 1.5 dB of the paper's value;
FreqNum MATCH within 0.5 and CLOSE within 1.5 carriers; JamNum and HopNum MATCH within max(2, 15 %) and CLOSE within
max(5, 40 %) of the paper's value; anything else DIVERGENT. A paper value inside our mean +- 2 SE (over runs) is
always a MATCH. A row's verdict is the worst of its schedules. Our value is the mean over the runs."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rl_jax_bench.stats import mean_se  # noqa: E402

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
NAMES = [f"MPJ_{i}" for i in range(1, 5)] + [f"SPJ_{i}" for i in range(1, 5)]

# Paper values: Tables IV and V (per schedule), Table VI (TWM-RPPO, random initial phase), Table VIII (random policy).
PAPER = {
    "ppo": {"sjnr": [3.13, -3.17, -6.35, -7.31, 2.63, 2.13, 1.47, 1.40], "jam": [0, 40, 64, 72, 0, 0, 5, 6],
            "hop": [31, 28, 34, 41, 177, 188, 203, 234], "freq": [2, 4, 4, 4, 3, 4, 4, 4]},
    "rppo": {"sjnr": [3.13, 3.13, 3.13, 1.57, 3.13, 3.13, 3.13, 2.13], "jam": [0, 0, 0, 8, 0, 0, 0, 0],
             "hop": [31, 21, 17, 28, 127, 127, 127, 150], "freq": [2, 2, 2, 3, 2, 2, 2, 4]},
    "twm": {"sjnr": [3.13] * 8, "jam": [0] * 8, "hop": [31, 21, 15, 25, 127, 127, 127, 127], "freq": [2] * 8},
    "random": {3: dict(sjnr=-12.77, jam=100, hop=211, freq=6), 2: dict(sjnr=-12.73, jam=99, hop=210, freq=6),
               7: dict(sjnr=-6.71, jam=60, hop=209, freq=6), 6: dict(sjnr=-6.10, jam=55, hop=215, freq=6)},
    "phase": {3: dict(sjnr=0.48, jam=20, hop=25, freq=2), 7: dict(sjnr=-0.46, jam=27, hop=158, freq=3)},
}
LABEL = {"sjnr": "SJNR (dB)", "jam": "JamNum", "hop": "HopNum", "freq": "FreqNum"}
FAMILY = {"MPJ": range(0, 4), "SPJ": range(4, 8)}
ORDER = {"MATCH": 0, "CLOSE": 1, "DIVERGENT": 2}


def grade(metric, ours, se, paper):
    d = abs(ours - paper)
    if d <= 2 * (se or 0.0):
        return "MATCH"
    if metric in ("sjnr", "freq"):
        return "MATCH" if d <= 0.5 else "CLOSE" if d <= 1.5 else "DIVERGENT"
    return "MATCH" if d <= max(2, 0.15 * abs(paper)) else "CLOSE" if d <= max(5, 0.4 * abs(paper)) else "DIVERGENT"


def load(name):
    return json.load(open(os.path.join(R, name)))


def per_sched(res, metric):
    """-> {sched: [per-run value]} (each run's metric is its mean over the evaluated tasks)."""
    out = {}
    for r, m in zip(res["runs"], res["metrics"]):
        s = r[0] if isinstance(r, (list, tuple)) else r          # a run is (schedule, lr, seed); the baseline has one per schedule
        out.setdefault(int(s), []).append(float(np.mean(m[metric])))
    return out


def fmt(x, nd=1):
    m, se = mean_se(x)
    return f"{m:.{nd}f} ± {se:.{nd}f}" if se is not None else f"{m:.{nd}f}"


def rows_for(method, res, lines):
    for metric in ["sjnr", "jam", "hop", "freq"]:
        ps = per_sched(res, metric)
        nd = 2 if metric == "sjnr" else 1
        for fam, rng in FAMILY.items():
            pv = [PAPER[method][metric][i] for i in rng]
            ours = [fmt(ps[i], nd) for i in rng]
            g = max((grade(metric, *mean_se(ps[i]), PAPER[method][metric][i]) for i in rng), key=ORDER.get)
            n = len(ps[list(rng)[0]])
            lines.append(f"| {method.upper()} {LABEL[metric]}, {fam}_1-4 | {' / '.join(str(p) for p in pv)} | "
                         f"{' / '.join(ours)} ({n}) | {g} |")


def main():
    rppo, ppo, rnd = load("eval_rppo.json"), load("eval_ppo.json"), load("eval_random.json")
    rpp, ppp = load("eval_rppo_random_phase.json"), load("eval_ppo_random_phase.json")
    ts = load("train_summary.json")
    L = ["| Quantity (schedules 1-4 in order, values separated by /) | Paper | This reproduction (mean ± SE over runs, n runs) "
         "| Verdict |", "|---|---|---|---|"]
    rows_for("rppo", rppo, L)
    rows_for("ppo", ppo, L)
    # per-pulse carriers and reward (no paper value)
    for tag, res in [("RPPO", rppo), ("PPO", ppo)]:
        for metric, name, nd in [("upp", "distinct carriers per pulse", 2), ("rew", "mean reward per pulse", 3)]:
            ps = per_sched(res, metric)
            for fam, rng in FAMILY.items():
                L.append(f"| {tag} {name}, {fam}_1-4 | not reported | {' / '.join(fmt(ps[i], nd) for i in rng)} "
                         f"({len(ps[0])}) | - |")
    # random baseline, Table VIII columns MPJ_3, MPJ_4, SPJ_3, SPJ_4
    cols = [2, 3, 6, 7]
    rb = {metric: {i: per_sched(rnd, metric)[i] for i in range(8)} for metric in ["sjnr", "jam", "hop", "freq"]}
    n_ep = None
    for metric in ["sjnr", "jam", "hop", "freq"]:
        pv = [PAPER["random"][i][metric] for i in cols]
        ours = [f"{rb[metric][i][0]:.{2 if metric == 'sjnr' else 1}f}" for i in cols]
        g = max((grade(metric, rb[metric][i][0], 0.0, PAPER["random"][i][metric]) for i in cols), key=ORDER.get)
        L.append(f"| Random policy {LABEL[metric]}, MPJ_3 / MPJ_4 / SPJ_3 / SPJ_4 | {' / '.join(str(p) for p in pv)} | "
                 f"{' / '.join(ours)} (500 episodes each) | {g} |")
    # Table VI, random initial phase (paper row is TWM-RPPO, ours RPPO)
    for metric in ["sjnr", "jam", "hop", "freq"]:
        pv = [PAPER["phase"][i][metric] for i in (3, 7)]
        ps = per_sched(rpp, metric)
        nd = 2 if metric == "sjnr" else 1
        L.append(f"| Random initial phase, {LABEL[metric]}, MPJ_4 / SPJ_4 (paper: TWM-RPPO; ours: RPPO) | "
                 f"{' / '.join(str(p) for p in pv)} | {fmt(ps[3], nd)} / {fmt(ps[7], nd)} (5, 512 phases each) | "
                 f"different method, not graded |")
    # training budget
    by = {}
    for r in ts:
        by.setdefault((r["recurrent"], r["sched"]), []).append(r)
    for rec, name in [(True, "RPPO"), (False, "PPO")]:
        ms = [np.mean([r["pulses"] for r in by[(rec, s)]]) / 1e6 for s in range(8)]
        L.append(f"| {name} training pulses per run (millions), schedules 1-8 | at most 0.1 (x-axes of Figs. 6-7 end at 8e4 steps, Fig. 5 at 1e5) | "
                 f"{' / '.join(f'{m:.1f}' for m in ms)} | more than the paper |")
    try:
        import jax
        import agent as AG
        n = sum(x.size for x in jax.tree_util.tree_leaves(AG.init_params(AG.Cfg(), jax.random.PRNGKey(0))))
        L.append(f"| RPPO parameters (millions) | 0.73 (Table VII) | {n / 1e6:.2f} | widths are not printed in the paper |")
    except Exception as e:  # pragma: no cover
        print("parameter count skipped:", e)
    out = "\n".join(L)
    chk = [f for f in os.listdir(R) if f.startswith("check_") and f.endswith(".json")]
    if chk:
        out += "\n\nReduced-budget re-run through the shipped scripts (MPJ_1):\n\n" + check_table(R)
    open(os.path.join(R, "table.md"), "w").write(out + "\n")
    print(out)


def check_table(R):
    lines = ["| Row | Runs | Iterations | Final validation reward per run | Greedy SJNR / JamNum / HopNum / FreqNum per run |",
             "|---|---|---|---|---|"]
    for tag, name in [("rppo", "RPPO"), ("ppo", "PPO")]:
        p = os.path.join(R, f"check_{tag}_train.json")
        q = os.path.join(R, f"check_{tag}_eval.json")
        if not (os.path.exists(p) and os.path.exists(q)):
            continue
        t, e = json.load(open(p)), json.load(open(q))
        vals = ", ".join(f"{r['final_val']:.3f}" for r in t)
        ev = "; ".join(" / ".join(f"{np.mean(m[k]):.2f}" for k in ["sjnr", "jam", "hop", "freq"]) for m in e["metrics"])
        lines.append(f"| {name} on MPJ_1 | {len(t)} | {t[0]['iters']} | {vals} | {ev} |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
