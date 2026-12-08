"""Regenerate the README results table from the small result files in results/.
  python scripts/report.py [results_dir]
Needs results/eval_settings.json, results/train_summary.json and results/trace_table.json."""
import json
import os
import sys

from rl_jax_bench.stats import mean_se

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
ev = json.load(open(os.path.join(R, "eval_settings.json")))
tr = json.load(open(os.path.join(R, "trace_table.json")))
sm = json.load(open(os.path.join(R, "train_summary.json")))

ROWS = [("VIIB_rr_p0.9", "VII-B, single good channel, round robin, p = 0.9 (Fig. 4)", "equal to the optimal policy (Theorem 1: 0.8 per slot)"),
        ("VIIC_arb5", "VII-C, single good channel, arbitrary order 5, p = 0.9 (Fig. 6)", "equal to the optimal policy (Theorem 1: 0.8 per slot)"),
        ("VIID_arb_g4", "VII-D, 4 good channels per subset, arbitrary order, p = 0.9 (Fig. 8)", "equal to the optimal policy (Theorem 1: 0.8 per slot)"),
        ("VIIIA_neg1", "VIII-A, two sets of 8 channels, rho = -1 (Fig. 9, x-axis 4)", "very close to the Myopic policy")]
print("| Quantity (mean reward per slot, 1000 slots) | Paper | This reproduction (mean +- SE over seeds) | Reference policy | Verdict |")
print("|---|---|---|---|---|")
for k, name, paper in ROWS:
    e = ev[k]
    m, se = mean_se(e["dqn_seed_means"])
    gap = e["myopic_mean"] - m
    print(f"| {name} | {paper} | {m:.3f} +- {se:.4f} (n = {len(e['dqn_seed_means'])}; lr {sm[k]['selected_lr']}) | "
          f"{e['myopic_mean']:.3f} (random {e['random_mean']:.3f}) | {'MATCH' if abs(gap) < 0.02 else 'DIFFERS'} (gap {gap:+.3f}) |")
print()
print("| Real trace, Table II (accumulated discounted reward) | Paper | This reproduction, as stored / inverted reading (mean, n = 5) |")
print("|---|---|---|")
for key, label, paper in (("dqn", "DQN", 0.9473), ("random", "Random policy", -2.1697)):
    c = [tr[r]["rows"][key] for r in ("as_stored", "inverted")]
    print(f"| {label} | {paper} | {c[0]['disc']:+.3f} / {c[1]['disc']:+.3f} (per-slot mean {c[0]['mean']:+.3f} / {c[1]['mean']:+.3f}) |")

rr = os.path.join(R, "eval_rerun.json")
if os.path.exists(rr):
    print()
    print("| Re-run on CPU through these scripts (600 iterations, lr 1e-3, 5 seeds) | This re-run (mean +- SE) | Reference policy |")
    print("|---|---|---|")
    for k, e in json.load(open(rr)).items():
        m, se = mean_se(e["dqn_seed_means"])
        print(f"| {k} | {m:.3f} +- {se:.4f} | {e['myopic_mean']:.3f} |")
