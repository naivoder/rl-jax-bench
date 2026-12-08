"""The paper's experiment (Fig. 2): cumulative regret of SAA, OBW, DP-OCO and MOCO against the optimal policy
(Markov scenario) and the optimal myopic policy (counter scenario), N = 32, alpha = 0.75, Pd = 0.9, Pfa = 0.001,
1000 slots, 100 Monte Carlo runs.

    python scripts/regret.py --out runs/regret.json
    python scripts/regret.py --runs 10 --K 200 --out runs/regret_small.json     # quick check

Writes, per scenario and method, the mean regret curve (every 10th slot), its standard error over runs and the
regret at the last slot. `--immediate` adds the counter scenario with the counter updated by the same-slot action.
"""
import argparse
import json
import os
import sys
import time

import jax
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from rl_jax_bench.stats import mean_se  # noqa: E402

import env as E  # noqa: E402
import policies as P  # noqa: E402

PAPER = json.load(open(os.path.join(HERE, "..", "src", "configs", "paper_fig2.json")))
METHODS = {"SAA": P.saa, "OBW": P.obw, "DP-OCO": P.dpoco, "MOCO": P.moco}


def run(scenario, runs, K, alpha, immediate, seed):
    key = jax.random.PRNGKey(seed)
    kt, kr = jax.random.split(key)
    tk = jax.random.split(kt, runs)
    if scenario == "markov":
        env, ref_pol = E.MARKOV, P.optimal_markov()
        task = jax.vmap(lambda k: E.markov_task(k, alpha=alpha))(tk)
    else:
        env, ref_pol = E.COUNTER, P.optimal_myopic_counter()
        task = jax.vmap(lambda k: E.counter_task(k, alpha=alpha, immediate=immediate))(tk)
    ref = np.asarray(P.rollout(env, ref_pol, task, kr, K))
    out = {}
    for name, make in METHODS.items():
        c = np.asarray(P.rollout(env, make(), task, kr, K))
        reg = np.cumsum(c - ref, 1)
        m = reg.mean(0)
        se = reg.std(0, ddof=1) / np.sqrt(runs)
        out[name] = {"curve_mean": m[::10].tolist(), "curve_se": se[::10].tolist(), "final": float(m[-1]),
                     "final_se": float(mean_se(reg[:, -1])[1]), "paper": PAPER[scenario].get(name)}
    out["reference_cost_per_slot"] = float(ref.mean())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--K", type=int, default=1000)
    ap.add_argument("--alpha", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--immediate", action="store_true", help="also run the counter with same-slot update")
    ap.add_argument("--out", default="runs/regret.json")
    a = ap.parse_args()
    res, t0 = {}, time.time()
    res["markov"] = run("markov", a.runs, a.K, a.alpha, False, a.seed)
    res["adv"] = run("adv", a.runs, a.K, a.alpha, False, a.seed + 1)
    if a.immediate:
        res["adv_immediate"] = run("adv", a.runs, a.K, a.alpha, True, a.seed + 1)
    for k, v in res.items():
        print(k, "reference cost/slot %.3f" % v["reference_cost_per_slot"],
              " ".join(f"{n}:{v[n]['final']:.0f}+-{v[n]['final_se']:.0f}" for n in METHODS))
    print("devices", jax.devices(), "sec %.0f" % (time.time() - t0))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"args": vars(a), **res}, open(a.out, "w"))
