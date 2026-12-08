"""Regenerate the README results table from the small result files in results/.
  python scripts/report.py [results_dir]
Needs, per learner and scenario, eval_<algo>_<S>.json (from scripts/evaluate_agents.py) and, for the tabular learner,
curve_tabq_<S>.json (its training curve). Writes table.md next to them and prints it.

Each number is the mean over the 5 training seeds of the learning rate chosen on the training curves; the SE is over
those seeds. A seed's number is its mean return over 1,000 evaluation episodes. Verdict rule for a point value: MATCH
within 5 of the paper's number, CLOSE within 15, DIVERGENT otherwise. For a range read off a figure: MATCH when the
mean is inside it by more than 2.5, CLOSE when it is inside by less or at most 15 outside, DIVERGENT otherwise."""
import json
import os
import sys

import numpy as np

from rl_jax_bench.stats import mean_se

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


def load(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None


def fmt(x, nd=1):
    m, se = mean_se(x)
    return f"{m:.{nd}f} ± {se:.{nd}f} ({len(x)})" if se is not None else f"{m:.{nd}f} (1)"


def verdict(x, ref):
    """ref: a number, or a (lo, hi) range."""
    m = float(np.mean(x))
    if isinstance(ref, tuple):
        lo, hi = ref
        if lo + 2.5 <= m <= hi:
            return "MATCH"
        return "CLOSE" if lo - 15 <= m <= hi + 15 else "DIVERGENT"
    d = abs(m - ref)
    return "MATCH" if d <= 5 else "CLOSE" if d <= 15 else "DIVERGENT"


def chosen_agents(curve):
    """Indices of the training seeds of the learning rate chosen as in src/eval.py (tabular rows only)."""
    lrs, S = curve["lrs"], curve["seeds"]
    v = np.array(curve["greedy_return"])[:, -20:].mean(1)
    i = int(v.reshape(len(lrs), S).mean(1).argmax())
    return list(range(i * S, (i + 1) * S)), lrs[i]


def first_optimal(g):
    """Per seed: first episode from which the greedy return stays at 100 (None if it never does)."""
    out = []
    for row in g:
        bad = np.where(row < 100)[0]
        k = 0 if len(bad) == 0 else bad[-1] + 1
        out.append(k if k < len(row) else None)
    return out


L = []
L.append("Testbed paper (Rosen et al.), tabular Q-learning on its own scenarios:\n")
L.append("| Quantity | Paper | This reproduction (mean ± SE, n seeds) | Verdict |")
L.append("|---|---|---|---|")
tab = {s: (load(f"eval_tabq_{s}.json"), load(f"curve_tabq_{s}.json")) for s in ["S1", "S2", "S3", "S4", "MA2"]}
ev, cv = tab["S1"]
if ev and cv:
    idx, alpha = chosen_agents(cv)
    g = np.array(cv["greedy_return"])[idx]
    L.append(f"| S1, return of the greedy policy before the first training episode (Fig. 3) | about -75 (read off the "
             f"figure) | {fmt(g[:, 0])} | {verdict(g[:, 0], -75.0)} |")
    k = first_optimal(g)
    if all(x is not None for x in k):
        L.append(f"| S1, first episode from which the greedy return stays 100 | within the first five episodes | "
                 f"{fmt(k)}, latest {max(k)} | {'MATCH' if max(k) <= 5 else 'DIVERGENT'} |")
    else:
        L.append(f"| S1, first episode from which the greedy return stays 100 | within the first five episodes | "
                 f"not reached by {sum(x is None for x in k)} of {len(k)} seeds | DIVERGENT |")
for s, name, ref, note in [("S1", "S1 constant entity, jamming (Fig. 3)", 100.0, "100, optimal"),
                           ("S2", "S2 hopper 4,4,5, jamming (non-Markov)", 33.0, "33, sub-optimal"),
                           ("S3", "S3 three entities, DSA, detect", 100.0, "optimal"),
                           ("S4", "S4 as S3 plus Agile entity, classify (Fig. 7)", (85.0, 100.0), "noisy, about 85-100")]:
    ev = tab[s][0]
    if ev:
        L.append(f"| {name}, return after 100 episodes | {note} | {fmt(ev['ret'])} | {verdict(ev['ret'], ref)} |")

L.append("\nExtra rows, the follow-up paper's deep learners (this folder's JAX versions of its DQN and PPO), 32 iterations "
         "of 64 episodes = 2,048 training episodes per agent:\n")
L.append("| Quantity | Reference | This reproduction (mean ± SE, n seeds) | Verdict |")
L.append("|---|---|---|---|")
REF = {("dqn", "S1"): None, ("ppo", "S1"): None,
       ("dqn", "S2"): (33.0, "33, the testbed paper's tabular value (the follow-up did not run S2)"),
       ("ppo", "S2"): (33.0, "33, the testbed paper's tabular value (the follow-up did not run S2)"),
       ("dqn", "S3"): None, ("ppo", "S3"): None, ("dqn", "S4"): None, ("ppo", "S4"): None,
       ("dqn", "MA2"): (93.0, "93.0 per agent (186.0 of 200 for two agents, last 50 episodes of its Scenario 2)"),
       ("ppo", "MA2"): (91.0, "91.0 per agent (182.1 of 200 for two agents, last 50 episodes of its Scenario 2)")}
NAMES = {"S1": "S1", "S2": "S2", "S3": "S3", "S4": "S4", "MA2": "Follow-up Scenario 2, one jammer of the linear hopper"}
for s in ["S1", "S2", "S3", "S4", "MA2"]:
    for a in ["dqn", "ppo"]:
        ev = load(f"eval_{a}_{s}.json")
        if not ev:
            continue
        r = REF[(a, s)]
        L.append(f"| {NAMES[s]}, {a.upper()} | {r[1] if r else 'none published'} | {fmt(ev['ret'])} | "
                 f"{verdict(ev['ret'], r[0]) if r else 'no reference'} |")
    ev = tab[s][0]
    if s == "MA2" and ev:
        L.append(f"| {NAMES[s]}, tabular Q | none published | {fmt(ev['ret'])} | no reference |")

out = "\n".join(L)
print(out)
open(os.path.join(R, "table.md"), "w").write(out + "\n")
