"""Real-data trace (Wang Sec. VIII-B, Table II): the paper's DQN trained on the first 60 % of the Tutornet trace and
run greedily on the last 40 %, next to the random policy. Both readings of the file's 0/1 values are reported.
  sh scripts/official/setup.sh && python scripts/trace_table.py
Writes runs/trace_table.json."""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import jax  # noqa: E402
import numpy as np  # noqa: E402

import agents as A  # noqa: E402
import realtrace as TC  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--runs", default=os.path.join(HERE, "..", "runs"))
args = ap.parse_args()

net = A.Net()
p0 = A.init(net, jax.random.PRNGKey(0))
out = {}
for inv in (False, True):
    trn, tst, keep = TC.load(invert=inv)
    pk = jax.random.split(jax.random.PRNGKey(77), args.seeds)
    pt = jax.jit(jax.vmap(lambda k: TC.train_dqn(trn, k, epochs=args.epochs)[0]))(pk)
    rows = {"dqn": np.stack([np.asarray(TC.rollout(net, jax.tree_util.tree_map(lambda x: x[s], pt), tst))
                             for s in range(args.seeds)]),
            "random": np.stack([np.asarray(TC.rollout(net, p0, tst, mode="random", key=jax.random.PRNGKey(s)))
                                for s in range(args.seeds)])}
    out["inverted" if inv else "as_stored"] = dict(
        channels=keep.tolist(),
        rows={k: dict(mean=float(v.mean()), disc=float(np.mean([TC.discounted(x) for x in v])),
                      seed_means=v.mean(1).tolist(), seed_disc=[TC.discounted(x) for x in v]) for k, v in rows.items()})
    print("inverted" if inv else "as_stored", {k: (round(v["mean"], 3), round(v["disc"], 3))
                                               for k, v in out["inverted" if inv else "as_stored"]["rows"].items()},
          flush=True)
os.makedirs(args.runs, exist_ok=True)
json.dump(out, open(os.path.join(args.runs, "trace_table.json"), "w"), indent=1)
