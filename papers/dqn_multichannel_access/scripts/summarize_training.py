"""Condense runs/train_dqn_<setting>.json into one small file: arguments, validation reward per learning rate (mean over
seeds, last fifth of training) and the learning rate picked by it.
  python scripts/summarize_training.py [runs_dir] [out.json]"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
runs = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "runs")
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(runs, "train_summary.json")
res = {}
for f in sorted(glob.glob(os.path.join(runs, "train_dqn_*.json"))):
    d = json.load(open(f))
    setting = d["args"]["setting"]
    flat = d["flat"]
    best = max(flat, key=lambda k: flat[k]["last_fifth_mean"])
    n, S = len(d["curve"]), d["args"]["seeds"]
    V = np.array([c["val"] for c in d["curve"]]).reshape(n, len(d["lrs"]), S)
    i = d["lrs"].index(float(best))
    res[setting] = dict(
        args={k: d["args"].get(k) for k in ("seeds", "iters", "T", "n_envs", "batch", "buf", "updates", "gamma", "eps",
                                        "eps_iters", "target_period", "n_val")},
        last_fifth_val={k: round(v["last_fifth_mean"], 4) for k, v in flat.items()}, selected_lr=best,
        final_val_seed_means=[round(float(x), 4) for x in V[-1, i]])
json.dump(res, open(out, "w"), indent=1)
print(json.dumps({k: (v["selected_lr"], v["last_fifth_val"]) for k, v in res.items()}))
