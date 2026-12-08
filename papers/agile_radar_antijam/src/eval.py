"""Evaluate trained policies and the uniform-random baseline on the paper's jamming schedules.

  python scripts/evaluate.py --ckpt runs/rppo_s?/params.pkl --out runs/eval_rppo.json
  python scripts/evaluate.py --ckpt runs/rppo_s?/params.pkl --random_phase --mean_only --out runs/eval_rppo_phase.json
  python scripts/evaluate.py --random --out runs/eval_random.json

Each run of a checkpoint is scored on the schedule it was trained on, with the greedy policy, over one 64-pulse
episode (the paper setting is deterministic) or, with --random_phase, over many tasks with a random initial phase.
Metrics are the paper's: SJNR (mean dB over the episode), JamNum (jammed subpulses per 64 pulses), HopNum (frequency
changes between consecutive subpulses per 64 pulses) and FreqNum (distinct carriers used in the episode), plus the
mean reward and the mean number of distinct carriers within one pulse.
"""
import argparse
import dataclasses
import json
import os
import pickle

import jax
import jax.numpy as jnp
import numpy as np

import agent as AG
import env as E
import tasks as TK

METRICS = ("rew", "jam", "sjnr", "hop", "freq", "upp")


def _np(m, keys=METRICS):
    return {k: np.asarray(m[k]).tolist() for k in keys}


def load_checkpoint(path):
    d = pickle.load(open(path, "rb"))
    names = {f.name for f in dataclasses.fields(AG.Cfg)}
    return d["p"], [tuple(r) for r in d["runs"]], AG.Cfg(**{k: v for k, v in d["cfg"].items() if k in names})


def eval_checkpoint(path, random_phase=False, n_tasks=512, seed=TK.TEST_SEED, mean_only=False):
    """-> {"runs": [(sched, lr, seed)], "metrics": [per-run dict of per-task lists]} in the order of the checkpoint."""
    p, runs, cfg = load_checkpoint(path)
    per_run = [None] * len(runs)
    for s in sorted(set(r[0] for r in runs)):
        idx = [i for i, r in enumerate(runs) if r[0] == s]
        sampler = TK.random_phase_sampler(s) if random_phase else TK.paper_sampler(s)
        ev, _ = AG.make_eval(cfg, sampler, n_tasks if random_phase else 1, seed, 64)
        out = _np(ev(jax.tree_util.tree_map(lambda q: jnp.asarray(q)[np.array(idx)], p)))
        for j, i in enumerate(idx):
            per_run[i] = {k: ([float(np.mean(out[k][j]))] if mean_only else out[k][j]) for k in METRICS}
    return dict(runs=runs, metrics=per_run)


def random_baseline(sched, n_episodes, key, H=64):
    """Uniformly random action each pulse on the paper setting of `sched`; n_episodes independent episodes."""
    tk = jax.vmap(lambda _: E.paper_task(sched))(jnp.arange(n_episodes))
    st = jax.vmap(E.reset)(tk)

    def f(st, k):
        a = jax.random.randint(k, (n_episodes,), 0, E.NA)
        st, o, r, info = jax.vmap(E.step)(tk, st, a)
        return st, dict(r=r, jam=info["jam"], sjnr=info["sjnr"], f=info["f"])
    tr = jax.lax.scan(f, st, jax.random.split(key, H))[1]
    return dict(rew=tr["r"].mean(0), jam=tr["jam"].sum(0) * 64.0 / H, sjnr=tr["sjnr"].mean(0),
                hop=jax.vmap(E.hop_count, in_axes=1)(tr["f"]) * 64.0 / H,
                freq=jax.vmap(AG.freq_count, in_axes=1)(tr["f"]),
                upp=jax.vmap(AG.pulse_carriers, in_axes=1)(tr["f"]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", help="params.pkl file(s) written by train.py; runs are concatenated")
    ap.add_argument("--random", action="store_true", help="evaluate the uniform-random baseline instead")
    ap.add_argument("--random_phase", action="store_true", help="random initial phase of the jamming pattern")
    ap.add_argument("--n_tasks", type=int, default=512, help="tasks (or random-baseline episodes) per schedule")
    ap.add_argument("--mean_only", action="store_true", help="store the per-run mean over tasks, not every task")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.random:
        res = {"runs": list(range(8)), "metrics": [
            _np(random_baseline(s, a.n_tasks, jax.random.PRNGKey(5))) for s in range(8)]}
        if a.mean_only:
            res["metrics"] = [{k: [float(np.mean(m[k]))] for k in METRICS} for m in res["metrics"]]
    else:
        parts = [eval_checkpoint(c, a.random_phase, a.n_tasks, mean_only=a.mean_only) for c in a.ckpt]
        res = dict(runs=sum((q["runs"] for q in parts), []), metrics=sum((q["metrics"] for q in parts), []))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"))
    for i, r in enumerate(res["runs"]):
        m = res["metrics"][i]
        print(r, {k: round(float(np.mean(m[k])), 3) for k in METRICS}, flush=True)


if __name__ == "__main__":
    main()
