"""Evaluate trained agents on their own scenario: 1,000 episodes per agent (greedy for tabular Q and DQN, sampled for
PPO), one shared environment key.

  python scripts/evaluate.py --tags tabq_S1,dqn_S1       (default: every folder under runs/ with a curve.json)

Reads runs/<tag>/curve.json and params.pkl, writes runs/eval/<tag>.json with, per training seed of the learning rate
chosen on the training curves (tabular: mean greedy return of the last 20 episodes; deep: mean training return of the
last fifth of the logged points), the mean episode return and the transmit / success / failure rates.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle

import jax
import jax.numpy as jnp
import numpy as np

import agents as AG
import env as E
import tabular as TB
import train as TR

N_EVAL = 1000
EVAL_KEY = 12345


def chosen(curve):
    lrs, S = curve["lrs"], curve["seeds"]
    if curve["algo"] == "tabq":
        v = np.array(curve["greedy_return"])[:, -20:].mean(1)
    else:
        tr = np.array(curve["train_ret"])
        v = tr[-max(1, len(tr) // 5):].mean(0)
    m = v.reshape(len(lrs), S).mean(1)
    i = int(m.argmax())
    return i, lrs[i], list(range(i * S, (i + 1) * S))


def summarize(r, a):
    """r, a [seeds, T, B] -> dict of per-seed numbers."""
    r = np.asarray(r, np.float32)
    tx = np.asarray(a) >= 0
    return dict(ret=r.sum(1).mean(1).tolist(), tx=tx.mean((1, 2)).tolist(), succ=(r > 0).mean((1, 2)).tolist(),
                fail=(r < 0).mean((1, 2)).tolist())


def episodes(curve, params, idx):
    """Rewards and channels of N_EVAL episodes for each agent index in idx -> two arrays [len(idx), T, N_EVAL]."""
    tk = TR.published(curve["scenario"])
    T = int(tk.T)
    key = jax.random.PRNGKey(EVAL_KEY)
    rs, as_ = [], []
    for j in idx:
        if curve["algo"] == "tabq":
            Q = jnp.asarray(params["Q"][j], jnp.float32)
            r, a = jax.jit(jax.vmap(lambda k: TB.tabq_eval(Q, tk, k, T)))(jax.random.split(key, N_EVAL))
            r, a = r.T, a.T
        else:
            cfg = AG.Cfg(algo=curve["algo"], T=T, hidden=curve["cfg"]["hidden"])
            p = jax.tree_util.tree_map(lambda x: jnp.asarray(x[j]), params)
            tkb = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (N_EVAL,) + x.shape), tk)
            r, a = jax.jit(lambda p, k: AG.eval_policy(cfg, p, tkb, k))(p, key)
            r, a = r[0], a[0]
        rs.append(np.asarray(r))
        as_.append(np.asarray(a))
    return np.stack(rs), np.stack(as_)


def eval_row(tag, runs=TR.RUNS):
    with open(os.path.join(runs, tag, "curve.json")) as f:
        curve = json.load(f)
    with open(os.path.join(runs, tag, "params.pkl"), "rb") as f:
        params = pickle.load(f)
    i, lr, idx = chosen(curve)
    r, a = episodes(curve, params, idx)
    res = dict(tag=tag, algo=curve["algo"], scenario=curve["scenario"], lr=lr, n_episodes=N_EVAL, **summarize(r, a))
    print(tag, curve["scenario"], "lr", lr, "mean return", round(float(np.mean(res["ret"])), 2), flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="")
    ap.add_argument("--runs", default=TR.RUNS)
    a = ap.parse_args(argv)
    tags = a.tags.split(",") if a.tags else sorted(d for d in os.listdir(a.runs) if os.path.exists(
        os.path.join(a.runs, d, "curve.json")))
    out = os.path.join(a.runs, "eval")
    os.makedirs(out, exist_ok=True)
    for t in tags:
        with open(os.path.join(out, f"{t}.json"), "w") as f:
            json.dump(eval_row(t, a.runs), f)
    print("done", flush=True)


if __name__ == "__main__":
    main()
