"""Evaluate the trained DQN on one of the paper's fixed settings, next to the model-knowing myopic policy and the
random policy (Sec. VII, Fig. 4/6/8 and Sec. VIII-A, Fig. 9).

The evaluation worlds are the same for every policy: 16 worlds of 1000 slots per setting, world keys split from
PRNGKey(4242) over all settings of `env.paper_settings()` so that a setting's worlds do not depend on which settings
are evaluated.
"""
from __future__ import annotations

import json
import os

import jax
import jax.numpy as jnp
import numpy as np

import agents as A
import env as E
import train as TR

N_WORLDS = 16
SLOTS = 1000


def load_params(runs, tag):
    """Params of the learning rate with the best last-fifth validation reward: tree with a leading seed axis."""
    f = json.load(open(os.path.join(runs, f"train_{tag}.json")))["flat"]
    lr = max(f, key=lambda k: f[k]["last_fifth_mean"])
    z = np.load(os.path.join(runs, f"{tag}_params.npz"))
    lrs, S = [float(x) for x in z["lrs"]], int(z["seeds"])
    i = lrs.index(float(lr))
    flat = {k: z[k][i * S:(i + 1) * S] for k in z.files if "/" in k}
    return TR.unflatten_params(flat), lr


def all_worlds(key=None, n=N_WORLDS):
    """Worlds of every paper setting, n per setting (names, stacked tasks, world keys)."""
    key = jax.random.PRNGKey(4242) if key is None else key
    sett = E.paper_settings()
    names = list(sett)
    tj = TR.to_j(E.stack([sett[nm] for nm in names for _ in range(n)]))
    return names, tj, jax.random.split(key, len(names) * n)


def evaluate_setting(setting, params, T=SLOTS, n=N_WORLDS):
    """params: DQN params with a leading seed axis. Returns per-seed mean rewards and the two reference means.
    The reference policies run on the worlds of all settings at once and are sliced afterwards."""
    names, tj, ks = all_worlds(n=n)
    sl = slice(names.index(setting) * n, (names.index(setting) + 1) * n)
    sub = lambda tree: jax.tree_util.tree_map(lambda x: x[sl], tree)
    net = A.Net()
    f = jax.jit(lambda p, t_, k_: jax.vmap(lambda a_, k: A.rollout(net, p, a_, k, T, 0.0)["r"])(t_, k_))
    S = jax.tree_util.tree_leaves(params)[0].shape[0]
    r = np.stack([np.asarray(f(jax.tree_util.tree_map(lambda x: x[s], params), sub(tj), ks[sl])) for s in range(S)])
    p0 = A.init(net, jax.random.PRNGKey(0))
    rnd = np.asarray(jax.jit(jax.vmap(lambda t_, k: A.rollout(net, p0, t_, k, T, 0.0, mode="random")["r"]))(tj, ks))
    myo = np.asarray(jax.jit(jax.vmap(lambda t_, k: A.rollout(net, p0, t_, k, T, 0.0, True)["mr"]))(tj, ks))
    return dict(dqn_seed_means=r.mean(-1).mean(1).tolist(), dqn_mean=float(r.mean()),
                myopic_mean=float(myo[sl][None].mean()), random_mean=float(rnd[sl][None].mean()), n_worlds=n, slots=T)
