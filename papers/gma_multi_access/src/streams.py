"""Evaluation streams and a vmapped scorer for policies that follow the env.run_stream interface."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import env as E

BIG = 10 ** 9


def to_j(d):
    return jax.tree_util.tree_map(jnp.asarray, d)


def stationary(tasks, nseg=4):
    """One task per stream; padded to nseg identical segments with no change."""
    n = tasks["typ"].shape[0]
    s = {k: np.repeat(v[:, None], nseg, 1) for k, v in tasks.items()}
    return s, np.full((n, nseg - 1), BIG, np.int32)


def score(make_policy, streams, changes, T, key, chunk=64):
    """make_policy(stream, changes) -> (pol, p0). Returns per-slot dict of (n, T) arrays (r, a, sa, so)."""
    streams, changes = to_j(streams), jnp.asarray(changes)

    def one(s, c, k):
        pol, p0 = make_policy(s, c)
        out = E.run_stream(pol, p0, s, c, T, k)
        return dict(r=out["r"], a=out["a"], sa=out["sa"], so=out["so"], o=out["o"])

    f = jax.jit(jax.vmap(one))
    n = changes.shape[0]
    keys = jax.random.split(key, n)
    outs = []
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)
        outs.append(jax.device_get(f(jax.tree_util.tree_map(lambda x: x[sl], streams), changes[sl], keys[sl])))
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}
