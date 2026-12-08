"""The published DQN and rollouts.

Wang et al. Sec. VII-A, Table I: the input is the last M = N observation vectors (N x N = 256 values), two hidden
layers of 200 ReLU units, N linear outputs (one Q-value per channel).
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

import env as E

H = 200


@dataclass(frozen=True)
class Net:
    hidden: tuple = (H, H)

    @property
    def in_dim(self):
        return E.WIN * E.N


def _dense(k, i, o):
    lim = np.sqrt(6.0 / (i + o))
    return dict(w=jax.random.uniform(k, (i, o), minval=-lim, maxval=lim), b=jnp.zeros(o))


def init(net: Net, key):
    ks = jax.random.split(key, 8)
    p, d = {}, net.in_dim
    for i, h in enumerate(net.hidden):
        p[f"l{i}"] = _dense(ks[i], d, h)
        d = h
    p["out"] = _dense(ks[6], d, E.N)
    return p


def apply(net: Net, p, x):
    """x (..., in_dim) -> q (..., N)."""
    for i in range(len(net.hidden)):
        x = jax.nn.relu(x @ p[f"l{i}"]["w"] + p[f"l{i}"]["b"])
    return x @ p["out"]["w"] + p["out"]["b"]


# ----------------------------------------------------------------------------- features
def seq_feats(a, o):
    """a, o (T,) of one trial -> X (T+1, in_dim); X[t] uses slots 0..t-1 only."""
    T = a.shape[0]
    V = jax.vmap(E.obs_vec)(a, o)                                   # (T, N)
    Vp = jnp.concatenate([jnp.zeros((E.WIN, E.N)), V])              # Vp[s + WIN] = V[s]
    t = jnp.arange(T + 1)
    idx = t[:, None] + E.WIN - 1 - jnp.arange(E.WIN)[None]          # newest first
    W = Vp[idx]                                                     # (T+1, WIN, N)
    return W.reshape(T + 1, -1)


# ----------------------------------------------------------------------------- rollout
def rollout(net: Net, p, task, key, T, eps, with_myopic=False, mode="net"):
    """One environment, T slots. mode "net": epsilon-greedy on the Q-network; "random": uniform channel.
    Returns dict a, o, r (T,) [+ mr: reward of the model-knowing myopic policy run on the same world]."""
    k0, key = jax.random.split(key)
    st = E.init_state(task, k0)
    W = jnp.zeros((E.WIN, E.N))
    g = E.myopic_init(task)
    gst = st

    def body(c, t):
        st, W, key, g, gst = c
        key, k1, k2, k3, k4, k5 = jax.random.split(key, 6)
        q = apply(net, p, W.reshape(-1))
        a = jnp.where(jax.random.uniform(k1) < eps, jax.random.randint(k2, (), 0, E.N), jnp.argmax(q))
        if mode == "random":
            a = jax.random.randint(k2, (), 0, E.N)
        st2, o, r, gm = E.step(task, st, a, k3)
        W = jnp.concatenate([E.obs_vec(a, o)[None], W[:-1]])
        out = dict(a=a.astype(jnp.int8), o=o, r=r)
        if with_myopic:   # the myopic policy runs its own copy of the same world (same key stream)
            ga = jnp.argmax(E.myopic_pgood(task, g))
            gst2, go, gr, _ = E.step(task, gst, ga, k3)
            g = E.myopic_update(task, g, ga, go)
            gst = gst2
            out["mr"] = gr
        return (st2, W, key, g, gst), out

    _, out = jax.lax.scan(body, (st, W, key, g, gst), jnp.arange(T))
    return out
