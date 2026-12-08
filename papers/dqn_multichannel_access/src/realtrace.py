"""Real-data trace (Wang Sec. VIII-B): the authors' Tutornet measurements, 5200 slots x 16 channels.

The paper drops the 8 channels that are "significantly better" than the others and uses the remaining 8. It does not
name them; here the 8 channels with the highest good rate are dropped. The trace file has no legend: values are read
as 1 = good (`invert=False`), and the opposite reading (`invert=True`) is reported as a sensitivity check. The 8 used
channels are channels 0..7 of the 16-channel network; channels 8..15 are always bad. The first 60 % of the slots are
the training window and the last 40 % the test window (disjoint in time; the paper trains and evaluates on the same
trace).
The data file is not shipped: `sh scripts/official/setup.sh` downloads it to external/data/ (or set TRACE_CSV).
"""
from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np
import optax

import agents as A
import env as E

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.environ.get("TRACE_CSV", os.path.join(HERE, "..", "external", "data", "real_data_trace.csv"))


def windows_from_stream(sa, so, idx):
    """sa, so (L,) stream; idx (B,) slot -> input at slot idx (last WIN slots before it)."""
    j = idx[:, None] - 1 - jnp.arange(E.WIN)[None]
    valid = j >= 0
    jj = jnp.maximum(j, 0)
    V = jax.vmap(jax.vmap(E.obs_vec))(sa[jj], so[jj], valid)
    return V.reshape(idx.shape[0], -1)


def load(invert=False, path=None):
    d = np.loadtxt(path or CSV, delimiter=",", skiprows=1)[:, 1:].astype(bool)
    if invert:
        d = ~d
    keep = np.sort(np.argsort(d.mean(0))[:8])          # drop the 8 best channels
    m = np.zeros((d.shape[0], E.N), bool)
    m[:, :8] = d[:, keep]
    L = d.shape[0]
    cut = int(0.6 * L)
    return m[:cut], m[cut:], keep


def rollout(net, p, tr, mode="net", key=None, eps=0.0):
    """Greedy (or random) policy on a fixed mask sequence tr (L, N). Returns rewards (L,)."""
    key = jax.random.PRNGKey(0) if key is None else key

    def body(c, x):
        W, key = c
        gm = x
        key, k1, k2 = jax.random.split(key, 3)
        q = A.apply(net, p, W.reshape(-1))
        a = jnp.argmax(q)
        a = jnp.where(jax.random.uniform(k1) < eps, jax.random.randint(k2, (), 0, E.N), a)
        if mode == "random":
            a = jax.random.randint(k2, (), 0, E.N)
        o = gm[a]
        r = jnp.where(o, 1.0, -1.0)
        W = jnp.concatenate([E.obs_vec(a, o)[None], W[:-1]])
        return (W, key), r
    return jax.lax.scan(body, (jnp.zeros((E.WIN, E.N)), key), jnp.asarray(tr))[1]


def train_dqn(tr, key, epochs=20, lr=1e-4, eps=0.1, gamma=0.9, target_period=200):
    """The paper's DQN (Table I) trained online on the train window, looped `epochs` times; one gradient step per slot."""
    net = A.Net()
    tr = jnp.asarray(tr)
    Ltr = tr.shape[0]
    L = Ltr * epochs
    opt = optax.chain(optax.clip_by_global_norm(10.0), optax.adam(lr))
    p = A.init(net, key)

    def qf(pp, x):
        return A.apply(net, pp, x)

    def loss(pp, pt, sa, so, idx):
        x = windows_from_stream(sa, so, idx)
        xn = windows_from_stream(sa, so, idx + 1)
        q, qn, qt = qf(pp, x), qf(pp, xn), qf(pt, xn)
        r = jnp.where(so[idx], 1.0, -1.0)
        y = r + gamma * jnp.take_along_axis(qt, jnp.argmax(qn, -1)[:, None], 1)[:, 0]
        qa = jnp.take_along_axis(q, sa[idx].astype(jnp.int32)[:, None], 1)[:, 0]
        return jnp.mean((qa - jax.lax.stop_gradient(y)) ** 2)

    def body(c, t):
        p, pt, os_, sa, so, key = c
        key, k1, k2, k3 = jax.random.split(key, 4)
        x = windows_from_stream(sa, so, t[None])[0]
        a = jnp.where(jax.random.uniform(k1) < eps, jax.random.randint(k2, (), 0, E.N), jnp.argmax(qf(p, x)))
        o = tr[t % Ltr][a]
        sa, so = sa.at[t].set(a.astype(jnp.int8)), so.at[t].set(o)
        idx = jax.random.randint(k3, (32,), 0, jnp.maximum(t, 1))
        g = jax.grad(loss)(p, pt, sa, so, idx)
        u, os2 = opt.update(g, os_, p)
        ok = t >= 32
        p2 = jax.tree_util.tree_map(lambda a_, b_: jnp.where(ok, a_, b_), optax.apply_updates(p, u), p)
        os2 = jax.tree_util.tree_map(lambda a_, b_: jnp.where(ok, a_, b_), os2, os_)
        pt = jax.tree_util.tree_map(lambda a_, b_: jnp.where(t % target_period == 0, a_, b_), p2, pt)
        return (p2, pt, os2, sa, so, key), jnp.where(o, 1.0, -1.0)

    c0 = (p, p, opt.init(p), jnp.zeros(L, jnp.int8), jnp.zeros(L, bool), key)
    (p, *_), rs = jax.lax.scan(body, c0, jnp.arange(L))
    return p, rs


def discounted(r, gamma=0.9, horizon=100):
    """Mean over start slots of the gamma-discounted sum of the next rewards."""
    r = np.asarray(r)
    w = gamma ** np.arange(horizon)
    return float(np.mean([np.dot(w[: len(r) - s], r[s:s + horizon]) for s in range(len(r) - horizon)]))
