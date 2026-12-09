"""Jammer environments of the paper (Tables I-III), in JAX.

N = 4 channels. The jammer cycles through a table of per-channel power levels (Table I: full-power sweep, Table II:
ten-row table of random levels, Env 3: Env 1's rows followed by Env 2's rows). The radio observes the levels of all
channels in the current slot and picks (channel, MCS) for the next slot; the reward is Table III.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

N = 4
NM = 3                      # BPSK, QPSK, 16QAM (rate 1/2)
NA = N * NM                 # action a = channel * 3 + mcs
L = 14                      # stored table rows (longest period: Env 3)
LEVELS = np.array([0.0, 0.125, 0.25, 0.375, 0.5, 1.0], np.float32)
# Table III rewards, rows = level index, cols = BPSK, QPSK, 16QAM
REWARD = np.array([[0.1, 1.0, 2.0],
                   [0.1, 0.6, 1.0],
                   [0.1, 0.4, 0.2],
                   [-0.4, -0.1, -0.2],
                   [-0.8, -1.0, -1.0],
                   [-1.6, -1.8, -2.0]], np.float32)
COLLIDE = LEVELS > 0.25     # Sec. II-A: collision if interference exceeds 0.25

# Table II as level indices
ENV2 = np.array([[4, 1, 2, 0], [2, 0, 4, 3], [1, 3, 0, 4], [3, 0, 4, 2], [1, 3, 4, 2],
                 [2, 4, 1, 0], [2, 3, 4, 0], [3, 2, 1, 4], [0, 1, 3, 4], [0, 2, 1, 3]], np.int32)
ENV1 = (np.eye(N, dtype=np.int32) * 5)          # Table I: full power (level 1.0) sweep
ENV3 = np.concatenate([ENV1, ENV2])               # reading of "merging" Env 1 and Env 2: Env 1 rows then Env 2 rows


def pad(rows):
    out = np.zeros((L, N), np.int32)
    out[:len(rows)] = rows
    return out


def make_task(tbl, P, ph=0):
    """A jammer: cyclic table `tbl` (padded to L rows) with period P and start phase ph."""
    return dict(tbl=jnp.asarray(tbl, jnp.int32), P=jnp.int32(P), ph=jnp.int32(ph))


def paper_task(k, ph=0):
    """k = 1, 2, 3: the paper's Env 1, Env 2, Env 3."""
    rows = {1: ENV1, 2: ENV2, 3: ENV3}[k]
    return make_task(pad(rows), len(rows), ph)


def levels(task, s):
    """Level indices [N] in slot s."""
    return task["tbl"][(task["ph"] + s) % task["P"]]


def reset(task):
    lv = levels(task, jnp.int32(0))
    return dict(s=jnp.int32(0), lv=lv), jnp.asarray(LEVELS)[lv]


def step(task, st, a):
    """Radio transmits in slot s+1 with action a. Returns (state, obs of slot s+1, reward, collision)."""
    ch, m = a // NM, a % NM
    s = st["s"] + 1
    lv = levels(task, s)
    li = lv[ch]
    r = jnp.asarray(REWARD)[li, m]
    col = jnp.asarray(COLLIDE)[li]
    return dict(s=s, lv=lv), jnp.asarray(LEVELS)[lv], r, col


def rollout(task, key, policy, T):
    """policy(obs, key) -> action. Fixed-length episode of T decisions."""
    st, obs = reset(task)

    def f(c, k):
        st, obs = c
        a = policy(obs, k)
        st2, obs2, r, col = step(task, st, a)
        return (st2, obs2), dict(obs=obs, a=a, r=r, col=col, lv=st2["lv"])
    return jax.lax.scan(f, (st, obs), jax.random.split(key, T))[1]


def game_over_metric(r, col):
    """Paper's rule applied post hoc: the episode ends at the first slot with 3 collisions in the last 10.
    Returns (mean reward up to and including that slot, number of slots played)."""
    c = jnp.cumsum(col.astype(jnp.int32))
    T = r.shape[0]
    win = c - jnp.concatenate([jnp.zeros(10, jnp.int32), c])[:T]
    over = win >= 3
    end = jnp.where(over.any(), jnp.argmax(over) + 1, T)
    m = jnp.arange(T) < end
    return (r * m).sum() / end, end
