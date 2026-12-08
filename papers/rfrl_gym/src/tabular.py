"""Tabular epsilon-greedy Q-learning on the observation vector, the learner of the testbed paper (it used MushroomRL's
Q-learning; alpha, gamma and epsilon are not stated there). The state is a hash of the integer observation vector into
65,536 slots (collisions are negligible); ties between equal Q-values are broken at random, Q starts at 0."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import agents as AG
import env as E

TAB = 1 << 16
_MUL = np.array([2654435761, 2246822519, 3266489917, 668265263, 374761393, 3550635116, 1103515245, 12345,
                 2147483647, 1597334677, 805306457, 3080000003, 2971215073, 1000000007, 998244353, 1234567891],
                np.uint32)


def tab_state(tk, true):
    o = E.observe(tk, true).astype(jnp.uint32) + 1
    h = (o * jnp.asarray(_MUL)).sum(-1)
    h = h ^ (h >> 15)
    return (h * jnp.uint32(2246822519) >> 16) % TAB


def tab_act(Q, s, mask, key, eps):
    q = jnp.where(mask, Q[s], -1e9)
    k1, k2, k3 = jax.random.split(key, 3)
    best = jax.random.categorical(k1, jnp.where(q >= q.max() - 1e-9, 0.0, -1e9))     # random tie-break
    rnd = jax.random.categorical(k2, jnp.where(mask, 0.0, -1e9))
    return jnp.where(jax.random.uniform(k3) < eps, rnd, best)


def tabq_train(tk, key, alpha, n_ep, eps, gamma, T):
    """One agent, one scenario: n_ep episodes of online Q-learning. Returns the Q table and, per episode, the
    training return and the return of a greedy evaluation episode played BEFORE that training episode."""
    mask = AG.action_mask(tk)
    Q = jnp.zeros((TAB, AG.A_DIM))

    def episode(Q, k):
        k0, k, ke = jax.random.split(k, 3)
        ev = tabq_eval(Q, tk, ke, T)[0].sum()
        st, true = E.reset(tk, k0)

        def f(c, kk):
            Q, st, true = c
            k1, k2 = jax.random.split(kk)
            s = tab_state(tk, true)
            a = tab_act(Q, s, mask, k1, eps)
            st, true2, r, _ = E.step(tk, st, a - 1, k2)
            s2 = tab_state(tk, true2)
            tgt = r + gamma * jnp.where(mask, Q[s2], -1e9).max()
            Q = Q.at[s, a].add(alpha * (tgt - Q[s, a]))
            return (Q, st, true2), r
        (Q, _, _), rs = jax.lax.scan(f, (Q, st, true), jax.random.split(k, T))
        return Q, (rs.sum(), ev)
    return jax.lax.scan(episode, Q, jax.random.split(key, n_ep))


def tabq_eval(Q, tk, key, T):
    """One greedy episode -> (rewards [T], channels [T], -1 = no transmission)."""
    mask = AG.action_mask(tk)
    k0, k = jax.random.split(key)
    st, true = E.reset(tk, k0)

    def f(c, kk):
        st, true = c
        k1, k2 = jax.random.split(kk)
        a = tab_act(Q, tab_state(tk, true), mask, k1, 0.0)
        st, true2, r, _ = E.step(tk, st, a - 1, k2)
        return (st, true2), (r, a - 1)
    return jax.lax.scan(f, (st, true), jax.random.split(k, T))[1]
