"""The paper's Optimal reference: a model-aware node that knows every neighbor's protocol, its parameters and the
change times (DLMA benchmark document), here an exact belief filter followed by a myopic choice (transmit iff
P(no other transmitter) > P(exactly one)). At most one stateful random node (FW or EB) per task. All policies follow
the env.run_stream interface. Against EB-ALOHA the myopic filter is not optimal (colliding on purpose pushes the
neighbor to its longest window); `optimal_score` therefore takes, per stream, the better of the filter and the same
filter ignoring the EB node, which reaches the EB optimum `eb_mdp_value` (0.846 at W = 3, the paper's 0.845)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

import env as E
import streams as C

NB = 3        # backoff stages tracked (b <= 2)
NBO = 32      # backoff values tracked (W * 2**b <= 32)


def _stateful(task, ignore_reactive=False):
    typ = task["typ"]
    is_s = (typ == E.FW) | (typ == E.EB) & (not ignore_reactive)
    i = jnp.argmax(is_s)
    return is_s.any(), typ[i], task["W"][i], task["b"][i]


def _q_counts(task):
    q = jnp.where(task["typ"] == E.QALOHA, task["q"], 0.0)
    p0 = jnp.prod(1 - q)
    p1 = jnp.sum(q * p0 / jnp.maximum(1 - q, 1e-9))
    p1 = jnp.where(jnp.any(q >= 1.0), jnp.where(jnp.sum(q >= 1.0) == 1, jnp.prod(jnp.where(q >= 1.0, 1.0, 1 - q)), 0.0), p1)
    return jnp.array([p0, p1, jnp.maximum(1 - p0 - p1, 0.0)])


def _det(task, t):
    return jnp.sum((task["typ"] == E.TDMA) * task["mask"][jnp.arange(E.K), t % E.FRAME])


def _belief0(task, ign=False):
    has, typ, W, b = _stateful(task, ign)
    bo = jnp.arange(NBO)
    b0 = jnp.zeros((NB, NBO)).at[0].set(jnp.where(bo < W, 1.0 / W, 0.0))
    none = jnp.zeros((NB, NBO)).at[0, 1].set(1.0)              # no stateful node: never transmits
    return jnp.where(has, b0, none)


def _p_n_others(task, bel, t):
    """P(number of other transmitters = 0, 1, >=2)."""
    pm = _q_counts(task)
    d = _det(task, t)
    px = bel[:, 0].sum()
    base = jnp.array([1.0 - px, px])                            # stateful node silent / transmits
    out = jnp.zeros(3)
    for xs in range(2):
        for m in range(3):
            n = jnp.minimum(d + xs + m, 2)
            out = out.at[n].add(base[xs] * pm[m])
    return out


def _update(task, bel, t, a, o, ign=False):
    has, typ, W, bmax = _stateful(task, ign)
    pm = _q_counts(task)
    d = _det(task, t)
    # likelihood of o for x = 0 (bo > 0) and x = 1 (bo == 0)
    lik = []
    for xs in range(2):
        l = 0.0
        for m in range(3):
            n = jnp.minimum(a + d + xs + m, 2)
            l = l + pm[m] * (n == o)
        lik.append(l)
    post = bel * jnp.where(jnp.arange(NBO)[None] == 0, lik[1], lik[0])
    post = post / jnp.maximum(post.sum(), 1e-30)
    rest = post.at[:, 0].set(0.0)
    nxt = jnp.roll(rest, -1, axis=1)
    tx = post[:, 0]                                             # mass that transmitted, per stage
    c = jnp.arange(NB)
    c_new = jnp.where(typ == E.FW, 0, jnp.where(o == 1, 0, jnp.minimum(c + 1, bmax)))
    win = jnp.where(typ == E.FW, W, W * 2 ** c_new)
    spread = tx[:, None] * jnp.where(jnp.arange(NBO)[None] < win[:, None], 1.0 / win[:, None], 0.0)
    nxt = nxt + jnp.zeros((NB, NBO)).at[c_new].add(spread)
    return jnp.where(has, nxt, bel)


def optimal_policy(stream, changes, ignore_reactive=False):
    """Myopic Bayes-greedy on the exact belief: transmit iff P(no other transmitter) > P(exactly one).
    Optimal for non-reacting neighbors; a lower bound with EB (see eb_mdp_value). ignore_reactive: act as if
    the EB node were absent (it is then pushed to its longest backoff)."""
    stream = jax.tree_util.tree_map(jnp.asarray, stream)

    def pol(ps, h, r, t, new, key):
        bel = ps
        tp = jnp.maximum(t - 1, 0)
        task_p = E.take(stream, E.seg_index(changes, tp))
        task = E.take(stream, E.seg_index(changes, t))
        ap = jnp.where(h >= 3, 1, 0)
        op = jnp.where(h >= 3, h - 2, h)
        bel = jnp.where(t > 0, _update(task_p, bel, tp, ap, op, ignore_reactive), bel)
        bel = jnp.where(new | (t == 0), _belief0(task, ignore_reactive), bel)
        pn = _p_n_others(task, bel, t)
        return (pn[0] > pn[1]).astype(jnp.int32), bel
    return pol, jnp.zeros((NB, NBO))


def eb_mdp_value(W, b=2, iters=4000):
    """Average sum throughput of the optimal policy of a node that knows the model against one EB-ALOHA(W) node (relative value iteration;
    the agent sees every attempt of a single neighbor, so (stage, slots since its last attempt) is the state)."""
    S = [(c, k) for c in range(b + 1) for k in range(1, W * 2 ** c + 1)]
    idx = {s: i for i, s in enumerate(S)}
    h = np.zeros(len(S))
    g = 0.0
    for _ in range(iters):
        hn = np.zeros(len(S))
        for (c, k), i in idx.items():
            n = W * 2 ** c
            p = 1 / (n - k + 1)
            nx = idx.get((c, k + 1))
            vi = p * (1 + h[idx[(0, 1)]]) + ((1 - p) * h[nx] if nx is not None else 0)
            vt = p * h[idx[(min(c + 1, b), 1)]] + ((1 - p) * (1 + h[nx]) if nx is not None else 0)
            hn[i] = max(vi, vt)
        g = hn[0] - h[0]
        h = hn - hn[0]
    return float(g)


def optimal_score(streams, changes, T, key):
    """Per-slot dict of (n, T) arrays: the better (by stream mean reward) of the filter and the EB-ignoring filter."""
    a = C.score(lambda s_, c_: optimal_policy(s_, c_), streams, changes, T, key)
    b = C.score(lambda s_, c_: optimal_policy(s_, c_, True), streams, changes, T, key)
    better = (b["r"].mean(1) > a["r"].mean(1))[:, None]
    return {k: np.where(better, b[k], a[k]) for k in a}
