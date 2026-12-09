"""Slotted single-channel multiple access with hidden neighbor protocols, pure JAX (the setting of the paper and of
the DLMA baseline it builds on).

One agent decides each slot whether to transmit; up to K existing nodes run protocols it does not know: q-ALOHA,
FW-ALOHA, EB-ALOHA and TDMA. The access point reports o = 0 (idle), 1 (exactly one transmission) or 2 (collision).
Neighbor rules follow the DLMA author code (codes/FNN/agent+*/environment.py); with several neighbors a node's packet
succeeds iff it is the only transmitter.

A task is a dict of per-neighbor arrays (leading axis K); a stream is a stack of tasks plus change slots.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

K = 3          # neighbor slots per task
FRAME = 10     # TDMA frame length (slots)
NONE, TDMA, QALOHA, FW, EB = range(5)
TYPES = ["none", "tdma", "q", "fw", "eb"]


def blank_neighbor():
    return dict(typ=NONE, mask=np.zeros(FRAME, np.int32), q=0.0, W=1, b=2)


def neighbor(kind, **kw):
    n = blank_neighbor()
    n["typ"] = TYPES.index(kind)
    if kind == "tdma":
        m = np.zeros(FRAME, np.int32)
        m[list(kw["slots"])] = 1
        n.update(mask=m)
    for k in ("q", "W", "b"):
        if k in kw:
            n[k] = kw[k]
    return n


def make_task(neighbors):
    """neighbors: list of dicts from `neighbor` (at most K)."""
    assert len(neighbors) <= K
    ns = list(neighbors) + [blank_neighbor() for _ in range(K - len(neighbors))]
    t = {k: np.array([n[k] for n in ns]) for k in ns[0]}
    t["typ"] = t["typ"].astype(np.int32)
    for k in ("W", "b"):
        t[k] = t[k].astype(np.int32)
    t["q"] = t["q"].astype(np.float32)
    return t


def stack(tasks):
    return {k: np.stack([t[k] for t in tasks]) for k in tasks[0]}


def take(tree, i):
    return jax.tree_util.tree_map(lambda x: x[i], tree)


# ----------------------------------------------------------------------------- dynamics
def _tdma_x(task, t):
    return task["mask"][jnp.arange(K), t % FRAME]


def init_state(task, t, u):
    """Fresh neighbors at global slot t; u (K,) uniforms."""
    typ = task["typ"]
    bo = jnp.floor(u * task["W"]).astype(jnp.int32)
    xq = (u < task["q"]).astype(jnp.int32)
    x = jnp.select([typ == TDMA, typ == QALOHA, (typ == FW) | (typ == EB)],
                   [_tdma_x(task, t), xq, (bo == 0).astype(jnp.int32)], 0)
    z = jnp.zeros(K, jnp.int32)
    return dict(t=jnp.int32(t), x=x, bo=bo, cnt=z)


def outcome(st, a):
    n = a + st["x"].sum()
    return jnp.minimum(n, 2), n


def obs_index(a, o):
    return jnp.where(a == 1, 2 + o, o)       # (0,0)=0 (0,1)=1 (0,2)=2 (1,1)=3 (1,2)=4


def step_u(task, st, a, u):
    """Advance one slot with given uniforms u (K,). Returns st', o, info."""
    typ, x = task["typ"], st["x"]
    o, n = outcome(st, a)
    sole = n == 1
    t1 = st["t"] + 1
    # EB backoff stage: reset on own success, grow on own collision, capped at b
    cnt = jnp.where(x == 1, jnp.where(sole, 0, st["cnt"] + 1), st["cnt"])
    cnt = jnp.minimum(cnt, task["b"])
    win = jnp.where(typ == FW, task["W"], task["W"] * (2 ** cnt))
    bo = st["bo"] - 1
    bo = jnp.where(bo < 0, jnp.floor(u * win).astype(jnp.int32), bo)
    xq = (u < task["q"]).astype(jnp.int32)
    xt = _tdma_x(task, t1)
    x1 = jnp.select([typ == TDMA, typ == QALOHA, (typ == FW) | (typ == EB)],
                    [xt, xq, (bo == 0).astype(jnp.int32)], 0)
    st1 = dict(t=t1, x=x1, bo=bo, cnt=cnt)
    info = dict(succ_agent=(a == 1) & sole, succ_other=(a == 0) & sole, nx=x.sum())
    return st1, o, info


def step(task, st, a, key):
    return step_u(task, st, a, jax.random.uniform(key, (K,)))


def reward(o):
    """Sum-throughput reward (nu = 0)."""
    return (o == 1).astype(jnp.float32)


# ----------------------------------------------------------------------------- streams
def seg_index(changes, t):
    """changes (S,) sorted start slots of segments 1.. (segment 0 starts at 0); padded with a huge value."""
    return jnp.sum(t >= changes)


def run_stream(policy, pstate0, stream, changes, T, key):
    """policy(pstate, hidx_prev, r_prev, t, seg_changed, key) -> (a, pstate). stream: stacked tasks (S, ...).
    Returns per-slot a, o, r, succ_agent, succ_other, seg."""
    stream = jax.tree_util.tree_map(jnp.asarray, stream)
    k0, key = jax.random.split(key)
    task0 = take(stream, 0)
    st = init_state(task0, 0, jax.random.uniform(k0, (K,)))

    def body(c, t):
        st, ps, hprev, rprev, segp, key = c
        key, k1, k2, k3 = jax.random.split(key, 4)
        seg = seg_index(changes, t)
        task = take(stream, seg)
        newseg = seg != segp
        st = jax.tree_util.tree_map(lambda a_, b_: jnp.where(newseg, a_, b_),
                                    init_state(task, t, jax.random.uniform(k3, (K,))), st)
        a, ps = policy(ps, hprev, rprev, t, newseg, k1)
        st, o, info = step(task, st, a, k2)
        r = reward(o)
        h = obs_index(a, o)
        out = dict(a=a.astype(jnp.int8), o=o.astype(jnp.int8), r=r, sa=info["succ_agent"], so=info["succ_other"],
                   seg=seg.astype(jnp.int16))
        return (st, ps, h, r, seg, key), out

    c0 = (st, pstate0, jnp.int32(0), jnp.float32(0.0), jnp.int32(0), key)
    return jax.lax.scan(body, c0, jnp.arange(T))[1]


# ----------------------------------------------------------------------------- the paper's settings
# TDMA(X): X occupied slots of a 10-slot frame (DLMA supplementary, Part 1; the paper's Optimal lines in Fig. 5 match
# this reading, e.g. TDMA(3)+q(0.6) -> 0.3*0.4 + 0.7*0.6 = 0.54). Slot positions: the DLMA code's case X.1 patterns.
DLMA_CASE1 = {1: [0], 2: [1, 7], 3: [0, 3, 6], 4: [0, 2, 3, 6], 5: [0, 2, 4, 6, 8], 6: [0, 1, 2, 3, 4, 5],
              7: [0, 1, 2, 3, 4, 5, 6], 8: [0, 2, 3, 4, 5, 6, 7, 9], 9: [0, 1, 2, 3, 5, 6, 7, 8, 9]}


def tdma(X):
    return neighbor("tdma", slots=DLMA_CASE1[X])


def paper_tasks():
    """The eight training tasks (Sec. V-B) and the six test tasks (Sec. V-C, Fig. 5)."""
    tr = {f"TDMA({x})": make_task([tdma(x)]) for x in (1, 5, 9)}
    tr.update({f"q-ALOHA({q})": make_task([neighbor("q", q=q)]) for q in (0.1, 0.7)})
    tr.update({f"FW-ALOHA({w})": make_task([neighbor("fw", W=w)]) for w in (3, 4)})
    tr["EB-ALOHA(2)"] = make_task([neighbor("eb", W=2, b=2)])
    te = {"TDMA(4)": make_task([tdma(4)]), "q-ALOHA(0.8)": make_task([neighbor("q", q=0.8)]),
          "FW-ALOHA(2)": make_task([neighbor("fw", W=2)]), "EB-ALOHA(3)": make_task([neighbor("eb", W=3, b=2)]),
          "TDMA(2)+q-ALOHA(0.1)": make_task([tdma(2), neighbor("q", q=0.1)]),
          "TDMA(3)+q-ALOHA(0.6)": make_task([tdma(3), neighbor("q", q=0.6)])}
    return tr, te


def paper_dynamic():
    """Fig. 6: TDMA(4) -> TDMA(2)+q(0.1) -> TDMA(3)+q(0.2) -> FW(2), changes every 2000 slots."""
    seq = [make_task([tdma(4)]), make_task([tdma(2), neighbor("q", q=0.1)]),
           make_task([tdma(3), neighbor("q", q=0.2)]), make_task([neighbor("fw", W=2)])]
    return stack(seq), np.array([2000, 4000, 6000], np.int32)
