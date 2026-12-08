"""Dynamic multichannel access (Wang, Liu, Gomes & Krishnamachari 2018), JAX.

N channels, each good (1) or bad (0) per slot. The user picks one channel per slot, observes only that channel and
gets reward +1 if it is good, -1 otherwise (Sec. III). Two channel models from the paper:

  TABLE  fixed-pattern switching (Sec. VI, Eq. 10): a hidden state k in {0..K-1} moves k -> k+1 (mod K) with
         probability p and stays otherwise. Channel n is good iff M[k, n]. Disjoint subsets M[k] are the settings of
         Sec. VII-B/C/D.
  CORR   perfectly correlated channels (Sec. VIII-A): 2-3 independent two-state channels with p11 = p00 = q; every
         other channel is an exact copy (rho = +1) or the exact complement (rho = -1) of its group's independent
         channel.

`paper_settings()` lists the fixed settings used in the paper's experiments. The reference policy (`myopic_*`) is the
user who knows the model: it keeps a belief over the hidden state and plays the channel most likely to be good. On
fixed-pattern switching with disjoint subsets it equals Theorem 1's optimal policy (Algorithms 1 and 2); on the
correlated channels it is the paper's Myopic policy.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

N = 16          # channels (Sec. VII)
KMAX = 16       # max table states
NIND = 3        # max independent channels (CORR)


# ----------------------------------------------------------------------------- task containers (dict of arrays)
def table_task(M, K, p):
    """M: (K, N) bool good masks in activation order."""
    Mf = np.zeros((KMAX, N), bool)
    Mf[:K] = np.asarray(M, bool)[:K]
    return dict(fam=np.int32(0), M=Mf, K=np.int32(K), p=np.float32(p),
                grp=np.zeros(N, np.int32), neg=np.zeros(N, bool), nind=np.int32(2), q=np.float32(0.5))


def corr_task(grp, neg, nind, q):
    return dict(fam=np.int32(1), M=np.zeros((KMAX, N), bool), K=np.int32(1), p=np.float32(0.0),
                grp=np.asarray(grp, np.int32), neg=np.asarray(neg, bool), nind=np.int32(nind), q=np.float32(q))


def subsets_to_M(subsets):
    M = np.zeros((len(subsets), N), bool)
    for i, s in enumerate(subsets):
        M[i, list(s)] = True
    return M


def stack(tasks):
    return {k: np.stack([t[k] for t in tasks]) for k in tasks[0]}


# ----------------------------------------------------------------------------- dynamics
def good_mask(task, st):
    tab = task["M"][st["k"]]
    corr = jnp.logical_xor(st["x"][task["grp"]], task["neg"])
    return jnp.where(task["fam"] == 0, tab, corr)


def init_state(task, key):
    k1, k2 = jax.random.split(key)
    return dict(k=jax.random.randint(k1, (), 0, jnp.maximum(task["K"], 1)),
                x=jax.random.bernoulli(k2, 0.5, (NIND,)))


def step(task, st, a, key):
    """Observe channel a in the current slot, then evolve. Returns (st', o, r, gm) with gm the full good mask."""
    _, k2, k3 = jax.random.split(key, 3)
    gm = good_mask(task, st)
    o = gm[a]
    r = jnp.where(o, 1.0, -1.0)
    adv = jax.random.bernoulli(k2, task["p"])
    k = jnp.where(adv, (st["k"] + 1) % jnp.maximum(task["K"], 1), st["k"])
    flip = jax.random.bernoulli(k3, 1.0 - task["q"], (NIND,))
    x = jnp.logical_xor(st["x"], flip)
    return dict(k=k, x=x), o, r, gm


# ----------------------------------------------------------------------------- the paper's settings
def paper_settings():
    """Wang et al. fixed settings (the authors' channel-model file `simulation_channel_model`)."""
    out = {}
    rr = [[i] for i in range(16)]
    for p in (0.75, 0.8, 0.85, 0.9, 0.95):                                   # Sec. VII-B, Fig. 4
        out[f"VIIB_rr_p{p}"] = table_task(subsets_to_M(rr), 16, p)
    arb = [list(range(16)),
           [0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15],
           [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 4, 10, 5, 11],
           [0, 9, 1, 10, 2, 11, 3, 12, 4, 13, 5, 14, 6, 15, 7, 8],
           [0, 12, 1, 13, 2, 14, 3, 15, 4, 11, 5, 10, 6, 9, 8, 7],
           [13, 9, 11, 8, 10, 7, 12, 2, 15, 6, 3, 14, 0, 5, 4, 1],
           [1, 12, 7, 9, 4, 10, 13, 8, 11, 0, 6, 2, 5, 15, 3, 14],
           [14, 6, 3, 0, 9, 15, 10, 5, 11, 4, 2, 8, 12, 1, 7, 13]]
    for i, o in enumerate(arb):                                              # Sec. VII-C, Fig. 6
        out[f"VIIC_arb{i}"] = table_task(subsets_to_M([[c] for c in o]), 16, 0.9)
    for g in (1, 2, 4, 8):                                                   # Sec. VII-D, Fig. 8
        out[f"VIID_rr_g{g}"] = table_task(subsets_to_M([list(range(i, i + g)) for i in range(0, 16, g)]), 16 // g, 0.9)
        o = arb[5]
        out[f"VIID_arb_g{g}"] = table_task(subsets_to_M([o[i:i + g] for i in range(0, 16, g)]), 16 // g, 0.9)
    sets = [[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14], [15]],
            [[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]],
            [[0, 1, 7, 9], [2, 5, 8, 10], [3, 4, 6, 11, 12, 13, 14, 15]]]
    for sgn in ("pos", "neg"):                                               # Sec. VIII-A, Fig. 9
        for i, S in enumerate(sets):
            grp = np.zeros(N, np.int32)
            neg = np.zeros(N, bool)
            for j, s in enumerate(S):
                grp[s] = j
                if sgn == "neg":
                    neg[s[1:]] = True       # the first channel of each set is the independent one
            out[f"VIIIA_{sgn}{i}"] = corr_task(grp, neg, len(S), 0.8)
    return out


# ----------------------------------------------------------------------------- reference policy (knows the model)
def myopic_init(task):
    K = jnp.maximum(task["K"], 1)
    b = jnp.where(jnp.arange(KMAX) < K, 1.0 / K, 0.0)
    return dict(b=b, bx=jnp.full(NIND, 0.5))


def myopic_pgood(task, g):
    """(N,) P(channel good) under the known model."""
    tab = g["b"] @ task["M"].astype(jnp.float32)
    px = g["bx"][task["grp"]]
    corr = jnp.where(task["neg"], 1 - px, px)
    return jnp.where(task["fam"] == 0, tab, corr)


def myopic_update(task, g, a, o):
    # table belief
    lik1 = task["M"][:, a].astype(jnp.float32)
    lik = jnp.where(o, lik1, 1 - lik1)
    b = g["b"] * lik
    b = b / jnp.maximum(b.sum(), 1e-12)
    K = jnp.maximum(task["K"], 1)
    idx = jnp.arange(KMAX)
    shifted = b[(idx - 1) % K] * (idx < K)
    b = (1 - task["p"]) * b + task["p"] * shifted
    # corr belief
    j = task["grp"][a]
    bj = g["bx"][j]
    p1 = jnp.where(task["neg"][a], 0.0, 1.0)    # P(o=1 | x_j = 1)
    p0 = jnp.where(task["neg"][a], 1.0, 0.0)    # P(o=1 | x_j = 0)
    l1 = jnp.where(o, p1, 1 - p1)
    l0 = jnp.where(o, p0, 1 - p0)
    post = bj * l1 / jnp.maximum(bj * l1 + (1 - bj) * l0, 1e-12)
    bx = g["bx"].at[j].set(post)
    bx = task["q"] * bx + (1 - task["q"]) * (1 - bx)
    return dict(b=b, bx=bx)


# ----------------------------------------------------------------------------- input features (DQN state)
def obs_vec(a, o, valid=True):
    """Sec. VII-A: length-N vector, +1 / -1 at the chosen channel if good / bad, 0 elsewhere."""
    return jnp.where(valid, jax.nn.one_hot(a, N) * jnp.where(o, 1.0, -1.0), 0.0)


WIN = N   # M = N past slots (Sec. VII-A)
