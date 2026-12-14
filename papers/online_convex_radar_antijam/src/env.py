"""Subpulse frequency-agile radar against a DRFM jammer (Liu, Pu, Li, Luo 2026, arXiv 2604.11016).

One pulse = M = 4 subpulses, each on one of L = 3 frequencies (81 radar actions). After each pulse the radar
observes the jammer's frequency on every subpulse; a subpulse is jammed when the two coincide (eq. 4).
Reward = fraction of unjammed subpulses, an affine map of the paper's eq. (5) cost; SINR in dB is reported.

The paper's three jammers (a jammer is a dict, see `jammers.paper_jammer`):
  0 STAT   stationary mixed strategy over jam patterns (Sec. V-B)
  1 SMSP   deterministic copy map: jam[m] = a_{n-d_m}[p_m]   (Sec. V-C: d = (2,2,1,1), p = (0,2,0,2))
  2 SNJ    jams the most common frequency of the last D pulses w.p. p, else the second (D = 2, p = 0.7)
`jam_j` / `step_j` are the JAX versions, `NpJammer` the numpy one used by the online learners.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

M, L = 4, 3
NA = L ** M
HMAX = 3                     # jammer memory buffer (pulses); the paper's jammers read at most the last 2
POW = np.array([L ** (M - 1 - m) for m in range(M)])
DIGITS = np.array([[(a // POW[m]) % L for m in range(M)] for a in range(NA)], np.int32)   # [81, 4]

# SINR calibration (README): unjammed 3.35 dB (paper p. 10), uniform-random level 2.0 dB (Fig. 9)
S_U = 10 ** 0.335
S_J = 3 * 10 ** 0.2 - 2 * S_U
THRESH_DB = 3.0


def sinr_db(r):
    return 10 * np.log10(S_J + (S_U - S_J) * np.asarray(r))


# ---------------------------------------------------------------- jammer (JAX)
def jam_j(J, hist, key):
    """J: jammer dict (scalars/arrays); hist [HMAX, M] radar digits, hist[0] = previous pulse.
    Returns jam digits [M]."""
    k1, k2 = jax.random.split(key)
    stat = jnp.asarray(DIGITS)[jax.random.choice(k1, NA, p=J["stat_p"])]
    smsp = hist[J["smsp_d"] - 1, J["smsp_p"]]
    w = (jnp.arange(HMAX) < J["snj_D"]).astype(jnp.float32)
    cnt = jnp.einsum("h,hmf->f", w, jax.nn.one_hot(hist, L)) - 1e-3 * jnp.arange(L)   # ties -> lower index
    f1 = jnp.argmax(cnt)
    f2 = jnp.argmax(jnp.where(jnp.arange(L) == f1, -1e9, cnt))
    snj = jnp.full((M,), jnp.where(jax.random.uniform(k2) < J["snj_p"], f1, f2))
    return jnp.select([J["kind"] == 0, J["kind"] == 1, J["kind"] == 2], [stat, smsp, snj]).astype(jnp.int32)


def step_j(J, hist, a, key):
    """a: radar action index. Returns (new_hist, jam digits, reward)."""
    ad = jnp.asarray(DIGITS)[a]
    b = jam_j(J, hist, key)
    r = jnp.mean((ad != b).astype(jnp.float32))
    hist = jnp.concatenate([ad[None], hist[:-1]], 0)
    return hist, b, r


# ---------------------------------------------------------------- jammer (numpy mirror, for the online tabular learners)
class NpJammer:
    def __init__(self, J, rng):
        self.J = jax.tree_util.tree_map(np.asarray, J)
        self.rng = rng
        self.hist = rng.integers(0, L, (HMAX, M))

    def step(self, a):
        J = self.J
        ad = DIGITS[a]
        k = int(J["kind"])
        if k == 0:
            b = DIGITS[self.rng.choice(NA, p=J["stat_p"] / J["stat_p"].sum())]
        elif k == 1:
            b = self.hist[J["smsp_d"] - 1, J["smsp_p"]]
        else:
            D = int(J["snj_D"])
            cnt = np.bincount(self.hist[:D].ravel(), minlength=L) - 1e-3 * np.arange(L)
            f1 = int(np.argmax(cnt))
            c2 = cnt.copy()
            c2[f1] = -1e9
            f2 = int(np.argmax(c2))
            b = np.full(M, f1 if self.rng.random() < J["snj_p"] else f2)
        b = np.asarray(b, np.int64)
        r = float(np.mean(ad != b))
        self.hist = np.concatenate([ad[None], self.hist[:-1]], 0)
        return b, r


def jam_index(b):
    return int(np.dot(b, POW))


# cost matrix U[a, b] = (c - SINR)/c, Definition 3, c = unjammed SINR: (1 - S_J/S_U) * fraction jammed
U = (1 - S_J / S_U) * (DIGITS[:, None, :] == DIGITS[None, :, :]).mean(-1).astype(np.float64)      # [81, 81]
