"""The paper's online learners (numpy): OMD-IWE (Exp3, eq. 11), OMD-AME (Alg. 1), OMD-OME (Alg. 2), random.

All start from the uniform strategy and learn online. OMD-OME keeps one strategy per length-k history
h = (a_{n-1}, b_{n-1}, ..., a_{n-k}, b_{n-k}) and the maximum-likelihood jammer model of eq. (16); pre-deployment history slots are a 'none' symbol.
"""
from __future__ import annotations

import numpy as np

from .env import NA, U, NpJammer, jam_index


def _sample(rng, logits):
    z = np.exp(logits - logits.max())
    c = np.cumsum(z)
    return int(np.searchsorted(c, rng.random() * c[-1], side="right")), z / c[-1]


class Random:
    def act(self, rng):
        return int(rng.integers(NA))

    def update(self, a, b, r):
        pass


class Exp3:
    def __init__(self, eta):
        self.eta, self.G = eta, np.zeros(NA)

    def act(self, rng):
        self.a, self.x = _sample(rng, -self.eta * self.G)
        return self.a

    def update(self, a, b, r):
        cost = U[a, b]                         # observed cost l_n(a_n) only (limited feedback)
        self.G[a] += cost / self.x[a]


class AME:
    def __init__(self, eta):
        self.eta, self.G = eta, np.zeros(NA)

    def act(self, rng):
        return _sample(rng, -self.eta * self.G)[0]

    def update(self, a, b, r):
        self.G += U[:, b]


class OME:
    """k: history length; mode "ab" indexes the strategy by the last k (pulse, jam) pairs, "a" by the radar's own
    last k pulses only. Per history: [cumulative cost gradient G (81), jam counts (81)]."""

    def __init__(self, eta, k, mode="ab"):
        self.eta, self.k, self.mode = eta, k, mode
        self.loc = {}
        self.hist = (-1,) * (2 * k)

    def _get(self, h):
        e = self.loc.get(h)
        if e is None:
            e = [np.zeros(NA), np.zeros(NA)]
            self.loc[h] = e
        return e

    def act(self, rng):
        self.h = self.hist
        e = self.loc.get(self.h)
        if e is None:
            return int(rng.integers(NA))
        return _sample(rng, -self.eta * e[0])[0]

    def update(self, a, b, r):
        e = self._get(self.h)
        e[1][b] += 1                            # eq. (16): counts of b following h, current pulse included
        pi = e[1] / e[1].sum()
        e[0] += U @ pi                          # OME gradient (eq. 15), OMD step (eq. 10) in cumulative form
        if self.k:
            self.hist = ((a, b) if self.mode == "ab" else (a, -1)) + self.hist[:-2]


def make(name, eta=1.0, k=2, mode="ab"):
    if name == "random":
        return Random()
    if name == "exp3":
        return Exp3(eta)
    if name == "ame":
        return AME(eta)
    if name == "ome":
        return OME(eta, k, mode)
    raise ValueError(name)


def run(jammer, learner, T, seed):
    """One deployment of T pulses. Returns rewards [T] (fraction unjammed)."""
    rng = np.random.default_rng(seed)
    jam = NpJammer(jammer, rng)
    rews = np.zeros(T, np.float32)
    for n in range(T):
        a = learner.act(rng)
        bd, r = jam.step(a)
        learner.update(a, jam_index(bd), r)
        rews[n] = r
    return rews
