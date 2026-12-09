"""Record slot-by-slot traces of the DLMA authors' neighbor environments (their files, unmodified) for tests/test_env.py.

For every case: the agent actions, the uniform each step drew from numpy's global generator, and the authors' outputs
(observation, the two rewards) and neighbor state (intent x, backoff counter, backoff stage) before each step.

  sh scripts/official/setup.sh
  python scripts/official/make_fixtures.py          # writes tests/fixtures/dlma_env.npz
"""
from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OFF = os.path.join(os.environ.get("OFFICIAL_ROOT", os.path.join(ROOT, "external", "official")), "DLMA", "codes", "FNN")
sys.path.insert(0, os.path.join(ROOT, "src"))
import env as E  # noqa: E402

OBS = {"I": (0, 0), "B": (0, 1), "S": (1, 1), "F": (1, 2)}


def load(name):
    spec = importlib.util.spec_from_file_location(f"dlma_{name}", os.path.join(OFF, name, "environment.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.ENVIRONMENT


class Recorder:
    """Wraps numpy's global randint/uniform to log each draw as a uniform in [0, 1)."""

    def __init__(self):
        self.log = []
        self._ri, self._un = np.random.randint, np.random.uniform

    def __enter__(self):
        def ri(lo, hi=None, *a, **k):
            r = self._ri(lo, hi, *a, **k)
            self.log.append((int(r) + 0.5) / hi)
            return r

        def un(lo=0.0, hi=1.0, *a, **k):
            v = self._un(lo, hi, *a, **k)
            self.log.append(float(v))
            return v
        np.random.randint, np.random.uniform = ri, un
        return self

    def __exit__(self, *a):
        np.random.randint, np.random.uniform = self._ri, self._un


def record(off_env, T, seed, state):
    rng = np.random.default_rng(seed)
    rec = {k: [] for k in ("a", "u", "a_obs", "o_obs", "r1", "r2", "x", "bo", "cnt")}
    for t in range(T):
        a = int(rng.integers(2)) if rng.random() < 0.9 else 1
        x, bo, cnt = state(off_env)
        with Recorder() as r:
            ob, r1, r2 = off_env.step(a)
        assert len(r.log) <= 1
        for k, v in zip(rec, (a, r.log[0] if r.log else 0.5, *OBS[ob], r1, r2, x, bo, cnt)):
            rec[k].append(v)
    return {k: np.array(v) for k, v in rec.items()}


def main():
    out = {}

    def add(name, d):
        for k, v in d.items():
            out[f"{name}/{k}"] = v

    for i, pat in enumerate([[0, 1, 1, 0, 0, 1, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]] +
                             [[1 if j in E.DLMA_CASE1[X] else 0 for j in range(10)] for X in (4, 9)]):
        off = load("agent+TDMA")()
        off.tdma = list(pat)
        off.reset()
        add(f"tdma{i}", dict(record(off, 300, 1, lambda e: (e.tdma_action, 0, 0)), pattern=np.array(pat)))
    for q in (0.1, 0.5, 0.8):
        np.random.seed(3)
        off = load("agent+qALOHA")(tx_prob=q)
        off.reset()
        add(f"q{q}", dict(record(off, 2000, 2, lambda e: (e.aloha_action, 0, 0)), q=np.array(q)))
    for W in (2, 3, 4, 6):
        np.random.seed(W)
        off = load("agent+FW-ALOHA")(window_size=W)
        off.reset()
        add(f"fw{W}", dict(record(off, 2000, 3, lambda e: (e.aloha_action, e.backoff, 0)), W=np.array(W)))
    for W in (2, 3, 4):
        np.random.seed(10 + W)
        off = load("agent+EB-ALOHA")(window_size=W, max_backoff=2)
        off.reset()
        add(f"eb{W}", dict(record(off, 3000, 4, lambda e: (e.aloha_action, e.backoff, e.count)), W=np.array(W)))
    path = os.path.join(ROOT, "tests", "fixtures", "dlma_env.npz")
    np.savez_compressed(path, **out)
    print("wrote", path, len(out), "arrays")


if __name__ == "__main__":
    main()
