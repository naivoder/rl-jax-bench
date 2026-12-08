"""Drive the authors' rfrl_gym abstract env (clone at $OFFICIAL_ROOT/rfrl-gym, master dd9aa13; see setup.sh) with
scripted uniforms, so its random choices line up with src/env.py's (see the env.py docstring). PyQt6 and the renderers
are stubbed (not needed for the 'null' render mode); the env and entity code run unmodified."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OFFICIAL = os.path.join(os.environ.get("OFFICIAL_ROOT", os.path.join(HERE, "..", "..", "external", "official")),
                        "rfrl-gym")


def _import_official():
    if "rfrl_gym.envs.rfrl_gym_abstract_env" in sys.modules:
        return sys.modules["rfrl_gym.envs.rfrl_gym_abstract_env"]
    qt = types.ModuleType("PyQt6")
    qtw = types.ModuleType("PyQt6.QtWidgets")
    qtw.QApplication = object
    sys.modules.setdefault("PyQt6", qt)
    sys.modules.setdefault("PyQt6.QtWidgets", qtw)
    pkg = types.ModuleType("rfrl_gym")
    pkg.__path__ = [os.path.join(OFFICIAL, "rfrl_gym")]
    sys.modules["rfrl_gym"] = pkg
    rend = types.ModuleType("rfrl_gym.renderers")
    rend.__path__ = []
    sys.modules["rfrl_gym.renderers"] = rend
    pkg.renderers = rend
    import importlib
    ents = importlib.import_module("rfrl_gym.entities")
    pkg.entities = ents
    return importlib.import_module("rfrl_gym.envs.rfrl_gym_abstract_env")


class _Feed:
    """Replaces np.random inside the entity modules; returns the scripted uniform of the entity that is acting."""

    def __init__(self):
        self.u = None

    def choice(self, a, size=None, p=None):
        a = np.asarray(a)
        if p is None:
            k = min(int(np.floor(self.u * len(a))), len(a) - 1)
            return a[k]
        cw = np.cumsum(p)
        cw = cw / cw[-1]
        k = min(int(np.sum(cw[:-1] <= self.u)), len(a) - 1)
        # numpy<2 (pinned by the author repo) accepted a size-1 array here; numpy 2 does not -> return the scalar
        return a[k]

    def uniform(self, lo=0.0, hi=1.0):
        return self.u

    def default_rng(self, *a, **k):
        return np.random.default_rng(0)


def run_official(scenario: dict, actions, U, UR):
    """actions [T] (gym actions 0..C, 0 = no tx); U [T+1, n_ent] per-step uniforms; UR [n_ent] reset uniforms.
    Returns (true [T+1, C], obs ints [T+1], rewards [T])."""
    mod = _import_official()
    feed = _Feed()
    import rfrl_gym.entities as E
    for m in ["agile_freq", "stochastic_hop_freq", "stochastic_constant_freq", "simple_jammer", "fixed_hop_freq"]:
        sm = sys.modules[f"rfrl_gym.entities.{m}"]
        sm.np = types.SimpleNamespace(**{k: getattr(np, k) for k in dir(np) if not k.startswith("__")})
        sm.np.random = feed
    sc = json.loads(json.dumps(scenario))
    sc.setdefault("render", {"render_mode": "null", "render_fps": 1, "render_history": 1})
    for p in sc["entities"].values():
        if p["type"] == "FixedHopFreq":
            p.setdefault("rand_hop", 0)
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "scenarios"))
    with open(os.path.join(d, "scenarios", "s.json"), "w") as f:
        json.dump(sc, f)
    cwd = os.getcwd()
    os.chdir(d)
    try:
        env = mod.RFRLGymAbstractEnv("s.json")
    finally:
        os.chdir(cwd)
    ents = env.entity_list
    step_holder = {"t": 0}
    for i, ent in enumerate(ents):
        orig_get, orig_reset = ent.get_action, ent._reset

        def ga(info, _i=i, _o=orig_get):
            feed.u = U[info["step_number"], _i]
            return _o(info)

        def rs(_i=i, _o=orig_reset):
            feed.u = UR[_i]
            return _o()
        ent.get_action = ga
        ent._reset = rs
    obs0, _ = env.reset(options=None)
    obs, rews = [obs0], []
    for t, a in enumerate(actions):
        o, r, *_ = env.step(int(a))
        obs.append(o)
        rews.append(r)
    return env.info["true_history"].copy(), np.array(obs), np.array(rews)
