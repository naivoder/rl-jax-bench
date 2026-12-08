"""RFRL Gym single-agent abstract environment (Rosen et al. 2024) ported to JAX.

Port of the authors' abstract environment and entity classes. A scenario is held as arrays, so many scenarios can be
batched and vmapped; entities and channels are padded to fixed sizes (C_MAX channels, N_MAX entities, L_MAX channel
list length) and a `valid` mask hides the padding.

Timing (as in the authors' code): reset() makes every entity act at step 0 (the radio's step-0 action is -1, the
"previous" row is all zero); step(a) at t = 1..T writes the radio's action, entities act at t reading ONLY row t-1
(the radio's action at t-1 and the true occupancy at t-1), the reward compares the radio's channel with the true
occupancy at t, and the observation is the (detected / classified) occupancy at t. The radio's own transmission is
never part of the observation.

Randomness: every entity consumes one uniform per step (`u`) and one at reset (`ur`). A choice among k candidates takes
candidate floor(u k) (in index order); a weighted choice takes the first index whose cumulative weight exceeds u;
StochasticConstant is off when u > percent_on. tests/test_oracle.py drives the authors' code with the same uniforms
and checks observations and rewards step for step.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

C_MAX = 16      # channels
N_MAX = 6       # entities
L_MAX = 12      # channel list / hop pattern length

CONST, FIXED, STOCH, SCONST, AGILE, JAMMER = range(6)
TYPE_NAMES = ["ConstantFreq", "FixedHopFreq", "StochasticHopFreq", "StochasticConstantFreq", "AgileFreq",
              "SimpleJammer"]


class Task(NamedTuple):
    C: jnp.ndarray          # [] channels in use
    T: jnp.ndarray          # [] steps per episode (max_steps)
    jam: jnp.ndarray        # [] 0 = dsa reward, 1 = jam reward
    classify: jnp.ndarray   # [] 0 = detect, 1 = classify
    target: jnp.ndarray     # [] target entity label (1-based), 0 = none
    N: jnp.ndarray          # [] number of entities (num_entities; collision label = N + 1)
    active: jnp.ndarray     # [N_MAX] bool
    start: jnp.ndarray      # [N_MAX]
    stop: jnp.ndarray       # [N_MAX] (large = never)
    etype: jnp.ndarray      # [N_MAX]
    chans: jnp.ndarray      # [N_MAX, L_MAX]
    nch: jnp.ndarray        # [N_MAX]
    cumw: jnp.ndarray       # [N_MAX, L_MAX] cumulative weights (stochastic hop), padded with 2.0
    onoff: jnp.ndarray      # [N_MAX, 3]
    pon: jnp.ndarray        # [N_MAX] percent_on (StochasticConstant)
    avoid: jnp.ndarray      # [N_MAX] avoid_repeats (SimpleJammer)


class State(NamedTuple):
    t: jnp.ndarray          # [] step number of the last written row
    prev_true: jnp.ndarray  # [C_MAX] true occupancy labels at t
    prev_a: jnp.ndarray     # [] radio action (channel, -1 = none) at t
    on: jnp.ndarray         # [N_MAX]
    count: jnp.ndarray      # [N_MAX]
    ci: jnp.ndarray         # [N_MAX] fixed-hop channel index
    cur: jnp.ndarray        # [N_MAX] agile / jammer current channel (-1 = None)


def _kth_true(mask, k):
    """index of the k-th (0-based) True entry of mask."""
    cs = jnp.cumsum(mask.astype(jnp.int32))
    return jnp.argmax((cs > k) & mask)


def _entity_reset(tk: Task, ur):
    """Entity.reset + _reset for every entity -> (on, count, ci, cur)."""
    e = jnp.arange(N_MAX)
    oo = tk.onoff                                            # [N, 3]
    on = jnp.where((oo[:, 0] == 1) & (oo[:, 1] != 0), 1, 0)  # on only if X=1 and Y!=0
    et = tk.etype
    n = tk.nch
    k = jnp.minimum(jnp.floor(ur * n).astype(jnp.int32), n - 1)
    cur = jnp.where(et == AGILE, tk.chans[e, k], -1)
    return on, jnp.zeros(N_MAX, jnp.int32), jnp.full(N_MAX, -1, jnp.int32), cur


def _entity_act(tk: Task, st: State, t, u):
    """All entities act at step t (reading row t-1 = st.prev_true / st.prev_a). Returns (actions [N_MAX], new
    entity state)."""
    C, N = tk.C, tk.N
    e = jnp.arange(N_MAX)
    et = tk.etype
    chans = tk.chans                                         # [N, L]
    nch = tk.nch
    oo = tk.onoff
    on, cnt, ci, cur = st.on, st.count, st.ci, st.cur
    lab = e + 1
    ch = jnp.arange(C_MAX)
    valid = ch < C

    # ---- ConstantFreq
    a_const = jnp.where(on == 1, chans[:, 0], -1)
    # ---- FixedHopFreq
    ci_on = ci + (cnt == 0).astype(jnp.int32)
    ci_on = jnp.where(ci_on == nch, 0, ci_on)
    ci_fx = jnp.where(on == 1, ci_on, ci)
    a_fixed = jnp.where(on == 1, jnp.take_along_axis(chans, jnp.clip(ci_fx, 0, L_MAX - 1)[:, None], 1)[:, 0], -1)
    # ---- StochasticHopFreq
    cw = tk.cumw                                              # [N, L]
    ks = jnp.minimum(jnp.sum(cw <= u[:, None], 1), nch - 1)
    a_stoch = jnp.where(on == 1, jnp.take_along_axis(chans, ks[:, None], 1)[:, 0], -1)
    # ---- StochasticConstantFreq (ignores on/off, as in the authors' code)
    a_sconst = jnp.where(u > tk.pon, -1, chans[:, 0])
    # ---- reaction inputs from row t-1
    pt = st.prev_true[None, :]                               # [1, C]
    agent_prev = (ch == st.prev_a)[None, :]                  # [1, C]
    other = (pt != lab[:, None]) & (pt != 0)                 # [N, C]
    # ---- AgileFreq
    occ = (agent_prev | other) & valid[None, :]
    nocc = occ.sum(1)
    full = nocc == C
    cur_occ = jnp.take_along_axis(occ, jnp.clip(cur, 0, C_MAX - 1)[:, None], 1)[:, 0] & (cur >= 0)
    free = (~occ) & valid[None, :]
    nfree = jnp.maximum(free.sum(1), 1)
    kf = jnp.minimum(jnp.floor(u * nfree).astype(jnp.int32), nfree - 1)
    pick_free = jax.vmap(_kth_true)(free, kf)
    cur_ag = jnp.where(full, cur, jnp.where(cur_occ, pick_free, cur))
    a_agile = jnp.where(on == 1, jnp.where(full, -1, cur_ag), -1)
    cur_ag = jnp.where(on == 1, cur_ag, cur)
    # ---- SimpleJammer (occupancy values 0/1/2 exactly as the authors' code)
    base = jnp.broadcast_to(agent_prev, (N_MAX, C_MAX)).astype(jnp.int32)
    coll = (base == 1) | (pt == N + 1)
    is_cur = ch[None, :] == cur[:, None]
    occ_j = jnp.where(other, jnp.where(coll, jnp.where(is_cur, 2, 0), 1), base)
    occ_j = jnp.where(valid[None, :], occ_j, 0)
    tot = occ_j.sum(1)
    m1 = occ_j == 1
    n1 = m1.sum(1)
    use1 = (tk.avoid == 1) & (n1 > 0)
    cand = jnp.where(use1[:, None], m1, occ_j > 0)
    ncand = jnp.maximum(cand.sum(1), 1)
    kj = jnp.minimum(jnp.floor(u * ncand).astype(jnp.int32), ncand - 1)
    pick_j = jax.vmap(_kth_true)(cand, kj)
    jam_live = (on == 1) & (t != 0)
    cur_jm = jnp.where(jam_live & (tot > 0), pick_j, cur)
    a_jammer = jnp.where(jam_live & (tot > 0), pick_j, -1)

    a = jnp.select([et == CONST, et == FIXED, et == STOCH, et == SCONST, et == AGILE, et == JAMMER],
                   [a_const, a_fixed, a_stoch, a_sconst, a_agile, a_jammer], -1)
    ci2 = jnp.where(et == FIXED, ci_fx, ci)
    cur2 = jnp.where(et == AGILE, cur_ag, jnp.where(et == JAMMER, cur_jm, cur))
    # ---- Entity.__cycle_onoff (StochasticConstant has onoff [1,1,0] forced by the loader)
    c1 = cnt + 1
    b1 = (on == 1) & (c1 == oo[:, 1])
    b2 = (~b1) & (on == 0) & (c1 == oo[:, 2])
    on2 = jnp.where(b1, jnp.where(oo[:, 2] != 0, 0, on), jnp.where(b2, jnp.where(oo[:, 1] != 0, 1, on), on))
    c2 = jnp.where(b1 | b2, 0, c1)
    live = tk.active & (t >= tk.start) & (t <= tk.stop)
    a = jnp.where(live, a, -1)
    return a, (jnp.where(live, on2, on), jnp.where(live, c2, cnt), jnp.where(live, ci2, ci),
               jnp.where(live, cur2, cur))


def _labels(tk, a):
    oh = (a[:, None] == jnp.arange(C_MAX)[None, :]) & (a[:, None] >= 0)        # [N, C]
    cnt = oh.sum(0)
    lab1 = (oh * (jnp.arange(N_MAX) + 1)[:, None]).sum(0)
    return jnp.where(cnt == 1, lab1, jnp.where(cnt >= 2, tk.N + 1, 0)).astype(jnp.int32)


def reset(tk: Task, key):
    """-> (state, true labels at step 0 [C_MAX])."""
    k1, k2 = jax.random.split(key)
    ur = jax.random.uniform(k1, (N_MAX,))
    u = jax.random.uniform(k2, (N_MAX,))
    return reset_u(tk, ur, u)


def reset_u(tk: Task, ur, u):
    on, cnt, ci, cur = _entity_reset(tk, ur)
    st = State(t=jnp.int32(0), prev_true=jnp.zeros(C_MAX, jnp.int32), prev_a=jnp.int32(-1), on=on, count=cnt, ci=ci,
               cur=cur)
    a, (on, cnt, ci, cur) = _entity_act(tk, st, jnp.int32(0), u)
    true = _labels(tk, a)
    return st._replace(prev_true=true, on=on, count=cnt, ci=ci, cur=cur), true


def step(tk: Task, st: State, action, key):
    """action in {-1, 0..C-1} (-1 = no transmission) -> (state, true labels at t, reward, entity actions)."""
    k1, _ = jax.random.split(key)
    return step_u(tk, st, action, jax.random.uniform(k1, (N_MAX,)))


def step_u(tk: Task, st: State, action, u):
    t = st.t + 1
    ent_a, (on, cnt, ci, cur) = _entity_act(tk, st, t, u)
    true = _labels(tk, ent_a)
    at = true[jnp.clip(action, 0, C_MAX - 1)]
    r = jnp.where(action < 0, 0.0,
                  jnp.where(tk.jam == 1, 2.0 * (at == tk.target) - 1.0, 2.0 * (at == 0) - 1.0))
    st = State(t=t, prev_true=true, prev_a=action.astype(jnp.int32), on=on, count=cnt, ci=ci, cur=cur)
    return st, true, r, ent_a


def observe(tk: Task, true):
    """The radio's observation vector: detect -> occupied bits, classify -> labels."""
    return jnp.where(tk.classify == 1, true, (true > 0).astype(jnp.int32))


# ----------------------------------------------------------------------------- scenario files
def task_from_scenario(sc: dict) -> dict:
    """Scenario JSON dict (the authors' format) -> numpy task dict (one task)."""
    envp = sc["environment"]
    C = envp["num_channels"]
    ents = list(sc["entities"].items())
    N = len(ents)
    d = empty_task(C, envp["max_steps"])
    d["jam"] = int(envp["reward_mode"] == "jam")
    d["classify"] = int(envp["observation_mode"] == "classify")
    d["N"] = N
    tgt = envp.get("target_entity")
    for i, (name, p) in enumerate(ents):
        if name == tgt:
            d["target"] = i + 1
        d["active"][i] = True
        d["start"][i] = p.get("start") or 0
        d["stop"][i] = p["stop"] if p.get("stop") is not None else 10 ** 6
        set_entity(d, i, p)
    return d


def empty_task(C, T):
    return dict(C=C, T=T, jam=0, classify=0, target=0, N=0, active=np.zeros(N_MAX, bool),
                start=np.zeros(N_MAX, np.int32), stop=np.full(N_MAX, 10 ** 6, np.int32),
                etype=np.zeros(N_MAX, np.int32), chans=np.zeros((N_MAX, L_MAX), np.int32),
                nch=np.ones(N_MAX, np.int32), cumw=np.full((N_MAX, L_MAX), 2.0, np.float32),
                onoff=np.tile(np.array([1, 1, 0], np.int32), (N_MAX, 1)), pon=np.ones(N_MAX, np.float32),
                avoid=np.ones(N_MAX, np.int32))


def set_entity(d, i, p):
    """p: entity parameter dict in the authors' format ('type', 'channels', 'onoff', 'channel_weights', ...)."""
    ty = TYPE_NAMES.index(p["type"])
    ch = list(p["channels"])
    assert len(ch) <= L_MAX
    d["etype"][i] = ty
    d["chans"][i, :] = 0
    d["chans"][i, :len(ch)] = ch
    d["nch"][i] = len(ch)
    oo = [1, 1, 0] if ty == SCONST else list(p.get("onoff", [1, 1, 0]))
    d["onoff"][i] = oo
    w = p.get("channel_weights") or [1.0 / len(ch)] * len(ch)
    cw = np.cumsum(np.asarray(w, np.float64))
    cw = cw / cw[-1]
    d["cumw"][i, :] = 2.0
    d["cumw"][i, :len(ch)] = cw
    d["cumw"][i, len(ch) - 1] = 2.0      # the last channel takes everything above the previous edge
    d["pon"][i] = p.get("percent_on", 1.0)
    d["avoid"][i] = int(p.get("avoid_repeats", True))


def stack(tasks: list[dict]) -> Task:
    return Task(**{k: jnp.asarray(np.stack([np.asarray(t[k]) for t in tasks])) for k in Task._fields})


def index(tb: Task, i) -> Task:
    return jax.tree_util.tree_map(lambda x: x[i], tb)
