"""Differential test against the authors' RFRL Gym code: same scenario, same actions, same uniforms -> identical true
occupancy, observation integers and rewards at every step. Needs the authors' repository: sh scripts/official/setup.sh"""
import copy
import os

import jax.numpy as jnp
import numpy as np
import pytest

import env as E
import scenarios as S

OFFICIAL = os.path.join(os.environ.get("OFFICIAL_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                     "..", "external", "official")), "rfrl-gym")
if not os.path.isdir(os.path.join(OFFICIAL, "rfrl_gym")):
    pytest.skip("the authors' code is not in $OFFICIAL_ROOT/rfrl-gym; run: sh scripts/official/setup.sh",
                allow_module_level=True)
import oracle  # noqa: E402


def run_jax(sc, actions, U, UR):
    tk = E.index(E.stack([E.task_from_scenario(sc)]), 0)
    n = len(sc["entities"])
    pad = lambda x: jnp.asarray(np.pad(x, (0, E.N_MAX - n)))  # noqa: E731
    st, true = E.reset_u(tk, pad(UR), pad(U[0]))
    trues, rews = [true], []
    for t, a in enumerate(actions):
        st, true, r, _ = E.step_u(tk, st, jnp.int32(a - 1), pad(U[t + 1]))
        trues.append(true)
        rews.append(float(r))
    C = sc["environment"]["num_channels"]
    return np.array(trues)[:, :C], np.array(rews)


def encode(sc, true):
    C = sc["environment"]["num_channels"]
    n = len(sc["entities"])
    if sc["environment"]["observation_mode"] == "detect":
        v, base = (true > 0).astype(int), 2
    else:
        v, base = true, 1 + n
    return (v * base ** np.arange(C)).sum(-1)


VARIANTS = list(S.PUBLISHED.items()) + [("kitchen", S.KITCHEN)]
k2 = copy.deepcopy(S.KITCHEN)
k2["entities"]["jam_1"]["avoid_repeats"] = True
k2["environment"]["reward_mode"] = "dsa"
k2["environment"]["observation_mode"] = "detect"
VARIANTS.append(("kitchen_dsa_avoid", k2))
k3 = copy.deepcopy(S.KITCHEN)
k3["environment"]["target_entity"] = "agile_1"
del k3["entities"]["const_1"]
k3["entities"]["jam_2"] = {"type": "SimpleJammer", "channels": [0], "onoff": [1, 2, 1]}
VARIANTS.append(("kitchen_two_jammers", k3))


@pytest.mark.parametrize("name,sc", VARIANTS, ids=[v[0] for v in VARIANTS])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_official(name, sc, seed):
    rng = np.random.default_rng(seed)
    T = sc["environment"]["max_steps"]
    C = sc["environment"]["num_channels"]
    n = len(sc["entities"])
    # actions: mixture of random, sticky and idle (gym action 0 = no transmission)
    acts = rng.integers(0, C + 1, T)
    acts[rng.random(T) < 0.3] = 0
    for t in range(1, T):
        if rng.random() < 0.4:
            acts[t] = acts[t - 1]
    U = rng.random((T + 1, n))
    UR = rng.random(n)
    true_o, obs_o, rew_o = oracle.run_official(sc, acts, U, UR)
    true_j, rew_j = run_jax(sc, acts, U, UR)
    np.testing.assert_array_equal(true_j, true_o)
    np.testing.assert_array_equal(encode(sc, true_j), obs_o)
    np.testing.assert_array_equal(rew_j, rew_o)
