import jax
import jax.numpy as jnp
import numpy as np

import env
import qlearn


def _seg(h=0.5, s2=0.0):
    p = env.paper_params(h_tj=h, sigma_j2=s2)
    return jax.tree_util.tree_map(lambda x: x[None], p)


def test_td_update_follows_eq_4():
    # one slot, greedy action 5 (power 0.05, not jammed), next state 0: Q <- Q + alpha (r + gamma max Q - Q)
    cfg = qlearn.QCfg(ep_len=1)
    q0 = jnp.zeros((2, 101)).at[0, 5].set(1.0)
    out = qlearn.run(jax.random.PRNGKey(0), q0, 0.0, _seg(), jnp.array([0]), cfg, 1, 101)
    r = np.log2(1 + 0.05 / 0.1)
    assert abs(float(out["q"][0, 5]) - (1 + 0.1 * (r + 0.95 * 1.0 - 1))) < 1e-6
    assert abs(float(out["ep_power"][0]) - 0.05) < 1e-6


def test_exploration_decays_per_episode():
    cfg = qlearn.QCfg(ep_len=2)
    out = qlearn.run(jax.random.PRNGKey(0), jnp.zeros((2, 101)), 1.0, _seg(), jnp.array([0]), cfg, 100, 101)
    assert abs(float(out["eps"]) - 0.999 ** 100) < 1e-5
    out = qlearn.run(jax.random.PRNGKey(0), jnp.zeros((2, 101)), 0.011, _seg(), jnp.array([0]), cfg, 100, 101)
    assert abs(float(out["eps"]) - 0.01) < 1e-9


def test_learns_to_avoid_the_jammer():
    # h_TJ = 0.5, noiseless: the best fixed power is 0.39 (rate log2(4.9) = 2.29); max power earns 0.06
    cfg = qlearn.QCfg(eps_decay=0.99)
    out = qlearn.run(jax.random.PRNGKey(1), jnp.zeros((2, 101)), 1.0, _seg(), jnp.array([0]), cfg, 800, 101)
    assert float(out["ep_reward"][-50:].mean()) > 2.0
    assert float(out["ep_jam"][-50:].mean()) < 0.1
    assert float(out["seg_cnt"][0]) == 800 * 200


def test_pcam_and_two_channel_shapes():
    cfg = qlearn.QCfg(ep_len=5, n_mod=6, reward_type=env.REWARD_QAM)
    nA = env.n_actions(2, 6)
    p = env.paper_params(h_tj=1.0, n_ch=2)
    out = qlearn.run(jax.random.PRNGKey(2), jnp.zeros((2, nA)), 1.0,
                     jax.tree_util.tree_map(lambda x: x[None], p), jnp.array([0]), cfg, 3, nA)
    assert out["q"].shape == (2, 2 * 101 * 6) and out["ep_reward"].shape == (3,)
