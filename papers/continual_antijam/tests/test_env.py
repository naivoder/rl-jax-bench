import jax.numpy as jnp
import numpy as np

import env as E


def test_reward_table_matches_paper():
    assert E.REWARD[0, 2] == 2.0 and E.REWARD[1, 1] == 0.6 and E.REWARD[2, 2] == 0.2
    assert E.REWARD[3, 0] == -0.4 and E.REWARD[4, 1] == -1.0 and E.REWARD[5, 2] == -2.0
    assert list(E.COLLIDE) == [False, False, False, True, True, True]


def test_table2_rows_are_four_distinct_levels():
    assert E.ENV2.shape == (10, 4)
    for row in E.ENV2:
        assert len(set(row.tolist())) == 4 and row.max() <= 4


def test_env3_is_env1_rows_then_env2_rows():
    assert (E.ENV3[:4] == E.ENV1).all() and (E.ENV3[4:] == E.ENV2).all()
    assert int(E.paper_task(3)["P"]) == 14


def test_env2_cycle_and_reward():
    t = E.paper_task(2, ph=3)
    st, obs = E.reset(t)
    np.testing.assert_allclose(obs, E.LEVELS[E.ENV2[3]])
    a = 1 * 3 + 2                                   # channel 2 (index 1), 16QAM; row 4 has 0.375 there
    st, obs, r, col = E.step(t, st, a)
    np.testing.assert_allclose(obs, E.LEVELS[E.ENV2[4]])
    assert np.isclose(r, -0.2) and bool(col)
    for _ in range(9):
        st, obs, r, col = E.step(t, st, 0)
    np.testing.assert_allclose(obs, E.LEVELS[E.ENV2[3]])


def test_env1_sweep():
    t = E.paper_task(1)
    st, obs = E.reset(t)
    assert obs[0] == 1.0 and obs[1:].sum() == 0
    st, obs, r, col = E.step(t, st, 1 * 3 + 2)       # channel 2 is jammed in the next slot
    assert obs[1] == 1.0 and r == -2.0 and bool(col)


def test_env1_dodging_policy_earns_two_per_slot():
    # the jammer sits on channel (slot mod 4); transmitting on the next-slot-free channel 16QAM earns 2.0
    import jax
    t = E.paper_task(1)

    def pol(obs, key):
        jammed_now = jnp.argmax(obs)                 # obs shows slot s; the sweep moves to s+1
        return (((jammed_now + 2) % 4) * 3 + 2).astype(jnp.int32)
    ro = E.rollout(t, jax.random.PRNGKey(0), pol, 40)
    assert np.allclose(ro["r"], 2.0) and not np.asarray(ro["col"]).any()


def test_game_over_metric():
    r = jnp.array([2.0, -1, -1, 2, -1, 2, 2, 2])
    col = r < 0
    m, end = E.game_over_metric(r, col)
    assert int(end) == 5 and np.isclose(float(m), 1.0 / 5)
    m, end = E.game_over_metric(jnp.full(8, 2.0), jnp.zeros(8, bool))
    assert int(end) == 8 and np.isclose(float(m), 2.0)
