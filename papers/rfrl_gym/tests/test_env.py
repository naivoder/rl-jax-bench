"""Environment invariants on the published scenarios."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import env as E
import scenarios as S
import train as TR


def episode(name, policy, seed=0):
    tk = TR.published(name)
    st, true = E.reset(tk, jax.random.PRNGKey(seed))
    rs = []
    for t in range(int(tk.T)):
        st, true, r, _ = E.step(tk, st, jnp.int32(policy(t, np.asarray(true))), jax.random.PRNGKey(1000 + t))
        assert int(np.asarray(true)[int(tk.C):].sum()) == 0          # nothing on padded channels
        rs.append(float(r))
    return np.array(rs)


@pytest.mark.parametrize("name", list(S.PUBLISHED))
def test_rewards_valid(name):
    rs = episode(name, lambda t, true: t % 10)
    assert set(np.unique(rs)) <= {-1.0, 1.0}


def test_s1_constant_target_is_jammed_by_staying_on_its_channel():
    assert episode("S1", lambda t, true: 3).sum() == 100.0


def test_silence_earns_zero():
    assert episode("S2", lambda t, true: -1).sum() == 0.0


def test_s2_hop_pattern_is_4_4_5():
    tk = TR.published("S2")
    st, true = E.reset(tk, jax.random.PRNGKey(0))
    seen = [int(np.argmax(np.asarray(true)))]
    for t in range(8):
        st, true, _, _ = E.step(tk, st, jnp.int32(-1), jax.random.PRNGKey(t))
        seen.append(int(np.argmax(np.asarray(true))))
    assert seen == [4, 4, 5, 4, 4, 5, 4, 4, 5]


def test_observation_modes():
    true = jnp.zeros(E.C_MAX, jnp.int32).at[2].set(3).at[5].set(1)
    det = E.observe(TR.published("S3"), true)       # detect
    cls = E.observe(TR.published("S4"), true)       # classify
    assert list(np.asarray(det)[[2, 5, 0]]) == [1, 1, 0]
    assert list(np.asarray(cls)[[2, 5, 0]]) == [3, 1, 0]
