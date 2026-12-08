"""Environment dynamics, the update of the learner against a by-hand computation, and the reference policies."""
import jax
import jax.numpy as jnp
import numpy as np

import env as E
import policies as P


def run_env(env, task, K, act=None, seed=0):
    key = jax.random.PRNGKey(seed)
    st = env.init_state(key, task)
    n = E.n_channels(task)
    xs, cs = [], []
    for k in range(K):
        a = jnp.zeros(n) if act is None else act(k, st)
        st, x = env.step(jax.random.fold_in(key, k), task, st, a)
        xs.append(np.asarray(x))
        cs.append(np.asarray(st["c"]) if "c" in st else None)
    return np.array(xs), cs


def test_markov_stationary():
    n = 64
    t = dict(p01=jnp.full(n, 0.2), p10=jnp.full(n, 0.6), alpha=jnp.float32(0.75), pd=jnp.float32(0.9),
             pfa=jnp.float32(0.001))
    xs, _ = run_env(E.MARKOV, t, 400)
    assert abs(xs.mean() - 0.25) < 0.02
    up = ((xs[1:] == 1) & (xs[:-1] == 0)).sum() / (xs[:-1] == 0).sum()
    assert abs(up - 0.2) < 0.02


def test_markov_task_is_uniform():
    t = E.markov_task(jax.random.PRNGKey(3), n=4000)
    assert abs(float(t["p01"].mean()) - 0.5) < 0.02 and abs(float(t["p10"].mean()) - 0.5) < 0.02


def test_counter_dynamics_and_occupancy():
    n = 4000
    t = E.counter_task(n=n)
    key = jax.random.PRNGKey(1)
    st = E.COUNTER.init_state(key, t)
    st, x = E.COUNTER.step(key, t, st, jnp.ones(n))
    assert np.all(np.asarray(st["c"]) == 1) and np.asarray(x).sum() == 0  # lagged: c was 0 for this slot
    st, x = E.COUNTER.step(jax.random.fold_in(key, 1), t, st, jnp.ones(n))
    assert abs(np.asarray(x).mean() - 0.5) < 0.03 and np.all(np.asarray(st["c"]) == 2)
    st, x = E.COUNTER.step(jax.random.fold_in(key, 2), t, st, jnp.zeros(n))
    assert abs(np.asarray(x).mean() - 2 / 3) < 0.03 and np.all(np.asarray(st["c"]) == 1)


def test_counter_immediate_uses_counter_after_action():
    n = 4000
    t = E.counter_task(n=n, immediate=True)
    key = jax.random.PRNGKey(1)
    st = E.COUNTER.init_state(key, t)
    st, x = E.COUNTER.step(key, t, st, jnp.ones(n))
    assert abs(np.asarray(x).mean() - 0.5) < 0.03  # c = 1 after the access, occupancy 1 / 2


def test_cost():
    t = E.counter_task(n=3, alpha=0.75)
    c = E.cost(t, jnp.array([1.0, 1.0, 0.0]), jnp.array([True, False, True]))
    assert np.allclose(np.asarray(c), [0.75, -0.25, 0.0])


def test_sensing_probabilities():
    t = E.counter_task(n=20000, pd=0.9, pfa=0.01)
    k = jax.random.PRNGKey(0)
    assert abs(float(E.sense(k, t, jnp.ones(20000, bool)).mean()) - 0.9) < 0.01
    assert abs(float(E.sense(k, t, jnp.zeros(20000, bool)).mean()) - 0.01) < 0.005


def test_optimal_markov_filter_matches_numpy():
    t = dict(p01=jnp.array([0.3]), p10=jnp.array([0.4]), alpha=jnp.float32(0.75), pd=jnp.float32(0.9),
             pfa=jnp.float32(0.01))
    pol = P.optimal_markov()
    c = pol.init(t, None)
    b = 0.3 / 0.7
    for z in [1, 0, 0, 1]:
        a, p, c = pol.act(c, t, jnp.array([bool(z)]), None, None)
        l1, l0 = (0.9, 0.01) if z else (0.1, 0.99)
        b = b * l1 / (b * l1 + (1 - b) * l0)
        pn = b * 0.6 + (1 - b) * 0.3
        assert abs(float(p[0]) - pn) < 1e-5
        b = pn


def test_moco_update_matches_manual():
    t = E.counter_task(n=1, pd=0.9, pfa=0.001)
    pol = P.moco(L=2, dg=1.0)
    c = pol.init(t, None)
    a, p, c = pol.act(c, t, jnp.array([True]), None, None)
    assert abs(float(p[0]) - 0.5) < 1e-6 and float(a[0]) == 0.0
    c = pol.observe(c, t, a, jnp.array([True]))
    s = np.array([1, 0, 0, 0, 1.0])
    xh = (1 - 0.001) / (0.9 - 0.001)
    assert np.allclose(np.asarray(c["beta"][0]), -(0.5 - xh) * s, atol=1e-6)


def test_dpoco_projected_step():
    t = E.counter_task(n=1, alpha=0.75, pd=0.9, pfa=0.001)
    pol = P.dpoco()
    c = pol.init(t, None)
    c = pol.observe(c, t, jnp.zeros(1), jnp.array([False]))
    xh = (0 - 0.001) / (0.9 - 0.001)
    assert abs(float(c["q"][0]) - np.clip(0.5 - (xh - 0.25), 0, 1)) < 1e-6


def test_saa_accesses_what_was_sensed_idle():
    t = E.counter_task(n=3)
    a, _, _ = P.saa().act(None, t, jnp.array([True, False, False]), None, None)
    assert np.allclose(np.asarray(a), [0, 1, 1])


def test_obw_prediction_is_a_probability_and_tracks_a_sticky_chain():
    n = 8
    t = dict(p01=jnp.full(n, 0.05), p10=jnp.full(n, 0.05), alpha=jnp.float32(0.75), pd=jnp.float32(0.9),
             pfa=jnp.float32(0.001))
    c = jax.jit(lambda t, k: P.obw().init(t, k))(t, None)
    pol = P.obw()
    xs, _ = run_env(E.MARKOV, t, 300)
    for k in range(300):
        z = jnp.asarray(xs[k])
        a, p, c = pol.act(c, t, z, None, None)
        assert np.all((np.asarray(p) >= 0) & (np.asarray(p) <= 1))
    A = np.asarray(c["A"])  # learned stay probabilities approach 0.95 on a sticky chain
    assert A[:, 0, 0].mean() > 0.8 and A[:, 1, 1].mean() > 0.8


def test_regret_of_the_reference_against_itself_is_zero_and_moco_learns():
    runs, K = 8, 120
    key = jax.random.PRNGKey(0)
    kt, kr = jax.random.split(key)
    tk = jax.random.split(kt, runs)
    for env, task, ref in [(E.MARKOV, jax.vmap(E.markov_task)(tk), P.optimal_markov()),
                           (E.COUNTER, jax.vmap(E.counter_task)(tk), P.optimal_myopic_counter())]:
        r = np.asarray(P.rollout(env, ref, task, kr, K))
        assert r.shape == (runs, K)
        m = np.asarray(P.rollout(env, P.moco(), task, kr, K))
        s = np.asarray(P.rollout(env, P.saa(), task, kr, K))
        assert (m - r).sum() < (s - r).sum()  # MOCO beats SAA in both scenarios


def test_optimal_myopic_counter_never_accesses_a_loaded_channel():
    t = E.counter_task(n=2)
    st = dict(x=jnp.zeros(2, bool), c=jnp.array([0.0, 5.0]))
    a, p, _ = P.optimal_myopic_counter().act(None, t, jnp.zeros(2, bool), st, None)
    assert np.allclose(np.asarray(a), [1, 0]) and np.allclose(np.asarray(p), [0, 5 / 6])
