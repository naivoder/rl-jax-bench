import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import ncx2

import env
import exact


def _roll(p, actions, key=0, tau0=0):
    st = env.reset(p, tau0)
    out = []
    keys = jax.random.split(jax.random.PRNGKey(key), len(actions))
    for k, a in zip(keys, actions):
        st, d, r, rx = env.step(k, st, jnp.int32(a), p)
        out.append((int(d), float(r), float(rx), int(st.tau_high)))
    return out


def test_noiseless_rule_and_threshold_switch():
    p = env.paper_params(h_tj=1.0)
    # 0.19 is under tau_low = 0.2: never jammed
    assert all(o[0] == 0 for o in _roll(p, [19] * 20))
    # 0.21 is jammed under tau_low, then tau_high = 0.4 lets 0.39 through, which resets tau_low
    out = _roll(p, [21, 39, 39, 21, 21])
    assert [o[0] for o in out] == [1, 0, 1, 0, 1]
    assert [o[3] for o in out] == [1, 0, 1, 0, 1]


def test_tie_is_fair_coin():
    p = env.paper_params(h_tj=1.0)
    ks = jax.random.split(jax.random.PRNGKey(1), 4000)
    st = env.reset(p)
    d = jax.vmap(lambda k: env.step(k, st, jnp.int32(20), p)[1])(ks)
    assert abs(float(d.mean()) - 0.5) < 0.03


def test_noisy_detector_matches_noncentral_chi2():
    for s2 in (1e-4, 1e-3):
        p = env.paper_params(h_tj=0.5, sigma_j2=s2)
        st = env.reset(p, 1)  # tau_high
        ks = jax.random.split(jax.random.PRNGKey(2), 40000)
        for k_pow in (78, 80, 84, 100):
            d = jax.vmap(lambda k: env.step(k, st, jnp.int32(k_pow), p)[1])(ks)
            ref = ncx2.sf(0.4 / s2, 2, k_pow / 100 * 0.5 / s2)
            assert abs(float(d.mean()) - ref) < 4 * np.sqrt(ref * (1 - ref) / 40000) + 1e-3


def test_reward_and_received_power():
    p = env.paper_params(h_tj=0.5)  # h_jr = 1
    d, r, rx, _ = _roll(p, [39])[0]
    assert d == 0 and abs(r - np.log2(1 + 0.39 / 0.1)) < 1e-5 and abs(rx - 0.49) < 1e-5
    d, r, rx, _ = _roll(p, [100])[0]
    assert d == 1 and abs(r - np.log2(1 + 1 / 100.1)) < 1e-6 and abs(rx - 101.1) < 1e-3


def test_fixed_max_power_matches_table_ii():
    # Table II fixed baseline, sigma_J^2 = 0: 428.54 over 20 000 episodes, h_tj 0.5 / 1.0 halves
    tot = 0.0
    for h in (0.5, 1.0):
        p = env.paper_params(h_tj=h)
        rs = [o[1] for o in _roll(p, [100] * 50)]
        tot += 10000 * np.mean(rs)
    assert abs(tot - 428.54) < 0.01


def test_two_channel_jammer_moves_as_eqs_10_11():
    p = env.paper_params(h_tj=1.0, n_ch=2, p=0.8, q=0.2)
    n = 20000
    ks = jax.random.split(jax.random.PRNGKey(3), n)
    st = env.reset(p)  # jammer on channel 0, tau_low
    # transmit on channel 0 at 0.5: jammed, so the jammer stays w.p. p with tau_high, else moves with tau_low
    a_jam = jnp.int32(0 * 101 + 50)
    out = jax.vmap(lambda k: env.step(k, st, a_jam, p))(ks)
    nxt, d = out[0], out[1]
    assert int(d.min()) == 1
    stay = np.asarray(nxt.c_j == 0)
    assert abs(stay.mean() - 0.8) < 0.015
    assert np.all(np.asarray(nxt.tau_high)[stay] == 1) and np.all(np.asarray(nxt.tau_high)[~stay] == 0)
    # transmit on channel 1: not jammed, the jammer stays w.p. q with tau_low, else moves with tau_high
    a_clear = jnp.int32(1 * 101 + 50)
    out = jax.vmap(lambda k: env.step(k, st, a_clear, p))(ks)
    nxt, d, r = out[0], out[1], out[2]
    assert int(d.max()) == 0 and abs(float(r.mean()) - np.log2(1 + 5)) < 1e-4
    stay = np.asarray(nxt.c_j == 0)
    assert abs(stay.mean() - 0.2) < 0.015
    assert np.all(np.asarray(nxt.tau_high)[stay] == 0) and np.all(np.asarray(nxt.tau_high)[~stay] == 1)


def test_vmap_over_settings():
    h = jnp.array([0.5, 1.0, 0.5, 1.0])
    p = jax.vmap(env.paper_params)(h)
    st = jax.vmap(env.reset)(p)
    ks = jax.random.split(jax.random.PRNGKey(4), 4)
    _, d, r, _ = env.step_batch(ks, st, jnp.full(4, 30, jnp.int32), p, 1, env.REWARD_SHANNON, 1)
    assert list(np.asarray(d)) == [0, 1, 0, 1]


def test_qam_reward_choices():
    # the assumed BER gives the paper's modulation choices: M = 8 at SINR 3.9, M = 4 at SINR 1.9
    for g, m_best in ((3.9, 8), (1.9, 4)):
        v = [float(env.rate(jnp.float32(g), m, env.REWARD_QAM)) for m in env.MODS]
        assert int(env.MODS[int(np.argmax(v))]) == m_best


def test_fixed_per_step_matches_env():
    # exact finite-horizon value of max power against a sampled rollout, h_TJ = 0.5, sigma_J^2 = 1e-3
    s2 = 1e-3
    task = dict(h_tj=0.5, h_jr=1.0, tau_low=0.2, tau_high=0.4, sigma_j2=s2)
    v = exact.fixed_per_step(task, 100, H=200)
    p = env.paper_params(h_tj=0.5, sigma_j2=s2)

    def episode(k):
        def f(c, kk):
            st = c
            st, _, r, _ = env.step(kk, st, jnp.int32(100), p)
            return st, r
        _, r = jax.lax.scan(f, env.reset(p), jax.random.split(k, 200))
        return r.mean()

    m = np.asarray(jax.vmap(episode)(jax.random.split(jax.random.PRNGKey(6), 2000)))
    assert abs(m.mean() - v) < 4 * m.std() / np.sqrt(2000)
