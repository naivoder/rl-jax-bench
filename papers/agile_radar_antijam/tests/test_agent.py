import jax
import jax.numpy as jnp
import numpy as np

import agent as AG
import env as E
import eval as EV
import tasks as TK


def tiny(**kw):
    return AG.Cfg(H=16, n_envs=8, epochs=1, n_mb=2, enc=16, hid=16, **kw)


def test_rppo_and_ppo_parameter_trees():
    k = jax.random.PRNGKey(0)
    rec = AG.init_params(tiny(), k)
    ff = AG.init_params(tiny(recurrent=False), k)
    assert "la" in rec and "lc" in rec and "fa" not in rec
    assert "fa" in ff and "fc" in ff and "la" not in ff
    assert rec["pi"]["W"].shape == (16, E.NA)


def test_paper_size_parameter_count():
    n = sum(x.size for x in jax.tree_util.tree_leaves(AG.init_params(AG.Cfg(), jax.random.PRNGKey(0))))
    assert 400_000 < n < 800_000          # the paper reports 0.73 M for its RPPO (Table VII)


def test_gae_matches_numpy():
    cfg = AG.Cfg()
    r = np.random.default_rng(0).normal(size=(7, 3)).astype(np.float32)
    v = np.random.default_rng(1).normal(size=(7, 3)).astype(np.float32)
    adv, ret = AG.gae(cfg, jnp.asarray(r), jnp.asarray(v))
    ref, last = np.zeros_like(r), np.zeros(3, np.float32)
    for t in range(6, -1, -1):
        nv = v[t + 1] if t < 6 else 0.0
        last = r[t] + cfg.gamma * nv - v[t] + cfg.gamma * cfg.lam * last
        ref[t] = last
    np.testing.assert_allclose(np.asarray(adv), ref, atol=1e-5)
    np.testing.assert_allclose(np.asarray(ret), ref + v, atol=1e-5)


def test_greedy_rollout_is_deterministic_and_shaped():
    cfg = tiny()
    p = AG.init_params(cfg, jax.random.PRNGKey(0))
    tk = AG.paper_tasks(cfg, 3)
    a = AG.rollout(cfg, p, tk, jax.random.PRNGKey(1), greedy=True)
    b = AG.rollout(cfg, p, tk, jax.random.PRNGKey(2), greedy=True)
    assert a["a"].shape == (16, 8) and a["f"].shape == (16, 8, 4)
    np.testing.assert_array_equal(np.asarray(a["a"]), np.asarray(b["a"]))


def test_memoryless_policy_ignores_history():
    cfg = tiny(recurrent=False)
    p = AG.init_params(cfg, jax.random.PRNGKey(0))
    x = jnp.array([[1.0, 0.0]])
    _, lg1, _ = AG.step(cfg, p, AG.zero_carry(cfg, 1), x)
    _, lg2, _ = AG.step(cfg, p, AG.zero_carry(cfg, 1) + 5.0, x)
    np.testing.assert_array_equal(np.asarray(lg1), np.asarray(lg2))


def test_training_block_updates_and_is_reproducible():
    cfg = tiny()
    blk = AG.make_block(cfg, 2)
    ts = jax.vmap(lambda k: AG.init_run(cfg, k))(jnp.stack([jax.random.PRNGKey(0), jax.random.PRNGKey(1)]))
    lr, sc = jnp.array([1e-3, 1e-3]), jnp.array([0, 3], jnp.int32)
    out1, aux1 = blk(ts, lr, sc)
    out2, _ = blk(ts, lr, sc)
    l0, l1, l2 = (jax.tree_util.tree_leaves(t["p"]) for t in (ts, out1, out2))
    assert any(not np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(l0, l1))
    assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(l1, l2))
    assert all(bool(jnp.isfinite(x).all()) for x in l1)
    assert aux1["ret"].shape == (2, 2)


def test_ppo_clip_loss_is_zero_when_policy_unchanged_and_advantage_flat():
    cfg = tiny()
    p = AG.init_params(cfg, jax.random.PRNGKey(0))
    tk = AG.paper_tasks(cfg, 0)
    tr = AG.rollout(cfg, p, tk, jax.random.PRNGKey(3))
    adv, ret = AG.gae(cfg, tr["r"], tr["v"])
    mb = dict(x=tr["x"], a=tr["a"], lp=tr["lp"], adv=jnp.ones_like(adv), ret=ret)
    _, aux = AG.loss_fn(cfg, p, mb)
    assert abs(float(aux["pg"])) < 1e-6        # advantages normalize to 0 and the ratio is 1


def test_carrier_counts():
    f = jnp.array([[0, 0, 0, 0], [0, 1, 0, 1], [2, 2, 3, 3]])
    assert int(AG.freq_count(f)) == 4
    assert abs(float(AG.pulse_carriers(f)) - (1 + 2 + 2) / 3) < 1e-6


def test_eval_returns_the_paper_metrics():
    cfg = tiny()
    p = AG.init_params(cfg, jax.random.PRNGKey(0))
    ev, _ = AG.make_eval(cfg, TK.paper_sampler(0), 1, TK.TEST_SEED, 16)
    out = ev(jax.tree_util.tree_map(lambda q: q[None], p))
    assert set(EV.METRICS) <= set(out)
    assert out["jam"].shape == (1, 1) and float(out["hop"][0, 0]) >= 0


def test_random_phase_sampler_covers_phases():
    tk = jax.vmap(TK.random_phase_sampler(5))(jax.random.split(jax.random.PRNGKey(0), 64))
    assert int(tk.phase.min()) >= 0 and int(tk.phase.max()) < int(E.PATL[5]) and len(set(np.asarray(tk.phase))) > 5


def test_random_baseline_runs():
    m = EV.random_baseline(3, 4, jax.random.PRNGKey(0))
    assert m["sjnr"].shape == (4,) and int(m["freq"].max()) <= 6
