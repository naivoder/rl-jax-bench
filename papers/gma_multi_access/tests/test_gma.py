"""GMA plumbing: product of Gaussians, tokens, one training step, the test update, the training CLI, DLMA smoke."""
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
SRC = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, SRC)
import dlma as D  # noqa: E402
import env as E  # noqa: E402
import gma as G  # noqa: E402
import gma_train as GT  # noqa: E402
import streams as C  # noqa: E402
import tokens as A  # noqa: E402


def test_gaussian_product():
    rng = np.random.default_rng(3)
    mu = rng.normal(size=(5, 1, G.D))
    var = rng.uniform(0.2, 2.0, size=(5, 1, G.D))
    Gw, mean, v = G.posterior(jnp.zeros((5, 1)), jnp.asarray(1 / var), jnp.asarray(mu / var), jnp.ones(5, bool))
    P = (1 / var).sum(0)
    assert np.allclose(v, 1 / P, rtol=1e-5)
    assert np.allclose(mean, (mu / var).sum(0) / P, rtol=1e-4, atol=1e-6)
    _, mean2, _ = G.posterior(jnp.zeros((5, 1)), jnp.asarray(1 / var), jnp.asarray(mu / var),
                              jnp.array([1, 1, 0, 0, 0], bool))
    P2 = (1 / var[:2]).sum(0)
    assert np.allclose(mean2, (mu[:2] / var[:2]).sum(0) / P2, rtol=1e-4, atol=1e-6)


def test_gate_is_a_distribution():
    p = G.init(jax.random.PRNGKey(0))
    c = jax.random.normal(jax.random.PRNGKey(1), (10, G.CD))
    g, prec, pm = G.enc_factors(p["enc"], c)
    Gw, mean, var = G.posterior(g, prec, pm, jnp.ones(10, bool))
    assert Gw.shape == (3,) and abs(float(Gw.sum()) - 1) < 1e-5 and bool((var > 0).all())


def test_tokens():
    t = A.token(jnp.arange(6))
    assert t.shape == (6, A.TOK)
    assert float(t[5].sum()) == 0.0                       # no history yet
    assert np.allclose(np.asarray(t[1]), [1, 0, 0, 1, 0, 1])    # listened, saw one transmission, reward 1
    assert np.allclose(np.asarray(t[3]), [0, 1, 0, 1, 0, 1])    # transmitted, success


def test_test_update_keeps_encoder_fixed():
    p = G.init(jax.random.PRNGKey(0))
    opt = G.make_opt(3e-3)
    os_ = G.opt_init(p, opt)
    rng = np.random.default_rng(0)
    batch = dict(win21=jnp.asarray(rng.integers(0, 6, (16, A.L + 1))), ah=jnp.asarray(rng.uniform(-1, 1, 16)),
                 r=jnp.asarray(rng.integers(0, 2, 16).astype(np.float32)))
    p2, _ = G.test_update(p, os_, batch, jnp.zeros(G.D), jax.random.PRNGKey(2), opt, 0.9, 0.005)
    same = jax.tree_util.tree_map(lambda a, b: bool(jnp.array_equal(a, b)), p["enc"], p2["enc"])
    assert all(jax.tree_util.tree_leaves(same))
    assert not bool(jnp.array_equal(p["q1"]["l1"]["w"], p2["q1"]["l1"]["w"]))
    assert not bool(jnp.array_equal(p["actor"]["i"]["w"], p2["actor"]["i"]["w"]))


def test_training_cli_and_protocols(tmp_path):
    """Tiny end-to-end run: train, then the zero-update and Fig. 5 protocols on one task, a Fig. 6 stream."""
    out = tmp_path / "t"
    cmd = [sys.executable, os.path.join(SRC, "gma_train.py"), "--tag", "tiny", "--out", str(out), "--seeds", "1",
           "--episodes", "2", "--gsteps", "3", "--nc", "50", "--eval_every", "1", "--n_val", "8"]
    subprocess.run(cmd, check=True, capture_output=True, env=dict(os.environ, JAX_PLATFORMS="cpu"))
    import json
    import pickle
    assert (out / "tiny.pkl").exists() and (out / "tiny_best.pkl").exists()
    log = json.load(open(out / "train_tiny.json"))
    assert len(log["curve"]) == 2 and len(log["best"]["ep"]) == 1
    d = pickle.load(open(out / "tiny_best.pkl", "rb"))
    p = jax.tree_util.tree_map(lambda x: jnp.asarray(x[0]), d["params"])
    _, te = E.paper_tasks()
    s, c = C.stationary(E.stack([te["TDMA(4)"]] * 2))
    key = jax.random.PRNGKey(0)
    r0 = GT.gma_score(p, s, c, 400, key, "none")["r"]
    r1 = GT.gma_score(p, s, c, 400, key, "fig5", n_grad=2)["r"]
    assert r0.shape == r1.shape == (2, 400)
    assert np.array_equal(r0[:, :200], r1[:, :200])        # the first update comes after slot 200
    seq, ch = E.paper_dynamic()
    dyn = {k: v[None] for k, v in seq.items()}
    out6 = GT.gma_score(p, dyn, ch[None], 2100, key, "fig6", n_grad=1)
    assert out6["r"].shape == (1, 2100)


def test_dlma_smoke():
    _, te = E.paper_tasks()
    s, c = C.stationary(E.stack([te["q-ALOHA(0.8)"]] * 2))
    out = D.dlma_score(s, c, 400, jax.random.PRNGKey(0))
    assert out["r"].shape == (2, 400) and np.isfinite(out["r"]).all()
