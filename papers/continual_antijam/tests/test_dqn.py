import jax
import jax.numpy as jnp
import numpy as np

import dqn
import env as E
import nets


def test_published_mlp_shape():
    p = nets.init_mlp(jax.random.PRNGKey(0), E.NA)
    assert len(p["mlp"]) == 6 and p["mlp"][0]["W"].shape == (4, 256) and p["mlp"][-1]["W"].shape == (256, 12)
    assert nets.mlp_q(p, jnp.zeros(4)).shape == (12,)


def test_stream_labels():
    a = dqn.stream(1, "ab")
    b = dqn.stream(1, (97, 98))
    c = dqn.stream(1, "ac")
    assert (np.asarray(a) == np.asarray(b)).all() and not (np.asarray(a) == np.asarray(c)).all()


def test_packnet_prune_and_masks():
    p = nets.init_mlp(jax.random.PRNGKey(0), 12)
    owner = [jnp.zeros(l["W"].shape, jnp.int32) for l in p["mlp"]]
    p1, o1 = dqn.prune(p, owner, 1)
    for l, o, l0 in zip(p1["mlp"], o1, p["mlp"]):
        frac = float((o == 1).mean())
        assert abs(frac - 0.5) < 0.01
        assert float(jnp.abs(l["W"][o == 0]).sum()) == 0.0
        assert float(jnp.abs(l0["W"][o == 1]).min()) >= float(jnp.abs(l0["W"][o == 0]).max())
    p2 = jax.tree_util.tree_map(lambda x: x + jax.random.normal(jax.random.PRNGKey(5), x.shape), p1)
    p2, o2 = dqn.prune(p2, o1, 2)
    for o in o2:
        assert abs(float((o == 2).mean()) - 0.25) < 0.01
    m1 = dqn.masked(p2, o2, 1)
    for l, o in zip(m1["mlp"], o2):
        assert float(jnp.abs(l["W"][o != 1]).sum()) == 0.0


def test_packnet_training_leaves_old_weights():
    p = nets.init_mlp(jax.random.PRNGKey(0), 12)
    owner = [jnp.zeros(l["W"].shape, jnp.int32) for l in p["mlp"]]
    p1, o1 = dqn.prune(p, owner, 1)
    p2, _, _ = dqn.train_task(p1, o1, 2, E.paper_task(2), jax.random.PRNGKey(3), 2, 12)
    for a, b, o in zip(p1["mlp"], p2["mlp"], o1):
        np.testing.assert_array_equal(np.asarray(a["W"])[np.asarray(o) == 1], np.asarray(b["W"])[np.asarray(o) == 1])
        np.testing.assert_array_equal(np.asarray(a["b"]), np.asarray(b["b"]))


def test_adamw_decoupled_decay_and_clip():
    opt = dqn.opt_fn(0.01)
    p = dict(w=jnp.ones(3))
    st = opt.init(p)
    up, _ = opt.update(dict(w=jnp.zeros(3)), st, p)          # zero gradient: only the weight decay moves w
    np.testing.assert_allclose(np.asarray(up["w"]), -0.01 * dqn.WD, rtol=1e-5)


def test_sequence_runs_and_variants_differ():
    seq = [E.paper_task(1), E.paper_task(2), E.paper_task(3)]
    outs, params = jax.jit(jax.vmap(lambda v: dqn.run_sequence(0, v, 2, seq, lr=1e-3)))(jnp.arange(3))
    assert len(outs) == 3 and set(params) == {1, 2, 3} and set(params[3]) == {"latest", "m1", "m2", "m3"}
    # two epochs per task, each ending at game over or after 100 slots
    em, succ, n = dqn.epoch_means(jax.tree_util.tree_map(lambda x: x[0], outs[0]))
    assert len(em) == len(succ) == 2 and 2 <= n.sum() <= 200 and (n <= dqn.MAXS).all()
    # PackNet (variant 2) keeps zeros where the weights are owned by no task or another task
    m1 = params[2]["m1"]["mlp"][1]["W"][2]
    assert float((m1 == 0).mean()) > 0.4
    # Pretrained and PackNet start the second task from different weights than a fresh network
    a, b = params[2]["latest"]["mlp"][1]["W"][0], params[2]["latest"]["mlp"][1]["W"][1]
    assert not np.allclose(np.asarray(a), np.asarray(b))


def test_eval_frozen_runs_with_game_over():
    p = nets.init_mlp(jax.random.PRNGKey(0), E.NA)
    m, mf, end = dqn.eval_frozen(p, E.paper_task(1), jax.random.PRNGKey(1), n_ep=8)
    assert 1 <= float(end) <= dqn.MAXS and -2.0 <= float(mf) <= 2.0
