import json
import os

import jax
import numpy as np

import agents as A
import env as E
import eval as EV
import realtrace as TC
import train as TR


def test_rollout_is_reproducible_and_random_mode_differs():
    net = A.Net()
    p = A.init(net, jax.random.PRNGKey(0))
    t = jax.tree_util.tree_map(jax.numpy.asarray, E.paper_settings()["VIID_arb_g4"])
    f = lambda m: A.rollout(net, p, t, jax.random.PRNGKey(1), 50, 0.1, mode=m)
    a, b = f("net"), f("net")
    assert np.array_equal(a["a"], b["a"]) and not np.array_equal(a["a"], f("random")["a"])


def test_tiny_training_and_evaluation(tmp_path):
    TR.RUNS = str(tmp_path)
    TR.main(["--setting", "VIID_arb_g4", "--lrs", "1e-3,1e-4", "--seeds", "2", "--iters", "10", "--chunk", "5",
             "--T", "16", "--n_envs", "8", "--batch", "8", "--buf", "64", "--n_val", "8", "--eps_iters", "5",
             "--tag", "dqn_VIID_arb_g4"])
    d = json.load(open(os.path.join(tmp_path, "train_dqn_VIID_arb_g4.json")))
    assert set(d["flat"]) == {"0.001", "0.0001"} and len(d["curve"]) == 2 and len(d["curve"][0]["val"]) == 4
    params, lr = EV.load_params(str(tmp_path), "dqn_VIID_arb_g4")
    assert params["l0"]["w"].shape == (2, 256, 200) and lr in ("0.001", "0.0001")
    r = EV.evaluate_setting("VIID_arb_g4", params, T=30, n=2)
    assert len(r["dqn_seed_means"]) == 2 and -1 <= r["dqn_mean"] <= 1 and -1 <= r["myopic_mean"] <= 1


def test_evaluation_worlds_do_not_depend_on_other_settings():
    names, tj, ks = EV.all_worlds(n=2)
    assert len(names) == 27 and ks.shape[0] == 54 and tj["M"].shape[0] == 54


def test_trace_pipeline_on_synthetic_data(tmp_path):
    rng = np.random.default_rng(0)
    L = 400
    d = (rng.random((L, 16)) < np.linspace(0.1, 0.9, 16)[None]).astype(int)
    f = tmp_path / "trace.csv"
    np.savetxt(f, np.concatenate([np.arange(1, L + 1)[:, None], d], 1), delimiter=",", header="index," + ",".join(
        f"channel{i}" for i in range(16)), comments="", fmt="%d")
    trn, tst, keep = TC.load(path=str(f))
    assert trn.shape == (240, 16) and tst.shape == (160, 16) and not trn[:, 8:].any()
    assert keep.tolist() == list(range(8))              # the 8 channels with the lowest good rate
    p, rs = TC.train_dqn(trn[:100], jax.random.PRNGKey(0), epochs=2)
    assert rs.shape == (200,)
    r = TC.rollout(A.Net(), p, tst)
    assert r.shape == (160,) and set(np.unique(np.asarray(r))) <= {-1.0, 1.0}
    assert np.isfinite(TC.discounted(r))
