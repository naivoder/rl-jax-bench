"""The learners run end to end, and the tabular learner reproduces the testbed paper's two cleanest results."""
import json
import os

import numpy as np
import pytest

import eval as EV
import train as TR


def train_tab(scenario, tmp, seeds=2, lrs="0.5", tag=None):
    TR.main(["--algo", "tabq", "--scenario", scenario, "--seeds", str(seeds), "--lrs", lrs, "--out", str(tmp)]
            + (["--tag", tag] if tag else []))
    return json.load(open(os.path.join(tmp, tag or f"tabq_{scenario}", "curve.json")))


def test_tabular_s1_converges_within_five_episodes(tmp_path):
    c = train_tab("S1", tmp_path)
    g = np.array(c["greedy_return"])                      # [agents, episodes]; greedy episode played before training
    assert (g[:, 0] < -40).all()                          # untrained: random tie-breaks, about -73
    assert (g[:, 1:] == 100).all()                        # optimal from the second episode on (paper: within five)


def test_tabular_s2_stops_at_one_third_of_the_optimum(tmp_path):
    c = train_tab("S2", tmp_path, seeds=3)
    final = np.array(c["greedy_return"])[:, -20:].mean()
    assert 28 < final < 38                                # paper: sub-optimal 33 = 100 * 1/3 (non-Markov hopper)


@pytest.mark.parametrize("algo", ["dqn", "ppo"])
def test_deep_learner_train_and_eval(algo, tmp_path):
    tag = f"{algo}_tiny"
    TR.main(["--algo", algo, "--scenario", "S1", "--iters", "2", "--chunk", "2", "--log_every", "2", "--n_envs", "4",
             "--grad_steps", "1", "--hidden", "16", "--seeds", "1", "--lrs", "1e-3", "--tag", tag,
             "--out", str(tmp_path)])
    r = EV.eval_row(tag, str(tmp_path))
    assert r["scenario"] == "S1" and len(r["ret"]) == 1
    assert -100 <= r["ret"][0] <= 100
    assert abs(r["succ"][0] + r["fail"][0] - r["tx"][0]) < 1e-6
