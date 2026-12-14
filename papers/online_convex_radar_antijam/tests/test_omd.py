import numpy as np

from src import omd
from src.env import S_J, S_U, sinr_db
from src.jammers import paper_jammer
from src.metrics import pulses_to_hold


def test_pulses_to_hold():
    r_hi = (10 ** 0.32 - S_J) / (S_U - S_J)               # fraction unjammed that gives 3.2 dB
    assert sinr_db(r_hi) > 3.0
    m = np.concatenate([np.zeros(50), np.full(100, r_hi)])
    assert pulses_to_hold(m, w=10) == 60                   # the first window of 10 pulses above 3 dB ends at pulse 60
    assert pulses_to_hold(np.full(100, 0.5)) is None
    assert pulses_to_hold(np.full(100, r_hi)) == 10


def test_random_is_two_thirds():
    # a uniformly random radar is jammed on one third of the subpulses whatever the jammer does
    for kind in ("stat", "smsp", "snj"):
        r = np.mean([omd.run(paper_jammer(kind), omd.make("random"), 400, s).mean() for s in range(5)])
        assert abs(r - 2 / 3) < 0.03, kind
        assert abs(sinr_db(r) - 2.0) < 0.15


def test_omd_ome_learns_stationary():
    r = omd.run(paper_jammer("stat"), omd.make("ome", 10.0, 0), 200, 0)
    assert r[50:].mean() > 0.95


def test_baselines_learn_stationary_slower():
    J = paper_jammer("stat")
    ame = omd.run(J, omd.make("ame", 0.3), 600, 0)
    exp3 = omd.run(J, omd.make("exp3", 0.1), 600, 0)
    assert ame[400:].mean() > 0.97          # full-column gradient: fast
    assert exp3[:100].mean() < 0.8 and exp3[500:].mean() > exp3[:100].mean()   # bandit feedback: slow start, improves


def test_ome_reactive_with_own_pulse_history():
    # one past own pulse indexes the strategy: SMSP is then learnable within a few thousand pulses
    r = omd.run(paper_jammer("smsp"), omd.make("ome", 30.0, 1, mode="a"), 3000, 0)
    assert r[-500:].mean() > 0.97


def test_ome_literal_history_stays_new():
    # k = 2 (pulse, jam) pairs: almost every history is new in a few thousand pulses, play stays near random
    r = omd.run(paper_jammer("smsp"), omd.make("ome", 30.0, 2, mode="ab"), 3000, 0)
    assert abs(r[-1000:].mean() - 2 / 3) < 0.05
