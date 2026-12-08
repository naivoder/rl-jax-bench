import jax.numpy as jnp
import numpy as np

import env as E


def evader_actions(s, phase=0, T=64, A=0, B=5):
    """Schedule-aware lazy evasion with two frequencies: keep the frequency on intercept units; on a transmit unit
    switch only if the current frequency was intercepted in the latest I-run (the two-frequency behavior of Fig. 8)."""
    P, L, spj = np.array(E.PAT[s]), int(E.PATL[s]), int(E.IS_SPJ[s])
    acts, cur, run, prev = [], A, set(), 0
    for t in range(T):
        f = []
        if spj:
            for n in range(4):
                sym = P[(t * 4 + n + phase) % L]
                if sym:
                    run = run if prev else set(); run.add(cur)
                elif cur in run:
                    cur = A if cur == B else B
                f.append(cur); prev = sym
        else:
            sym = P[(t + phase) % L]
            if sym:
                run = run if prev else set(); run.add(cur)
            elif cur in run:
                cur = A if cur == B else B
            f = [cur] * 4; prev = sym
        acts.append(sum(f[n] * 6 ** n for n in range(4)))
    return jnp.array(acts)


def test_evader_zero_jam_all_paper_schedules():
    for s in range(8):
        o, r, jam = E.rollout_fixed(E.paper_task(s), evader_actions(s))
        assert int(jam.sum()) == 0, (s, jam)
        assert float(np.abs(np.array(o[:, 0]) - 3.13).max()) < 0.35
        assert float(r.min()) >= 0.75 - 1e-6


def test_hopnum_matches_paper():
    # Tables IV/V: TWM-RPPO HopNum MPJ 31/21/15/25, SPJ 127 each; a zero-jam policy needs no more hops than that
    for s, h in enumerate([31, 21, 15, 25, 127, 127, 127, 127]):
        fs = E.decode(evader_actions(s))
        assert int(E.hop_count(fs)) <= h, (s, int(E.hop_count(fs)))


def test_constant_freq_gets_spot_jammed():
    for s in range(8):
        o, r, jam = E.rollout_fixed(E.paper_task(s), jnp.zeros(64, jnp.int32))
        assert int(jam.sum()) > 0
        assert float(o[:, 0].min()) < -10


def test_barrage_covers_neighbors():
    # MPJ_1: intercept freq 0 then 1 (span 1 <= 2c) -> BJ centered 0, covers 0..1; transmit on 1 -> jammed
    t = E.paper_task(0)
    a = jnp.array([0, 1 + 6 + 36 + 216, 1 + 6 + 36 + 216, 5 * (1 + 6 + 36 + 216)])
    o, r, jam = E.rollout_fixed(t, a)
    assert int(jam[2]) == 4 and int(jam[3]) == 0


def test_phase_shift_breaks_fixed_evader():
    o, r, jam = E.rollout_fixed(E.paper_task(3, phase=3), evader_actions(3))
    assert int(jam.sum()) > 0


def test_penalty():
    t = E.paper_task(0)
    st = E.reset(t)
    _, _, r, info = E.step(t, st, jnp.int32(0 + 1 * 6 + 2 * 36 + 3 * 216))
    assert int(info["u"]) == 4 and abs(float(r) - (1.0 - 0.5)) < 1e-6


def test_flat_reading_is_exact_3p13():
    o, r, jam = E.rollout_fixed(E.paper_task(0), evader_actions(0))
    np.testing.assert_allclose(np.array(o[:, 0]), 3.13, atol=1e-4)


def test_lambda_reading_reveals_carrier():
    t = E.paper_task(0, reading=1)
    st = E.reset(t)
    _, o0, _, _ = E.step(t, st, jnp.int32(0))
    _, o5, _, _ = E.step(t, st, jnp.int32(5 * (1 + 6 + 36 + 216)))
    assert float(o0[0]) > float(o5[0]) + 0.5


def test_encode_decode_roundtrip():
    a = jnp.arange(E.NA)
    assert bool((E.encode(E.decode(a)) == a).all())


def test_spj_intercepts_inside_one_pulse():
    # SPJ_1 pulse 0 is (I T T T): the subpulse 0 frequency is intercepted and jams subpulses 1-3 of the same pulse
    t = E.paper_task(4)
    _, o, r, info = E.step(t, E.reset(t), jnp.int32(0))
    assert int(info["jam"]) == 3


def test_mpj_pattern_period():
    # MPJ_1 = IITT: a constant carrier is jammed on every transmit pulse after the first intercept pulse
    _, _, jam = E.rollout_fixed(E.paper_task(0), jnp.zeros(8, jnp.int32))
    assert list(np.array(jam) > 0) == [False, False, True, True, False, False, True, True]
