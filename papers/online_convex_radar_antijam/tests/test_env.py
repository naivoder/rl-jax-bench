import jax
import jax.numpy as jnp
import numpy as np

from src import env
from src.jammers import paper_jammer


def _J(kind, **kw):
    J = paper_jammer(kind)
    J.update({k: np.asarray(v) for k, v in kw.items()})
    return J


def _jnp(J):
    return jax.tree_util.tree_map(jnp.asarray, J)


def test_digits_and_reward():
    assert env.DIGITS.shape == (81, 4)
    assert env.jam_index(env.DIGITS[57]) == 57
    assert abs(env.sinr_db(2 / 3) - 2.0) < 1e-9 and abs(env.sinr_db(1.0) - 3.35) < 1e-9


def test_cost_matrix():
    # eq. (5): cost = (c - SINR)/c is zero without overlap and proportional to the jammed share
    U = env.U
    assert U.shape == (81, 81)
    a = env.jam_index([0, 0, 0, 0])
    assert U[a, env.jam_index([1, 1, 1, 1])] == 0.0
    assert abs(U[a, a] - (1 - env.S_J / env.S_U)) < 1e-12
    assert abs(U[a, env.jam_index([0, 0, 1, 1])] - 0.5 * U[a, a]) < 1e-12


def test_paper_smsp_example():
    # paper p. 9: recent pulses [f1,f1,f2,f2] then [f3,f3,f3,f1] -> jam [f1,f2,f3,f3]
    hist = jnp.array([[2, 2, 2, 0], [0, 0, 1, 1], [0, 0, 0, 0]])
    b = env.jam_j(_jnp(paper_jammer("smsp")), hist, jax.random.PRNGKey(0))
    assert b.tolist() == [0, 1, 2, 2]


def test_snj_and_jax_numpy_agree():
    rng = np.random.default_rng(0)
    for kind, kw in [("smsp", dict(smsp_d=[1, 3, 2, 1], smsp_p=[3, 0, 1, 1])), ("smsp", {}),
                     ("snj", dict(snj_p=1.0, snj_D=3)), ("snj", dict(snj_p=0.0, snj_D=1)), ("snj", dict(snj_p=1.0))]:
        J = _J(kind, **kw)
        nj = env.NpJammer(J, rng)
        for n in range(30):
            hist = nj.hist.copy()
            a = int(rng.integers(81))
            bn, r = nj.step(a)
            _, bj, rj = env.step_j(_jnp(J), jnp.asarray(hist), a, jax.random.PRNGKey(n))
            assert bj.tolist() == bn.tolist(), (kind, kw, n)
            assert abs(float(rj) - r) < 1e-6


def test_snj_rule():
    # last two pulses: f1 x5, f2 x3 -> most common f1 (p), second f2
    hist = jnp.array([[0, 0, 0, 1], [0, 0, 1, 1], [2, 2, 2, 2]])
    J = _jnp(paper_jammer("snj"))
    bs = np.stack([np.asarray(env.jam_j(J, hist, jax.random.PRNGKey(i))) for i in range(400)])
    assert set(np.unique(bs[:, 0]).tolist()) == {0, 1}
    assert (bs == bs[:, :1]).all()
    assert abs((bs[:, 0] == 0).mean() - 0.7) < 0.07


def test_stationary_frequencies():
    J = _jnp(paper_jammer("stat"))
    hist = jnp.zeros((3, 4), jnp.int32)
    keys = jax.random.split(jax.random.PRNGKey(0), 3000)
    bs = jax.vmap(lambda k: env.step_j(J, hist, 80, k)[1])(keys)
    idx = np.asarray(bs) @ env.POW
    for pat, p in [([0, 0, 1, 1], 0.2), ([0, 0, 0, 0], 0.4), ([1, 1, 1, 1], 0.4)]:
        assert abs((idx == np.dot(pat, env.POW)).mean() - p) < 0.03
    # all-f3 is never jammed
    r = jax.vmap(lambda k: env.step_j(J, hist, 80, k)[2])(keys)
    assert float(r.min()) == 1.0
