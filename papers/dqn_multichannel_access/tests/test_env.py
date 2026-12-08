import jax
import jax.numpy as jnp
import numpy as np

import agents as A
import env as E

S = E.paper_settings()


def run_fixed_policy(task, policy, T=4000, seed=0):
    """policy(prev_a, prev_o, state) -> a (python). Returns mean reward."""
    task = jax.tree_util.tree_map(jnp.asarray, task)
    st = E.init_state(task, jax.random.PRNGKey(seed))
    key = jax.random.PRNGKey(seed + 1)
    rs, a, o = [], None, None
    for t in range(T):
        key, k = jax.random.split(key)
        a = policy(a, o, st)
        st, o, r, gm = E.step(task, st, jnp.int32(a), k)
        rs.append(float(r))
    return np.mean(rs)


def test_setting_counts():
    assert len(S) == 5 + 8 + 8 + 6
    assert all(t["M"].shape == (E.KMAX, E.N) for t in S.values())


def test_table_transition_rate():
    t = jax.tree_util.tree_map(jnp.asarray, S["VIIB_rr_p0.8"])
    st = E.init_state(t, jax.random.PRNGKey(0))
    key = jax.random.PRNGKey(1)
    adv = 0
    for _ in range(3000):
        key, k = jax.random.split(key)
        k0 = int(st["k"])
        st, *_ = E.step(t, st, jnp.int32(0), k)
        adv += int(st["k"]) == (k0 + 1) % 16
    assert abs(adv / 3000 - 0.8) < 0.03


def test_masks_from_channel_file():
    t = jax.tree_util.tree_map(jnp.asarray, S["VIIC_arb5"])
    st = dict(E.init_state(t, jax.random.PRNGKey(0)), k=jnp.int32(0))
    gm = E.good_mask(t, st)
    assert int(gm.sum()) == 1 and bool(gm[13])
    t4 = jax.tree_util.tree_map(jnp.asarray, S["VIID_arb_g4"])
    assert set(np.nonzero(np.asarray(E.good_mask(t4, dict(st, k=jnp.int32(1)))))[0]) == {10, 7, 12, 2}


def test_theorem1_algorithm1():
    """Algorithm 1 (p >= 0.5) earns 2p - 1 per slot on single-channel round robin (Eq. 12)."""
    def alg1(pa, po, st):
        if pa is None:
            return int(st["k"])            # the initial subset is known (Theorem 1)
        return (pa + 1) % 16 if bool(po) else pa
    m = run_fixed_policy(S["VIIB_rr_p0.9"], alg1, 3000)
    assert abs(m - 0.8) < 0.04


def test_theorem1_algorithm2():
    """Algorithm 2 (p < 0.5) earns 1 - 2p per slot."""
    task = E.table_task(E.subsets_to_M([[i] for i in range(16)]), 16, 0.2)

    def alg2(pa, po, st):
        if pa is None:
            return int(st["k"])
        return pa if bool(po) else (pa + 1) % 16
    m = run_fixed_policy(task, alg2, 3000)
    assert abs(m - 0.6) < 0.04


def test_corr_family():
    t = jax.tree_util.tree_map(jnp.asarray, S["VIIIA_neg1"])
    st = E.init_state(t, jax.random.PRNGKey(3))
    gm = np.asarray(E.good_mask(t, st))
    x = np.asarray(st["x"])
    assert gm[0] == x[0] and gm[8] == x[1] and gm[1] == (not x[0])
    p = jax.tree_util.tree_map(jnp.asarray, S["VIIIA_pos1"])
    gm = np.asarray(E.good_mask(p, st))
    assert gm[0] == gm[7] == x[0] and gm[8] == gm[15] == x[1]


def _myopic_reward(name, T=4000):
    t = jax.tree_util.tree_map(lambda x: jnp.asarray(x), S[name])
    net = A.Net()
    p = A.init(net, jax.random.PRNGKey(0))
    out = jax.jit(lambda k: A.rollout(net, p, t, k, T, 0.0, True))(jax.random.PRNGKey(1))
    return float(out["mr"][50:].mean())


def test_myopic_matches_theorem1():
    for name, target in [("VIIB_rr_p0.9", 0.8), ("VIIB_rr_p0.75", 0.5)]:
        assert abs(_myopic_reward(name) - target) < 0.05, name


def test_myopic_beats_random_on_correlated():
    assert _myopic_reward("VIIIA_neg1") > 0.5          # random play earns about 0 there


def test_seq_feats_match_rollout_window():
    a = jnp.array([3, 5, 5, 1], jnp.int8)
    o = jnp.array([True, False, True, True])
    X = A.seq_feats(a, o)
    W = jnp.zeros((E.WIN, E.N))
    for t in range(4):
        assert np.allclose(X[t], W.reshape(-1))
        W = jnp.concatenate([E.obs_vec(a[t], o[t])[None], W[:-1]])
    assert np.allclose(X[4], W.reshape(-1))
    assert float(X[1][3]) == 1.0 and float(X[2][5]) == -1.0      # newest slot first: +1 on channel 3, -1 on channel 5


def test_network_shapes():
    net = A.Net()
    p = A.init(net, jax.random.PRNGKey(0))
    assert A.apply(net, p, jnp.zeros((7, net.in_dim))).shape == (7, E.N)
    assert net.in_dim == E.N * E.N == 256 and p["l0"]["w"].shape == (256, 200) and p["l1"]["w"].shape == (200, 200)
