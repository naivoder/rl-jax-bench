"""Slot-for-slot agreement with the DLMA authors' environments (recorded traces, tests/fixtures/dlma_env.npz, made by
scripts/official/make_fixtures.py from their unmodified files), plus checks of the multi-node rules."""
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import env as E  # noqa: E402

FIX = np.load(os.path.join(os.path.dirname(__file__), "fixtures", "dlma_env.npz"))
CASES = sorted({k.split("/")[0] for k in FIX.files})


def task_of(name):
    if name.startswith("tdma"):
        return E.make_task([E.neighbor("tdma", slots=np.flatnonzero(FIX[f"{name}/pattern"]))])
    if name.startswith("q"):
        return E.make_task([E.neighbor("q", q=float(FIX[f"{name}/q"]))])
    kind = "fw" if name.startswith("fw") else "eb"
    return E.make_task([E.neighbor(kind, W=int(FIX[f"{name}/W"]), b=2)])


@pytest.mark.parametrize("name", CASES)
def test_matches_author_code(name):
    f = {k: FIX[f"{name}/{k}"] for k in ("a", "u", "a_obs", "o_obs", "r1", "r2", "x", "bo", "cnt")}
    task = task_of(name)
    st = E.init_state(task, 0, jnp.full(E.K, 0.5))
    st = dict(st, x=st["x"].at[0].set(int(f["x"][0])), bo=st["bo"].at[0].set(int(f["bo"][0])),
              cnt=st["cnt"].at[0].set(int(f["cnt"][0])))
    step = jax.jit(E.step_u)
    for t in range(len(f["a"])):
        assert int(st["x"][0]) == f["x"][t], f"slot {t}: intent"
        if name.startswith(("fw", "eb")):
            assert int(st["bo"][0]) == f["bo"][t], f"slot {t}: backoff"
        if name.startswith("eb"):
            assert int(st["cnt"][0]) == min(f["cnt"][t], 2), f"slot {t}: stage"
        u = jnp.array([f["u"][t]] + [0.5] * (E.K - 1), jnp.float32)
        st, o, info = step(task, st, jnp.int32(f["a"][t]), u)
        assert (f["a"][t], int(o)) == (f["a_obs"][t], f["o_obs"][t]), f"slot {t}: obs"
        assert int(info["succ_agent"]) == f["r1"][t] and int(info["succ_other"]) == f["r2"][t]


def test_rates_and_reward():
    """Long-run neighbor rates: q-ALOHA q, FW 2/(W+1); an idle agent's sum throughput equals the neighbor's."""
    key = jax.random.PRNGKey(0)
    for nb, rate in [(E.neighbor("q", q=0.3), 0.3), (E.neighbor("fw", W=3), 0.5), (E.neighbor("fw", W=5), 1 / 3)]:
        task = E.stack([E.make_task([nb])])
        out = E.run_stream(lambda ps, h, r, t, c, k: (jnp.int32(0), ps), 0, task, jnp.array([10 ** 9]), 40000, key)
        assert abs(float(out["r"].mean()) - rate) < 0.01


def test_multi_node_collision():
    task = E.make_task([E.tdma(1), E.neighbor("q", q=1.0)])
    st = E.init_state(task, 0, jnp.zeros(E.K))
    _, o, _ = E.step_u(task, st, jnp.int32(0), jnp.zeros(E.K))
    assert int(o) == 2          # TDMA slot 0 and q-ALOHA(1) collide; the idle agent sees o = 2
    st = E.init_state(task, 1, jnp.zeros(E.K))
    _, o, info = E.step_u(task, st, jnp.int32(0), jnp.zeros(E.K))
    assert int(o) == 1 and bool(info["succ_other"])


def test_change_reinitializes_neighbors():
    stream = E.stack([E.make_task([E.tdma(9)]), E.make_task([E.neighbor("q", q=0.0)])])
    out = E.run_stream(lambda ps, h, r, t, c, k: (jnp.int32(0), ps), 0, stream, jnp.array([100]), 200,
                       jax.random.PRNGKey(1))
    assert float(out["r"][:100].mean()) == pytest.approx(0.9)
    assert float(out["r"][100:].sum()) == 0.0


def test_paper_settings():
    tr, te = E.paper_tasks()
    assert len(tr) == 8 and len(te) == 6
    for X, pat in E.DLMA_CASE1.items():
        assert len(pat) == X
    seq, ch = E.paper_dynamic()
    assert list(ch) == [2000, 4000, 6000] and seq["typ"].shape[0] == 4
