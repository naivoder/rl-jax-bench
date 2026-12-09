"""The model-aware Optimal reference reproduces the paper's Optimal lines (Fig. 5) and the closed forms."""
import os
import sys

import jax
import jax.numpy as jnp

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import env as E  # noqa: E402
import optimal as R  # noqa: E402


def test_optimal_values():
    big = jnp.array([10 ** 9], jnp.int32)
    cases = [([E.neighbor("fw", W=4)], 0.700), ([E.tdma(3), E.neighbor("q", q=0.6)], 0.54),
             ([E.neighbor("q", q=0.3)], 0.7), ([E.tdma(4)], 1.0), ([E.neighbor("fw", W=2)], 2 / 3),
             ([E.tdma(2), E.neighbor("q", q=0.1)], 0.90)]
    for nbs, val in cases:
        st = E.stack([E.make_task(nbs)])
        pol, p0 = R.optimal_policy(st, big)
        r = jax.jit(lambda k: E.run_stream(pol, p0, st, big, 30000, k)["r"].mean())(jax.random.PRNGKey(0))
        assert abs(float(r) - val) < 0.012


def test_eb_optimum():
    assert abs(R.eb_mdp_value(3) - 0.8462) < 1e-3          # the paper's Optimal line for EB-ALOHA(3): 0.845
    assert abs(R.eb_mdp_value(2) - 0.785) < 2e-3
