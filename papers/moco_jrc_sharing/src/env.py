"""The paper's two interference environments: N sub-channels, transmit-or-not per channel, noisy sensing.

Timing: at slot k the radio holds z[k] (sensing of x[k]) and picks a[k] for slot k+1; the slot cost is
a[k] * (x[k+1] - (1 - alpha)) per channel (eq. 2 with the realized occupancy, as in the regret of eq. 9).

Scenarios (Sec. 4):
- Markov (4.1): independent two-state chains, p01 and p10 drawn uniformly on (0, 1) per channel; the initial state
  is drawn from the chain's stationary distribution.
- Counter (4.2, the adversarial scenario): c[0] = 0, c + 1 when the channel is accessed, max(c - 1, 0) otherwise,
  occupied with probability c / (1 + c) (eq. 10). `immediate=False` (default) draws the occupancy of slot k+1 from
  the counter before the action a[k] (the paper states that transitions do not depend on the recent a[k]);
  `immediate=True` uses the counter after a[k].
"""
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp


class Env(NamedTuple):
    init_state: Callable
    step: Callable


def markov_task(key, n=32, alpha=0.75, pd=0.9, pfa=0.001):
    k1, k2 = jax.random.split(key)
    return dict(p01=jax.random.uniform(k1, (n,)), p10=jax.random.uniform(k2, (n,)),
                alpha=jnp.float32(alpha), pd=jnp.float32(pd), pfa=jnp.float32(pfa))


def counter_task(key=None, n=32, alpha=0.75, pd=0.9, pfa=0.001, kap=1.0, inc=1.0, immediate=False):
    """Eq. 10 has kap = 1; `inc` is the counter's step on access. `key` is unused (the task is deterministic)."""
    return dict(kap=jnp.full(n, kap, jnp.float32), inc=jnp.full(n, inc, jnp.float32),
                alpha=jnp.float32(alpha), pd=jnp.float32(pd), pfa=jnp.float32(pfa),
                immediate=jnp.bool_(immediate))


def n_channels(task):
    return (task["p01"] if "p01" in task else task["kap"]).shape[0]


def _markov_init(key, task):
    n = n_channels(task)
    k1, _, _ = jax.random.split(key, 3)
    pi = task["p01"] / (task["p01"] + task["p10"])
    x = jax.random.uniform(k1, (n,)) < pi
    return dict(x=x)


def _markov_step(key, task, st, a):
    """Advance from slot k to k+1 under action a (applied in slot k+1). Returns state, x[k+1]."""
    n = st["x"].shape[0]
    ku, _, _, _ = jax.random.split(key, 4)
    u = jax.random.uniform(ku, (n,))
    x = jnp.where(st["x"], u >= task["p10"], u < task["p01"])
    return dict(x=x), x


def _counter_init(key, task):
    n = n_channels(task)
    return dict(x=jnp.zeros(n, bool), c=jnp.zeros(n))


def _counter_step(key, task, st, a):
    n = st["x"].shape[0]
    _, _, ka, _ = jax.random.split(key, 4)
    c = st["c"]
    c_new = jnp.where(a > 0, c + task["inc"], jnp.maximum(c - 1.0, 0.0))
    ce = jnp.where(task["immediate"], c_new, c)
    x = jax.random.uniform(ka, (n,)) < ce / (task["kap"] + ce)
    return dict(x=x, c=c_new), x


MARKOV = Env(_markov_init, _markov_step)
COUNTER = Env(_counter_init, _counter_step)


def sense(key, task, x):
    """Detector output: occupied channels are detected with Pd, idle ones raise a false alarm with Pfa."""
    return jax.random.uniform(key, x.shape) < jnp.where(x, task["pd"], task["pfa"])


def cost(task, a, x):
    return a * (x.astype(jnp.float32) - (1.0 - task["alpha"]))
