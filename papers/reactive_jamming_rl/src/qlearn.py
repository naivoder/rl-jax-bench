"""The paper's online tabular Q-learning (Sec. II-III, Table I) driven by env.step, as one lax.scan.

The jammer's parameters may change at given steps (segments). Outputs per-episode means and
per-segment reward sums so that adaptation after every change can be scored.
"""
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

import env


class QCfg(NamedTuple):
    alpha: float = 0.1
    gamma: float = 0.95
    eps_start: float = 1.0
    eps_min: float = 0.01
    eps_decay: float = 0.999
    ep_len: int = 200
    n_mod: int = 1
    reward_type: int = env.REWARD_SHANNON
    reset_each_episode: bool = True   # state and jammer threshold reset at episode start
    terminal: bool = False            # cut the bootstrap at episode end


def _seg_params(seg_params, i):
    return jax.tree_util.tree_map(lambda x: x[i], seg_params)


@partial(jax.jit, static_argnames=("cfg", "n_episodes", "n_actions"))
def run(key, q0, eps0, seg_params, change_at, cfg: QCfg, n_episodes: int, n_actions: int):
    """change_at[i] = first step of segment i (change_at[0] = 0, padded with a huge value)."""
    n_seg = change_at.shape[0]

    def step_fn(c, _):
        q, s, js, eps, key, t, seg, seg_sum, seg_cnt, last_ep = c
        seg = jnp.where((seg + 1 < n_seg) & (t >= change_at[jnp.minimum(seg + 1, n_seg - 1)]), seg + 1, seg)
        p = _seg_params(seg_params, seg)
        key, ke, ka, kx = jax.random.split(key, 4)
        greedy = jnp.argmax(q[s])
        a = jnp.where(jax.random.uniform(ke) < eps, jax.random.randint(ka, (), 0, n_actions), greedy)
        js2, d, r, _ = env.step(kx, js, a, p, cfg.n_mod, cfg.reward_type)
        end = last_ep
        boot = jnp.where(end & cfg.terminal, 0.0, cfg.gamma * jnp.max(q[d]))
        q = q.at[s, a].add(cfg.alpha * (r + boot - q[s, a]))
        seg_sum = seg_sum.at[seg].add(r)
        seg_cnt = seg_cnt.at[seg].add(1)
        _, k, _ = env.decode(a, cfg.n_mod)
        return (q, d, js2, eps, key, t + 1, seg, seg_sum, seg_cnt, last_ep), (r, k / env.K, d)

    def episode_fn(c, _):
        q, s, js, eps, key, t, seg, seg_sum, seg_cnt = c
        if cfg.reset_each_episode:
            s = jnp.zeros_like(s)
            js = js._replace(tau_high=jnp.zeros_like(js.tau_high))

        def inner(cc, i):
            cc = cc[:-1] + (i == cfg.ep_len - 1,)
            return step_fn(cc, None)

        cc = (q, s, js, eps, key, t, seg, seg_sum, seg_cnt, jnp.bool_(False))
        cc, (r, pw, d) = jax.lax.scan(inner, cc, jnp.arange(cfg.ep_len))
        q, s, js, eps, key, t, seg, seg_sum, seg_cnt, _ = cc
        eps = jnp.maximum(cfg.eps_min, eps * cfg.eps_decay)
        return (q, s, js, eps, key, t, seg, seg_sum, seg_cnt), (r.mean(), pw.mean(), d.mean())

    p0 = _seg_params(seg_params, 0)
    js = env.reset(p0)
    c = (q0, jnp.int32(0), js, jnp.float32(eps0), key, jnp.int32(0), jnp.int32(0),
         jnp.zeros(n_seg), jnp.zeros(n_seg, jnp.int32))
    c, (r, pw, d) = jax.lax.scan(episode_fn, c, None, length=n_episodes)
    q, _, _, eps, _, _, _, seg_sum, seg_cnt = c
    return dict(q=q, eps=eps, ep_reward=r, ep_power=pw, ep_jam=d, seg_sum=seg_sum, seg_cnt=seg_cnt)


@partial(jax.jit, static_argnames=("cfg", "n_steps", "n_actions"))
def run_steps(key, q0, eps, p, cfg: QCfg, n_steps: int, n_actions: int, s0=0, tau0=0):
    """Fixed jammer, per-step rewards (for curves of reward against steps since a change).

    Episode boundaries every cfg.ep_len steps as in run(); eps held fixed.
    """
    js = env.reset(p, tau0)

    def f(c, t):
        q, s, js, key = c
        if cfg.reset_each_episode:
            first = (t % cfg.ep_len == 0) & (t > 0)
            s = jnp.where(first, 0, s)
            js = js._replace(tau_high=jnp.where(first, 0, js.tau_high))
        key, ke, ka, kx = jax.random.split(key, 4)
        a = jnp.where(jax.random.uniform(ke) < eps, jax.random.randint(ka, (), 0, n_actions), jnp.argmax(q[s]))
        js, d, r, _ = env.step(kx, js, a, p, cfg.n_mod, cfg.reward_type)
        end = (t % cfg.ep_len) == cfg.ep_len - 1
        boot = jnp.where(end & cfg.terminal, 0.0, cfg.gamma * jnp.max(q[d]))
        q = q.at[s, a].add(cfg.alpha * (r + boot - q[s, a]))
        return (q, d, js, key), r

    (q, _, _, _), r = jax.lax.scan(f, (q0, jnp.int32(s0), js, key), jnp.arange(n_steps))
    return r, q
