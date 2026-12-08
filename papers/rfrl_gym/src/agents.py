"""Deep learners of the multi-agent follow-up paper (RLlib DQN and PPO, feed-forward) in JAX, vmapped over agents
(seeds x learning rates) so one jitted program trains a whole row.

  dqn   feed-forward double + dueling DQN with replay of whole episodes
  ppo   feed-forward PPO with separate policy / value MLPs

The input is the occupancy of the channels at the previous step (detect bits or classify labels, exactly the
observation of the environment), the channel-valid mask, and the radio's own mission settings (reward mode,
observation mode, target label). The tabular Q-learner of the testbed paper is in tabular.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax

import env as E

A_DIM = E.C_MAX + 1          # action 0 = no transmission, k = channel k-1
NLAB = E.N_MAX + 1           # classify one-hot: entity labels 1..N_MAX + "multi-entity collision"
F_OBS = E.C_MAX * (2 + NLAB) + 2 + E.N_MAX


# ----------------------------------------------------------------------------- features
def features(tk, true):
    """tk: Task (batched leading dims allowed), true [..., C_MAX] labels at t -> [..., F_OBS]."""
    C = tk.C[..., None]
    ch = jnp.arange(E.C_MAX)
    valid = (ch < C).astype(jnp.float32)
    occ = (true > 0).astype(jnp.float32)
    lab = jnp.where(true == tk.N[..., None] + 1, NLAB, true)          # collision -> last slot
    oh = jax.nn.one_hot(lab - 1, NLAB) * (true > 0)[..., None] * tk.classify[..., None, None]
    per = jnp.concatenate([valid[..., None], occ[..., None], oh], -1).reshape(true.shape[:-1] + (-1,))
    desc = [tk.jam[..., None].astype(jnp.float32), tk.classify[..., None].astype(jnp.float32),
            jax.nn.one_hot(tk.target - 1, E.N_MAX) * tk.jam[..., None]]
    return jnp.concatenate([per] + desc, -1)


def action_mask(tk):
    return jnp.concatenate([jnp.ones(tk.C.shape + (1,), bool), jnp.arange(E.C_MAX) < tk.C[..., None]], -1)


# ----------------------------------------------------------------------------- networks
def _dense(k, i, o, scale=None):
    lim = np.sqrt(6.0 / (i + o)) if scale is None else scale
    return dict(W=jax.random.uniform(k, (i, o), minval=-lim, maxval=lim), b=jnp.zeros(o))


def _mlp_init(k, sizes):
    ks = jax.random.split(k, len(sizes))
    return [_dense(kk, i, o) for kk, i, o in zip(ks, sizes[:-1], sizes[1:])]


def _mlp(ls, x, act):
    for l in ls:
        x = act(x @ l["W"] + l["b"])
    return x


@dataclass(frozen=True)
class Cfg:
    algo: str = "dqn"            # dqn | ppo
    hidden: int = 256
    n_envs: int = 64
    T: int = 100
    iters: int = 2000
    gamma: float = 0.99
    # DQN
    buf_eps: int = 2048          # episodes kept per agent
    batch_eps: int = 16          # episodes per gradient step (x T transitions)
    grad_steps: int = 8          # per iteration (per n_envs collected episodes)
    target_every: int = 100      # gradient steps between hard target copies
    eps_frac: float = 0.2        # exploration anneals from 1 to eps_end over this fraction of the iterations
    eps_end: float = 0.02
    huber: float = 1.0
    # PPO
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    n_mb: int = 4
    ent: float = 0.01
    vcoef: float = 0.5
    grad_clip: float = 10.0

    @property
    def is_q(self):
        return self.algo == "dqn"


def init_params(cfg: Cfg, key):
    ks = jax.random.split(key, 6)
    D, H = F_OBS, cfg.hidden
    if cfg.algo == "dqn":
        return dict(torso=_mlp_init(ks[0], (D, H, H)), head=_dense(ks[1], H, A_DIM + 1))
    if cfg.algo == "ppo":
        return dict(pi=_mlp_init(ks[0], (D, H, H)), pih=_dense(ks[1], H, A_DIM, 0.01),
                    v=_mlp_init(ks[2], (D, H, H)), vh=_dense(ks[3], H, 1))
    raise ValueError(cfg.algo)


def net(cfg, p, x):
    """x [..., D] -> q [..., A] (dqn) or (logits [..., A], value [...]) (ppo)."""
    if cfg.algo == "dqn":
        return _duel(p["head"], _mlp(p["torso"], x, jax.nn.relu))
    zp = _mlp(p["pi"], x, jnp.tanh)
    zv = _mlp(p["v"], x, jnp.tanh)
    return zp @ p["pih"]["W"] + p["pih"]["b"], (zv @ p["vh"]["W"] + p["vh"]["b"])[..., 0]


def _duel(l, z):
    o = z @ l["W"] + l["b"]
    adv = o[..., 1:]
    return o[..., :1] + adv - adv.mean(-1, keepdims=True)


def masked(q, mask):
    return jnp.where(mask, q, -1e9)


# ----------------------------------------------------------------------------- episode rollout (shared)
def rollout(cfg, p, tk, key, mode, eps=0.0):
    """Run one episode in every task of the batch tk (leading dim B).
    mode: 'greedy' | 'eps' | 'sample' (policy). Returns dict of [T, B] arrays + true labels [T+1, B, C]."""
    B = tk.C.shape[0]
    T = int(cfg.T)
    k0, key = jax.random.split(key)
    st, true0 = jax.vmap(E.reset)(tk, jax.random.split(k0, B))
    mask = action_mask(tk)

    def f(c, k):
        st, true = c
        out = net(cfg, p, features(tk, true))
        k1, k2, k3 = jax.random.split(k, 3)
        if cfg.is_q:
            q = masked(out, mask)
            g = q.argmax(-1)
            rnd = jax.random.categorical(k1, jnp.where(mask, 0.0, -1e9))
            a = jnp.where(jax.random.uniform(k2, (B,)) < eps, rnd, g) if mode == "eps" else g
            logp = v = jnp.zeros(B)
        else:
            logits, v = out
            logits = masked(logits, mask)
            a = jax.random.categorical(k1, logits) if mode != "greedy" else logits.argmax(-1)
            logp = jnp.take_along_axis(jax.nn.log_softmax(logits), a[:, None], -1)[:, 0]
        st2, true2, r, _ = jax.vmap(E.step)(tk, st, a - 1, jax.random.split(k3, B))
        return (st2, true2), dict(a=a, r=r, logp=logp, v=v, true=true)
    c, tr = jax.lax.scan(f, (st, true0), jax.random.split(key, T))
    tr["true_last"] = c[1]
    return tr


# ----------------------------------------------------------------------------- generic trainer
def _adam():
    return optax.chain(optax.scale_by_adam(eps=1e-5))


def _sgd_update(cfg, opt, p, os_, g, lr):
    g = optax.clip_by_global_norm(cfg.grad_clip).update(g, optax.EmptyState())[0]
    u, os_ = opt.update(g, os_, p)
    p = jax.tree_util.tree_map(lambda a, b: a - lr * b, p, u)
    return p, os_


def _repeat(tk, n):
    """n copies of one task along a new leading axis."""
    return jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (n,) + x.shape), tk)


def make_trainer(cfg: Cfg, scenario: E.Task):
    """scenario: one Task (no batch axis) with T = cfg.T. Returns (init(key, lr) -> state, iterate(state) -> state),
    both meant to be vmapped over agents."""
    opt = _adam()
    T = cfg.T

    def init(key, lr):
        k1, k2 = jax.random.split(key)
        p = init_params(cfg, k1)
        s = dict(p=p, os=opt.init(p), key=k2, it=jnp.int32(0), lr=lr, gs=jnp.int32(0))
        if cfg.is_q:
            s["tp"] = p
            s["buf"] = dict(true=jnp.zeros((cfg.buf_eps, T + 1, E.C_MAX), jnp.int8),
                            a=jnp.zeros((cfg.buf_eps, T), jnp.int8), r=jnp.zeros((cfg.buf_eps, T), jnp.int8))
            s["n"] = jnp.int32(0)
            s["ptr"] = jnp.int32(0)
        return s

    # ---------------------------------------------------- DQN
    def q_loss(p, tp, true, a, r):
        """true [T+1, B, C], a [T, B] (index 0..A-1), r [T, B]."""
        B = a.shape[1]
        tkb = _repeat(_repeat(scenario, B), T + 1)
        x = features(tkb, true)
        mask = action_mask(tkb)
        q = net(cfg, p, x)
        qt = net(cfg, tp, x)
        an = masked(q[1:], mask[1:]).argmax(-1)
        boot = jnp.take_along_axis(qt[1:], an[..., None], -1)[..., 0]
        tt = jnp.arange(T)[:, None]
        y = r + cfg.gamma * jnp.where(tt + 1 <= T - 1, boot, 0.0)            # no bootstrap after the last step
        pred = jnp.take_along_axis(q[:-1], a[..., None], -1)[..., 0]
        d = pred - jax.lax.stop_gradient(y)
        hd = cfg.huber
        return jnp.where(jnp.abs(d) < hd, 0.5 * d ** 2, hd * (jnp.abs(d) - 0.5 * hd)).mean()

    def iterate_q(s):
        key, k1, k2, k3 = jax.random.split(s["key"], 4)
        frac = s["it"] / (cfg.iters * cfg.eps_frac)
        eps = jnp.maximum(cfg.eps_end, 1.0 - (1.0 - cfg.eps_end) * frac)
        tr = rollout(cfg, s["p"], _repeat(scenario, cfg.n_envs), k2, "eps", eps)
        true = jnp.concatenate([tr["true"], tr["true_last"][None]], 0)          # [T+1, B, C]
        slots = (s["ptr"] + jnp.arange(cfg.n_envs)) % cfg.buf_eps
        buf = s["buf"]
        buf = dict(true=buf["true"].at[slots].set(true.transpose(1, 0, 2).astype(jnp.int8)),
                   a=buf["a"].at[slots].set(tr["a"].T.astype(jnp.int8)),
                   r=buf["r"].at[slots].set(tr["r"].T.astype(jnp.int8)))
        n = jnp.minimum(s["n"] + cfg.n_envs, cfg.buf_eps)
        ptr = (s["ptr"] + cfg.n_envs) % cfg.buf_eps

        def gstep(c, k):
            p, os_, tp, gs = c
            b = jax.random.randint(k, (cfg.batch_eps,), 0, n)
            l, g = jax.value_and_grad(q_loss)(p, tp, buf["true"][b].transpose(1, 0, 2).astype(jnp.int32),
                                              buf["a"][b].T.astype(jnp.int32), buf["r"][b].T.astype(jnp.float32))
            p, os_ = _sgd_update(cfg, opt, p, os_, g, s["lr"])
            gs = gs + 1
            tp = jax.tree_util.tree_map(lambda a, b_: jnp.where(gs % cfg.target_every == 0, a, b_), p, tp)
            return (p, os_, tp, gs), l
        (p, os_, tp, gs), ls = jax.lax.scan(gstep, (s["p"], s["os"], s["tp"], s["gs"]),
                                             jax.random.split(k3, cfg.grad_steps))
        s2 = dict(s, p=p, os=os_, tp=tp, gs=gs, key=key, it=s["it"] + 1, buf=buf, n=n, ptr=ptr)
        return s2, dict(ret=tr["r"].sum(0).mean(), loss=ls.mean())

    # ---------------------------------------------------- PPO
    def ppo_loss(p, x, a, logp0, adv, ret, mask):
        logits, v = net(cfg, p, x)
        lsm = jax.nn.log_softmax(masked(logits, mask))
        logp = jnp.take_along_axis(lsm, a[..., None], -1)[..., 0]
        ratio = jnp.exp(logp - logp0)
        pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv).mean()
        ent = -(jnp.where(mask, jnp.exp(lsm) * lsm, 0.0)).sum(-1).mean()
        return pg + cfg.vcoef * ((v - ret) ** 2).mean() - cfg.ent * ent

    def iterate_pg(s):
        key, k1, k2, k3 = jax.random.split(s["key"], 4)
        tk = _repeat(scenario, cfg.n_envs)
        tr = rollout(cfg, s["p"], tk, k2, "sample")
        r, v = tr["r"], tr["v"]

        def gae(c, xs):
            adv_n, v_n, first = c
            r_, v_ = xs
            nv = jnp.where(first, 0.0, v_n)
            na = jnp.where(first, 0.0, adv_n)
            d = r_ + cfg.gamma * nv - v_
            adv = d + cfg.gamma * cfg.lam * na
            return (adv, v_, False), adv
        _, adv = jax.lax.scan(gae, (jnp.zeros(cfg.n_envs), jnp.zeros(cfg.n_envs), True), (r, v), reverse=True)
        ret = adv + v
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        tkb = _repeat(tk, T)
        x = features(tkb, tr["true"])
        mask = action_mask(tkb)

        def epoch(c, k):
            p, os_ = c
            perm = jax.random.permutation(k, cfg.n_envs).reshape(cfg.n_mb, -1)

            def mb(c2, ii):
                p, os_ = c2
                sub = lambda z: z[:, ii]  # noqa: E731
                g = jax.grad(ppo_loss)(p, sub(x), sub(tr["a"]), sub(tr["logp"]), sub(adv), sub(ret), sub(mask))
                return _sgd_update(cfg, opt, p, os_, g, s["lr"]), None
            return jax.lax.scan(mb, (p, os_), perm)[0], None
        (p, os_), _ = jax.lax.scan(epoch, (s["p"], s["os"]), jax.random.split(k3, cfg.epochs))
        return dict(s, p=p, os=os_, key=key, it=s["it"] + 1), dict(ret=r.sum(0).mean(), loss=jnp.float32(0))

    return init, (iterate_q if cfg.is_q else iterate_pg)


# ----------------------------------------------------------------------------- evaluation
def eval_policy(cfg, p, tk, key, n_rep=1):
    """Each task in tk (leading dim B) run n_rep episodes; DQN greedy, PPO sampled. Returns rewards [n_rep, T, B] and
    channels [n_rep, T, B] (-1 = no transmission)."""
    mode = "greedy" if cfg.is_q else "sample"

    def one(k):
        tr = rollout(cfg, p, tk, k, mode)
        return tr["r"], tr["a"] - 1
    return jax.lax.map(one, jax.random.split(key, n_rep))
