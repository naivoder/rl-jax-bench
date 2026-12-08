"""Recurrent PPO (the paper's RPPO, Sec. III-D) and its memoryless PPO ablation.

Network (eqs. 26-28): shared MLP encoder -> two independent LSTMs (actor, critic) -> linear heads; softmax over the
flat |A| = 6^4 = 1296 action space. Input = [SJNR_t / 10, I_t] (eq. 8). PPO loss eqs. 29-31 with GAE. The memoryless
PPO replaces each LSTM by a dense tanh layer of the same width.
Everything is vmapped over runs (schedule x learning rate x seed); each run has its own lr and schedule.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import optax

import env as E

X_DIM = 2


@dataclass(frozen=True)
class Cfg:
    H: int = 64                  # pulses per training episode (Table III: T_env = 64, one CPI)
    n_envs: int = 128            # parallel episodes per iteration (not printed in the paper)
    iters: int = 1000
    epochs: int = 20             # Table III. The reproduction runs use 8 (see README)
    n_mb: int = 2                # minibatches per epoch (not printed in the paper)
    gamma: float = 0.98          # Table III
    lam: float = 0.8             # Table III
    clip: float = 0.2            # Table III
    c1: float = 1.0              # Table III
    c2: float = 0.01             # Table III
    max_grad: float = 0.5        # Table III
    enc: int = 128               # widths are not printed in the paper
    hid: int = 128
    recurrent: bool = True       # False = the paper's memoryless PPO
    v_scale: float = 0.05        # value head predicts return x v_scale


def _dense(k, i, o, scale=None):
    w = jax.nn.initializers.orthogonal(scale if scale is not None else jnp.sqrt(2.0))(k, (i, o))
    return dict(W=w, b=jnp.zeros(o))


def _lstm_init(k, i, h):
    k1, k2 = jax.random.split(k)
    return dict(Wx=jax.nn.initializers.glorot_uniform()(k1, (i, 4 * h)),
                U=jax.nn.initializers.orthogonal()(k2, (h, 4 * h)),
                b=jnp.zeros(4 * h).at[h:2 * h].set(1.0))


def init_params(cfg, key):
    ks = jax.random.split(key, 6)
    p = dict(e1=_dense(ks[0], X_DIM, cfg.enc), e2=_dense(ks[1], cfg.enc, cfg.enc),
             pi=_dense(ks[2], cfg.hid, E.NA, 0.01), v=_dense(ks[3], cfg.hid, 1, 1.0))
    if cfg.recurrent:
        p["la"] = _lstm_init(ks[4], cfg.enc, cfg.hid)
        p["lc"] = _lstm_init(ks[5], cfg.enc, cfg.hid)
    else:
        p["fa"] = _dense(ks[4], cfg.enc, cfg.hid)
        p["fc"] = _dense(ks[5], cfg.enc, cfg.hid)
    return p


def make_x(obs):
    return jnp.concatenate([obs[..., :1] / 10.0, obs[..., 1:2]], -1)


def _enc(p, x):
    h = jnp.tanh(x @ p["e1"]["W"] + p["e1"]["b"])
    return jnp.tanh(h @ p["e2"]["W"] + p["e2"]["b"])


def _cell(lp, c, z):
    H = lp["U"].shape[0]
    cc, h = c[..., :H], c[..., H:]
    i, fg, g, o = jnp.split(z @ lp["Wx"] + lp["b"] + h @ lp["U"], 4, -1)
    c2 = jax.nn.sigmoid(fg) * cc + jax.nn.sigmoid(i) * jnp.tanh(g)
    h2 = jax.nn.sigmoid(o) * jnp.tanh(c2)
    return jnp.concatenate([c2, h2], -1), h2


def zero_carry(cfg, n):
    return jnp.zeros((n, 4 * cfg.hid))


def step(cfg, p, carry, x):
    z = _enc(p, x)
    if cfg.recurrent:
        ca, ha = _cell(p["la"], carry[..., :2 * cfg.hid], z)
        cc, hc = _cell(p["lc"], carry[..., 2 * cfg.hid:], z)
        carry = jnp.concatenate([ca, cc], -1)
    else:
        ha = jnp.tanh(z @ p["fa"]["W"] + p["fa"]["b"])
        hc = jnp.tanh(z @ p["fc"]["W"] + p["fc"]["b"])
    lg = ha @ p["pi"]["W"] + p["pi"]["b"]
    v = (hc @ p["v"]["W"] + p["v"]["b"])[..., 0] / cfg.v_scale
    return carry, lg, v


def unroll_h(cfg, p, xs):
    """xs [T, B, X] -> actor features [T, B, H], values [T, B] (logits are formed later, per step, to save memory)."""
    z = _enc(p, xs)
    if cfg.recurrent:
        c0 = zero_carry(cfg, xs.shape[1])
        def f(c, z_):
            ca, ha = _cell(p["la"], c[..., :2 * cfg.hid], z_)
            cc, hc = _cell(p["lc"], c[..., 2 * cfg.hid:], z_)
            return jnp.concatenate([ca, cc], -1), (ha, hc)
        ha, hc = jax.lax.scan(f, c0, z)[1]
    else:
        ha = jnp.tanh(z @ p["fa"]["W"] + p["fa"]["b"])
        hc = jnp.tanh(z @ p["fc"]["W"] + p["fc"]["b"])
    return ha, (hc @ p["v"]["W"] + p["v"]["b"])[..., 0] / cfg.v_scale


def rollout(cfg, p, tasks_, key, greedy=False):
    """tasks_: Task batch [n]. Runs H pulses from reset. Returns trajectory dict [H, n, ...]."""
    n = tasks_.sched.shape[0]
    st = jax.vmap(E.reset)(tasks_)

    def f(c, k):
        st, obs, carry = c
        x = make_x(obs)
        carry, lg, v = step(cfg, p, carry, x)
        a = (lg.argmax(-1) if greedy else jax.random.categorical(k, lg)).astype(jnp.int32)
        lp = jnp.take_along_axis(jax.nn.log_softmax(lg), a[:, None], -1)[:, 0]
        st, obs2, r, info = jax.vmap(E.step)(tasks_, st, a)
        return (st, obs2, carry), dict(x=x, a=a, lp=lp, v=v, r=r, jam=info["jam"], sjnr=info["sjnr"],
                                       f=info["f"])
    c0 = (st, jnp.zeros((n, 2)).at[:, 0].set(E.SNR_DB), zero_carry(cfg, n))
    return jax.lax.scan(f, c0, jax.random.split(key, cfg.H))[1]


def gae(cfg, r, v):
    def f(c, inp):
        adv_n, v_n = c
        rt, vt = inp
        a = rt + cfg.gamma * v_n - vt + cfg.gamma * cfg.lam * adv_n
        return (a, vt), a
    z = jnp.zeros(r.shape[1:])
    adv = jax.lax.scan(f, (z, z), (r, v), reverse=True)[1]
    return adv, adv + v


def loss_fn(cfg, p, mb):
    ha, v = unroll_h(cfg, p, mb["x"])

    @jax.checkpoint
    def head(pi, h, a):                  # one time step: the [B, 1296] logits are never stored for backward
        lps = jax.nn.log_softmax(h @ pi["W"] + pi["b"])
        return jnp.take_along_axis(lps, a[:, None], -1)[:, 0], -(jnp.exp(lps) * lps).sum(-1)
    lp, ent_t = jax.lax.map(lambda z: head(p["pi"], z[0], z[1]), (ha, mb["a"]))
    ratio = jnp.exp(lp - mb["lp"])
    adv = (mb["adv"] - mb["adv"].mean()) / (mb["adv"].std() + 1e-8)
    pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv).mean()
    vl = (((v - mb["ret"]) * cfg.v_scale) ** 2).mean()
    ent = ent_t.mean()
    return pg + cfg.c1 * vl - cfg.c2 * ent, dict(pg=pg, vl=vl, ent=ent)


def paper_tasks(cfg, sched):
    """The paper setting of schedule `sched` (an integer 0..7) repeated over the n_envs parallel episodes."""
    return jax.vmap(lambda _: E.paper_task(sched))(jnp.arange(cfg.n_envs))


def _opt(cfg):
    return optax.chain(optax.clip_by_global_norm(cfg.max_grad), optax.scale_by_adam(eps=1e-5))


def init_run(cfg, key):
    p = init_params(cfg, key)
    return dict(p=p, os=_opt(cfg).init(p), key=jax.random.fold_in(key, 0), it=jnp.int32(0))


def train_iter(cfg, ts, lr, sched):
    key, _, kr, ku = jax.random.split(ts["key"], 4)       # four-way split kept as is; the second key is unused
    tasks_ = paper_tasks(cfg, sched)
    tr = rollout(cfg, ts["p"], tasks_, kr)
    adv, ret = gae(cfg, tr["r"], tr["v"])
    data = dict(x=tr["x"], a=tr["a"], lp=tr["lp"], adv=adv, ret=ret)
    opt = _opt(cfg)
    mbs = cfg.n_envs // cfg.n_mb

    def epoch(c, k):
        def mb_step(c, idx):
            p, os_ = c
            mb = jax.tree_util.tree_map(lambda d: d[:, idx], data)
            (l, aux), g = jax.value_and_grad(partial(loss_fn, cfg), has_aux=True)(p, mb)
            u, os_ = opt.update(g, os_, p)
            p = jax.tree_util.tree_map(lambda a, b: a - lr * b, p, u)
            return (p, os_), aux
        perm = jax.random.permutation(k, cfg.n_envs).reshape(cfg.n_mb, mbs)
        return jax.lax.scan(mb_step, c, perm)
    (p, os_), aux = jax.lax.scan(epoch, (ts["p"], ts["os"]), jax.random.split(ku, cfg.epochs))
    aux = jax.tree_util.tree_map(jnp.mean, aux)
    aux["ret"] = tr["r"].mean()
    aux["jam"] = tr["jam"].sum(0).mean() * 64.0 / cfg.H
    return dict(p=p, os=os_, key=key, it=ts["it"] + 1), aux


def make_block(cfg, n):
    def block(ts, lr, sched):
        return jax.lax.scan(lambda t, _: train_iter(cfg, t, lr, sched), ts, None, length=n)
    return jax.jit(jax.vmap(block))


def freq_count(f):
    """f [H, 4] carrier indices of one episode -> number of distinct carriers used (paper FreqNum)."""
    return (jax.nn.one_hot(f.reshape(-1), E.NF).sum(0) > 0).sum()


def pulse_carriers(f):
    """f [H, 4] -> mean number of distinct carriers within one pulse."""
    return (jax.nn.one_hot(f, E.NF).sum(1) > 0).sum(-1).mean()


def make_eval(cfg, sampler, n_tasks, seed, H, greedy=True):
    """Evaluation on n_tasks tasks drawn from sampler with PRNGKey(seed); same tasks for every run.
    Returns per-run: per-task mean reward [n], JamNum per CPI [n], mean SJNR [n], HopNum per CPI [n],
    FreqNum [n], mean distinct carriers per pulse [n] and the reward curve [H]."""
    tk = jax.vmap(sampler)(jax.random.split(jax.random.PRNGKey(seed), n_tasks))
    ecfg = Cfg(**{**cfg.__dict__, "H": H})

    def run(p):
        tr = rollout(ecfg, p, tk, jax.random.PRNGKey(seed + 7), greedy=greedy)
        return dict(rew=tr["r"].mean(0), jam=tr["jam"].sum(0) * 64.0 / H, sjnr=tr["sjnr"].mean(0),
                    curve=tr["r"].mean(1), hop=jax.vmap(E.hop_count, in_axes=1)(tr["f"]) * 64.0 / H,
                    freq=jax.vmap(freq_count, in_axes=1)(tr["f"]),
                    upp=jax.vmap(pulse_carriers, in_axes=1)(tr["f"]))
    return jax.jit(jax.vmap(run)), tk
