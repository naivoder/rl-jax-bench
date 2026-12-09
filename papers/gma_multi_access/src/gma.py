"""GMA (Liu et al., arXiv 2412.03850): context-based encoder with a mixture of experts + soft actor-critic.

State s: last L = 20 (a, o) tokens (tokens.token). Context transition c = (s, a, r, s'). Encoder: shared MLP
(64, 64), gate Softmax(mean_u Linear([MLP(c_u), c_u])), M linear experts -> Gaussian factors, product over the
context per expert, z = sum_m G_m z_m (dim 6). Actor: input layer, one residual block, output (mu, log sigma) of a
tanh-normal; a = 1 iff the sample >= 0. Two critics (3-layer MLPs) + soft-updated targets. Eqs. (7)-(15).
Meta-test (Alg. 2): encoder fixed; context = latest U transitions; at scheduled slots one gradient step of the
critics, actor and temperature on the test-task buffer.
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax

import tokens as A
import env as E

H, D, L = 64, 6, A.L
SD = L * A.TOK
CD = 2 * SD + 2


def _dense(k, i, o):
    lim = np.sqrt(6.0 / (i + o))
    return dict(w=jax.random.uniform(k, (i, o), minval=-lim, maxval=lim), b=jnp.zeros(o))


def _lin(p, x):
    return x @ p["w"] + p["b"]


def init(key, M=3):
    ks = list(jax.random.split(key, 20))
    enc = dict(m1=_dense(ks[0], CD, H), m2=_dense(ks[1], H, H), gate=_dense(ks[2], H + CD, M),
               ex=dict(w=jnp.stack([_dense(k, H, 2 * D)["w"] for k in jax.random.split(ks[3], M)]),
                       b=jnp.zeros((M, 2 * D))))
    actor = dict(i=_dense(ks[4], SD + D, H), r1=_dense(ks[5], H, H), r2=_dense(ks[6], H, H), o=_dense(ks[7], H, 2))
    q = lambda k: dict(l1=_dense(k[0], SD + 1 + D, H), l2=_dense(k[1], H, H), l3=_dense(k[2], H, 1))
    q1, q2 = q(ks[8:11]), q(ks[11:14])
    return dict(enc=enc, actor=actor, q1=q1, q2=q2, q1t=q1, q2t=q2, log_alpha=jnp.zeros(()))


# ----------------------------------------------------------------------------- encoder
def enc_factors(enc, c):
    """c (..., CD) -> per-transition gate logits (..., M), precision (..., M, D), precision*mean (..., M, D)."""
    h = jax.nn.relu(_lin(enc["m2"], jax.nn.relu(_lin(enc["m1"], c))))
    g = _lin(enc["gate"], jnp.concatenate([h, c], -1))
    e = jnp.einsum("...h,mho->...mo", h, enc["ex"]["w"]) + enc["ex"]["b"]
    mu, s = e[..., :D], e[..., D:]
    var = jnp.clip(jax.nn.softplus(s), 1e-7, None)
    return g, 1.0 / var, mu / var


def posterior(g, prec, pm, valid):
    """Sum factors over the context axis (-3 for prec/pm, -2 for g) with a validity mask; returns gate weights,
    per-expert mean and variance."""
    v = valid.astype(jnp.float32)
    n = jnp.maximum(v.sum(), 1.0)
    G = jax.nn.softmax((g * v[:, None]).sum(0) / n)
    P = (prec * v[:, None, None]).sum(0)
    mean = (pm * v[:, None, None]).sum(0) / P
    return G, mean, 1.0 / P


def sample_z(key, G, mean, var):
    zm = mean + jnp.sqrt(var) * jax.random.normal(key, mean.shape)
    return (G[:, None] * zm).sum(0)


def kl(mean, var):
    return 0.5 * jnp.sum(var + mean ** 2 - 1.0 - jnp.log(var))


# ----------------------------------------------------------------------------- actor / critics
def actor_dist(actor, s, z):
    x = jnp.concatenate([s, z], -1)
    h = jax.nn.relu(_lin(actor["i"], x))
    h = jax.nn.relu(h + _lin(actor["r2"], jax.nn.relu(_lin(actor["r1"], h))))
    o = _lin(actor["o"], h)
    return o[..., 0], jnp.clip(o[..., 1], -20.0, 2.0)


def actor_sample(actor, s, z, key):
    mu, ls = actor_dist(actor, s, z)
    u = mu + jnp.exp(ls) * jax.random.normal(key, mu.shape)
    ah = jnp.tanh(u)
    logp = -0.5 * ((u - mu) / jnp.exp(ls)) ** 2 - ls - 0.5 * jnp.log(2 * jnp.pi) - jnp.log(1 - ah ** 2 + 1e-6)
    return ah, logp


def qval(q, s, ah, z):
    x = jnp.concatenate([s, ah[..., None], z], -1)
    return _lin(q["l3"], jax.nn.relu(_lin(q["l2"], jax.nn.relu(_lin(q["l1"], x)))))[..., 0]


def feats(win):
    """win (..., L) token indices -> (..., SD)."""
    return A.token(win).reshape(win.shape[:-1] + (SD,))


def ctx_vec(win21, a, r):
    """win21 (..., L+1) tokens: s = first L, s' = last L."""
    return jnp.concatenate([feats(win21[..., :L]), a[..., None].astype(jnp.float32), r[..., None],
                            feats(win21[..., 1:])], -1)


# ----------------------------------------------------------------------------- losses
def sac_losses(p, batch, z, key, gamma, train_enc_kl=None):
    """batch: win21 (B, L+1), ah (B,), r (B,). z (D,) for this task (gradient flows into the critic loss only)."""
    s, s2 = feats(batch["win21"][:, :L]), feats(batch["win21"][:, 1:])
    B = s.shape[0]
    zb = jnp.broadcast_to(z, (B, D))
    zd = jax.lax.stop_gradient(zb)
    k1, k2 = jax.random.split(key)
    alpha = jnp.exp(p["log_alpha"])
    a_next, lp2 = actor_sample(p["actor"], s2, zd, k1)
    qt = jnp.minimum(qval(p["q1t"], s2, a_next, zd), qval(p["q2t"], s2, a_next, zd))
    y = jax.lax.stop_gradient(batch["r"] + gamma * (qt - alpha * lp2))
    jq = jnp.mean((qval(p["q1"], s, batch["ah"], zb) - y) ** 2) + jnp.mean((qval(p["q2"], s, batch["ah"], zb) - y) ** 2)
    return jq


def actor_loss(actor, p, s, z, key):
    a, lp = actor_sample(actor, s, z, key)
    q = jnp.minimum(qval(p["q1"], s, a, z), qval(p["q2"], s, a, z))
    return jnp.mean(jax.lax.stop_gradient(jnp.exp(p["log_alpha"])) * lp - q), lp


def make_opt(lr):
    return optax.adam(lr)


def opt_init(p, opt):
    return dict(qe=opt.init((p["q1"], p["q2"], p["enc"])), q=opt.init((p["q1"], p["q2"])),
                actor=opt.init(p["actor"]), alpha=opt.init(p["log_alpha"]))


def train_step(p, os_, batches, ctxs, key, opt, gamma, beta, eta, train_enc=True):
    """One gradient step summed over tasks. batches: per-task dicts with leading axis K; ctxs: (K, NE, CD) and
    validity (K, NE) (meta-test passes the cached posterior instead, see test_update)."""
    Kt = batches["r"].shape[0]
    keys = jax.random.split(key, 3 * Kt + 1)

    def qe_loss(qe):
        q1, q2, enc = qe
        pp = dict(p, q1=q1, q2=q2, enc=enc)
        g, prec, pm = enc_factors(enc, ctxs["c"])
        tot, kls, zs = 0.0, 0.0, []
        for k in range(Kt):
            G, mean, var = posterior(g[k], prec[k], pm[k], ctxs["valid"][k])
            z = sample_z(keys[k], G, mean, var)
            zs.append(z)
            tot = tot + sac_losses(pp, jax.tree_util.tree_map(lambda x: x[k], batches), z, keys[Kt + k], gamma)
            kls = kls + jnp.sum(jax.vmap(kl)(mean, var))
        return tot + beta * kls, (jnp.stack(zs), tot)

    (lq, (zs, jq)), gq = jax.value_and_grad(qe_loss, has_aux=True)((p["q1"], p["q2"], p["enc"]))
    u, os_qe = opt.update(gq, os_["qe"], (p["q1"], p["q2"], p["enc"]))
    q1, q2, enc = optax.apply_updates((p["q1"], p["q2"], p["enc"]), u)
    p = dict(p, q1=q1, q2=q2, enc=enc)
    zs = jax.lax.stop_gradient(zs)
    s_all = feats(batches["win21"][:, :, :L])                                 # (K, B, SD)
    zb = jnp.broadcast_to(zs[:, None], s_all.shape[:2] + (D,))

    def al(actor):
        l, lp = actor_loss(actor, p, s_all.reshape(-1, SD), zb.reshape(-1, D), keys[-1])
        return l, lp
    (la, lp), ga = jax.value_and_grad(al, has_aux=True)(p["actor"])
    u, os_a = opt.update(ga, os_["actor"], p["actor"])
    p = dict(p, actor=optax.apply_updates(p["actor"], u))
    ent_tgt = -1.0
    galpha = jax.grad(lambda la_: jnp.mean(-jnp.exp(la_) * jax.lax.stop_gradient(lp + ent_tgt)))(p["log_alpha"])
    u, os_al = opt.update(galpha, os_["alpha"], p["log_alpha"])
    p = dict(p, log_alpha=optax.apply_updates(p["log_alpha"], u))
    soft = lambda t, s: jax.tree_util.tree_map(lambda a_, b_: eta * b_ + (1 - eta) * a_, t, s)
    p = dict(p, q1t=soft(p["q1t"], p["q1"]), q2t=soft(p["q2t"], p["q2"]))
    return p, dict(os_, qe=os_qe, actor=os_a, alpha=os_al), dict(jq=jq, la=la)


def test_update(p, os_, batch, z, key, opt, gamma, eta):
    """Meta-test step (Alg. 2, lines 14-19): critics, actor, temperature; encoder fixed; z from the context."""
    k1, k2 = jax.random.split(key)
    jq, gq = jax.value_and_grad(lambda qq: sac_losses(dict(p, q1=qq[0], q2=qq[1]), batch, z, k1, gamma))(
        (p["q1"], p["q2"]))
    u, os_q = opt.update(gq, os_["q"], (p["q1"], p["q2"]))
    q1, q2 = optax.apply_updates((p["q1"], p["q2"]), u)
    p = dict(p, q1=q1, q2=q2)
    s = feats(batch["win21"][:, :L])
    zb = jnp.broadcast_to(z, (s.shape[0], D))
    (la, lp), ga = jax.value_and_grad(lambda ac: actor_loss(ac, p, s, zb, k2), has_aux=True)(p["actor"])
    u, os_a = opt.update(ga, os_["actor"], p["actor"])
    p = dict(p, actor=optax.apply_updates(p["actor"], u))
    galpha = jax.grad(lambda la_: jnp.mean(-jnp.exp(la_) * jax.lax.stop_gradient(lp - 1.0)))(p["log_alpha"])
    u, os_al = opt.update(galpha, os_["alpha"], p["log_alpha"])
    p = dict(p, log_alpha=optax.apply_updates(p["log_alpha"], u))
    soft = lambda t, s_: jax.tree_util.tree_map(lambda a_, b_: eta * b_ + (1 - eta) * a_, t, s_)
    p = dict(p, q1t=soft(p["q1t"], p["q1"]), q2t=soft(p["q2t"], p["q2"]))
    return p, dict(os_, q=os_q, actor=os_a, alpha=os_al)


# ----------------------------------------------------------------------------- acting on one task stream
def act(p, win, ctx_stats, key):
    """ctx_stats: (g (U, M), prec (U, M, D), pm (U, M, D), valid (U,)). Empty context -> z ~ N(0, I)."""
    k1, k2 = jax.random.split(key)
    g, prec, pm, valid = ctx_stats
    G, mean, var = posterior(g, prec, pm, valid)
    z_post = sample_z(k1, G, mean, var)
    z = jnp.where(valid.any(), z_post, jax.random.normal(k1, (D,)))
    ah, _ = actor_sample(p["actor"], feats(win), z, k2)
    return ah, z
