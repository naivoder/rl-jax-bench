"""The paper's learner (MOCO), its three comparison methods (SAA, OBW, DP-OCO) and the reference policies the regret
of eq. 9 is measured against (the optimal policy on Markov chains, the optimal myopic policy against the counter).

Interface: init(task, key) -> carry; act(carry, task, z, st, key) -> (a, p, carry);
observe(carry, task, a, z_next) -> carry. `st` (the true environment state) is read only by the reference policies.
"""
from functools import partial
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp

import env as E


class Policy(NamedTuple):
    init: Callable
    act: Callable
    observe: Callable


def _n(task):
    return E.n_channels(task)


def thresh(task, p):
    """Eq. 3: transmit where the predicted occupancy is below 1 - alpha."""
    return (p < 1.0 - task["alpha"]).astype(jnp.float32)


def xhat(task, z):
    """Eq. 7: unbiased occupancy estimate from the detector output."""
    return (z.astype(jnp.float32) - task["pfa"]) / (task["pd"] - task["pfa"])


# ---------- the paper's comparison methods ----------
def saa():
    """Sense and avoid: access the channels sensed unoccupied in the most recent slot."""
    return Policy(lambda t, k: jnp.zeros(()),
                  lambda c, t, z, st, k: ((~z).astype(jnp.float32), z.astype(jnp.float32), c),
                  lambda c, t, a, z: c)


def moco(L=5, dg=1.0, beta0=None):
    """MOCO (eqs. 3-8): logistic predictor on L recent observations and actions, OGD with D/(G sqrt k)."""
    def init(task, key):
        n = _n(task)
        b = jnp.zeros((n, 2 * L + 1)) if beta0 is None else jnp.broadcast_to(beta0, (n, 2 * L + 1))
        return dict(beta=b, zh=jnp.zeros((n, L)), ah=jnp.zeros((n, L)), s=jnp.zeros((n, 2 * L + 1)),
                    p=jnp.zeros(n), k=jnp.float32(0))

    def act(c, task, z, st, key):
        zh = jnp.concatenate([z.astype(jnp.float32)[:, None], c["zh"][:, :-1]], 1)
        s = jnp.concatenate([zh, c["ah"], jnp.ones((zh.shape[0], 1))], 1)
        p = jax.nn.sigmoid((c["beta"] * s).sum(1))
        a = thresh(task, p)
        return a, p, dict(c, zh=zh, s=s, p=p)

    def observe(c, task, a, z):
        k = c["k"] + 1
        g = (c["p"] - xhat(task, z))[:, None] * c["s"]
        beta = c["beta"] - dg / jnp.sqrt(k) * g
        ah = jnp.concatenate([a[:, None], c["ah"][:, :-1]], 1)
        return dict(c, beta=beta, ah=ah, k=k)

    return Policy(init, act, observe)


def dpoco(dg=1.0, q0=0.5):
    """DP-OCO: per-channel access probability learned by projected OGD on the linear cost (eq. 2)."""
    def init(task, key):
        return dict(q=jnp.full(_n(task), q0), k=jnp.float32(0))

    def act(c, task, z, st, key):
        a = (jax.random.uniform(key, z.shape) < c["q"]).astype(jnp.float32)
        return a, 1.0 - c["q"], c

    def observe(c, task, a, z):
        k = c["k"] + 1
        q = jnp.clip(c["q"] - dg / jnp.sqrt(k) * (xhat(task, z) - (1.0 - task["alpha"])), 0.0, 1.0)
        return dict(q=q, k=k)

    return Policy(init, act, observe)


def obw(gamma_pow=0.6, burn=10, a0=0.6, eta=None):
    """Online Baum-Welch: recursive online EM for each channel's 2-state HMM, emissions (Pd, Pfa) known."""
    def emis(task, z):
        l1 = jnp.where(z, task["pd"], 1 - task["pd"])
        l0 = jnp.where(z, task["pfa"], 1 - task["pfa"])
        return jnp.stack([l0, l1], -1)

    def init(task, key):
        n = _n(task)
        A = jnp.broadcast_to(jnp.array([[a0, 1 - a0], [1 - a0, a0]]), (n, 2, 2))
        S = jnp.broadcast_to(0.5 * A[:, :, :, None], (n, 2, 2, 2))
        return dict(A=A, S=S, phi=jnp.full((n, 2), 0.5), k=jnp.float32(0), first=jnp.bool_(True))

    def filt(c, task, z):
        B = emis(task, z)
        pred = jnp.einsum("ni,nij->nj", c["phi"], c["A"])
        post = jnp.where(c["first"], 0.5 * B, pred * B)
        post = post / post.sum(1, keepdims=True)
        r = c["phi"][:, :, None] * c["A"] / pred[:, None, :]  # r[l|m]
        k = c["k"] + 1
        g = (k + 1.0) ** (-gamma_pow) if eta is None else jnp.float32(eta)
        eye = jnp.eye(2)
        # S'(i,j,m) = sum_l r(l|m) [(1-g) S(i,j,l) + g d(l=i) d(m=j)]
        S2 = (1 - g) * jnp.einsum("nlm,nijl->nijm", r, c["S"]) + g * jnp.einsum("nim,jm->nijm", r, eye)
        S = jnp.where(c["first"], c["S"], S2)
        Sh = jnp.einsum("nijm,nm->nij", S, post)
        Anew = Sh / Sh.sum(2, keepdims=True)
        A = jnp.where((k > burn) & ~c["first"], Anew, c["A"])
        return dict(A=A, S=S, phi=post, k=jnp.where(c["first"], c["k"], k), first=jnp.bool_(False))

    def act(c, task, z, st, key):
        c = filt(c, task, z)
        p = jnp.einsum("ni,ni->n", c["phi"], c["A"][:, :, 1])
        return thresh(task, p), p, c

    return Policy(init, act, lambda c, t, a, z: c)


# ---------- reference policies for the regret (eq. 9): they know the true parameters ----------
def optimal_markov():
    """The optimal policy on the Markov chains: exact HMM filter with the true transition probabilities."""
    def init(task, key):
        return dict(bM=task["p01"] / (task["p01"] + task["p10"]))

    def act(c, task, z, st, key):
        l1 = jnp.where(z, task["pd"], 1 - task["pd"])
        l0 = jnp.where(z, task["pfa"], 1 - task["pfa"])
        bM = c["bM"] * l1 / (c["bM"] * l1 + (1 - c["bM"]) * l0)
        p = bM * (1 - task["p10"]) + (1 - bM) * task["p01"]
        return thresh(task, p), p, dict(bM=p)

    return Policy(init, act, lambda c, t, a, z: c)


def optimal_myopic_counter():
    """The optimal myopic policy against the counter: eq. 10 evaluated at the true counter."""
    def act(c, task, z, st, key):
        ce = jnp.where(task["immediate"], st["c"] + task["inc"], st["c"])
        p = ce / (task["kap"] + ce)
        return thresh(task, p), p, c

    return Policy(lambda t, k: jnp.zeros(()), act, lambda c, t, a, z: c)


# ---------- rollout ----------
@partial(jax.jit, static_argnums=(0, 1, 4))
def rollout(env, pol, task, key, K):
    """One deployment of K slots for a batch of tasks (leading axis). Returns the per-slot cost summed over
    channels, shape [B, K]."""
    def one(task, key):
        k0, k1, k2, kr = jax.random.split(key, 4)
        st = env.init_state(k0, task)
        z = E.sense(k1, task, st["x"])
        pc = pol.init(task, k2)

        def body(carry, kk):
            st, z, pc = carry
            ka, ke, ks = jax.random.split(kk, 3)
            a, p, pc = pol.act(pc, task, z, st, ka)
            st, x = env.step(ke, task, st, a)
            z2 = E.sense(ks, task, x)
            pc = pol.observe(pc, task, a, z2)
            return (st, z2, pc), E.cost(task, a, x).sum()

        _, out = jax.lax.scan(body, (st, z, pc), jax.random.split(kr, K))
        return out

    return jax.vmap(one)(task, jax.random.split(key, jax.tree.leaves(task)[0].shape[0]))
