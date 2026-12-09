"""DLMA trained from scratch on the test stream, as in GMA's Fig. 5 (and the DLMA author code, run_DQN.py /
DQN_brain.py): 20-slot state, 64-64 ReLU network with one output per (action, node), alpha = 0 (sum of the two
node values), epsilon 1 -> x0.995 per slot -> 0.005, memory 1000, batch 64, RMSprop 1e-3, target copy every 20
learning steps, gamma 0.9; learning every 5 slots from slot 150 (GMA Sec. V-C). Never reset at a change."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax

import tokens as A
import streams as C
import env as E

L, SD = A.L, A.L * A.TOK


def he(k, i, o):
    return dict(w=jax.random.normal(k, (i, o)) * np.sqrt(2.0 / i), b=jnp.zeros(o))


def init(key):
    k = jax.random.split(key, 3)
    return dict(l0=he(k[0], SD, 64), l1=he(k[1], 64, 64), out=he(k[2], 64, 4))


def qnet(p, s):
    x = jax.nn.relu(s @ p["l0"]["w"] + p["l0"]["b"])
    x = jax.nn.relu(x @ p["l1"]["w"] + p["l1"]["b"])
    return x @ p["out"]["w"] + p["out"]["b"]


def feats(win):
    return A.token(win).reshape(win.shape[:-1] + (SD,))


def dlma_stream(stream, changes, T, key, start=150, every=5, lr=1e-3, mem=1000, batch=64, gamma=0.9, F=20):
    opt = optax.rmsprop(lr, decay=0.9, eps=1e-7)
    k0, k1, key = jax.random.split(key, 3)
    p = init(k1)
    st = E.init_state(E.take(stream, 0), 0, jax.random.uniform(k0, (E.K,)))
    c0 = dict(st=st, seg=jnp.int32(0), hist=jnp.full(L + 1, A.NOTOK, jnp.int32), p=p, pt=p, os=opt.init(p),
              eps=jnp.float32(1.0), mw=jnp.full((mem, L + 1), A.NOTOK, jnp.int8), ma=jnp.zeros(mem, jnp.int8),
              mr=jnp.zeros((mem, 2)), mptr=jnp.int32(0), mfill=jnp.int32(0), nlearn=jnp.int32(0))

    def slot(c, inp):
        t, k = inp
        k1, k2, k3, k4 = jax.random.split(k, 4)
        seg = E.seg_index(changes, t)
        task = E.take(stream, seg)
        new = seg != c["seg"]
        st = jax.tree_util.tree_map(lambda a_, b_: jnp.where(new, a_, b_),
                                    E.init_state(task, t, jax.random.uniform(k4, (E.K,))), c["st"])
        eps = jnp.maximum(c["eps"] * 0.995, 0.005)
        q = qnet(c["p"], feats(c["hist"][1:]))
        greedy = jnp.argmax(jnp.array([q[0] + q[1], q[2] + q[3]]))
        a = jnp.where(jax.random.uniform(k1) < eps, jax.random.randint(k2, (), 0, 2), greedy).astype(jnp.int32)
        st, o, info = E.step(task, st, a, k3)
        hist = jnp.concatenate([c["hist"][1:], E.obs_index(a, o)[None].astype(jnp.int32)])
        i = c["mptr"]
        c = dict(c, st=st, seg=seg, hist=hist, eps=eps, mw=c["mw"].at[i].set(hist.astype(jnp.int8)),
                 ma=c["ma"].at[i].set(a.astype(jnp.int8)),
                 mr=c["mr"].at[i].set(jnp.stack([info["succ_agent"], info["succ_other"]]).astype(jnp.float32)),
                 mptr=(i + 1) % mem, mfill=jnp.minimum(c["mfill"] + 1, mem))
        return c, dict(r=E.reward(o), a=a.astype(jnp.int8), sa=info["succ_agent"], so=info["succ_other"], o=o.astype(jnp.int8))

    def learn(c, k):
        pt = jax.tree_util.tree_map(lambda a_, b_: jnp.where(c["nlearn"] % F == 0, a_, b_), c["p"], c["pt"])
        idx = jax.random.randint(k, (batch,), 0, jnp.maximum(c["mfill"], 1))
        w = c["mw"][idx].astype(jnp.int32)
        s, s2, a, r = feats(w[:, :L]), feats(w[:, 1:]), c["ma"][idx].astype(jnp.int32), c["mr"][idx]
        qt = qnet(pt, s2)
        an = jnp.argmax(jnp.stack([qt[:, 0] + qt[:, 1], qt[:, 2] + qt[:, 3]], -1), -1)
        y1 = r[:, 0] + gamma * jnp.take_along_axis(qt, (2 * an)[:, None], 1)[:, 0]
        y2 = r[:, 1] + gamma * jnp.take_along_axis(qt, (2 * an + 1)[:, None], 1)[:, 0]

        def loss(p):
            q = qnet(p, s)
            tgt = jax.lax.stop_gradient(q)
            tgt = tgt.at[jnp.arange(batch), 2 * a].set(y1).at[jnp.arange(batch), 2 * a + 1].set(y2)
            return jnp.mean((q - jax.lax.stop_gradient(tgt)) ** 2)
        g = jax.grad(loss)(c["p"])
        u, os_ = opt.update(g, c["os"], c["p"])
        return dict(c, p=optax.apply_updates(c["p"], u), pt=pt, os=os_, nlearn=c["nlearn"] + 1)

    def blk(c, inp):
        t0, k = inp
        kb, ku = jax.random.split(k)
        c, out = jax.lax.scan(slot, c, (t0 + jnp.arange(every), jax.random.split(kb, every)))
        c = jax.lax.cond(t0 + every >= start, lambda cc: learn(cc, ku), lambda cc: cc, c)
        return c, out

    nb = T // every
    _, out = jax.lax.scan(blk, c0, (jnp.arange(nb) * every, jax.random.split(key, nb)))
    return jax.tree_util.tree_map(lambda x: x.reshape((nb * every,) + x.shape[2:]), out)


def dlma_score(streams, changes, T, key, chunk=64):
    streams, changes = C.to_j(streams), jnp.asarray(changes)
    f = jax.jit(jax.vmap(lambda s, c, k: dlma_stream(s, c, T, k)))
    n = changes.shape[0]
    keys = jax.random.split(key, n)
    outs = []
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)
        outs.append(jax.device_get(f(jax.tree_util.tree_map(lambda x: x[sl], streams), changes[sl], keys[sl])))
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}
