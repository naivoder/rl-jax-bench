"""Train GMA (Alg. 1) on the paper's eight training tasks and run its test protocol (Alg. 2) on slot streams.

  python src/gma_train.py --tag gma --out runs/train
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np

import env as E
import gma as G
import streams as C
import tokens as A

L = A.L
NOTOK = A.NOTOK


def empty_buf(n):
    return dict(win21=jnp.full((n, L + 1), NOTOK, jnp.int8), ah=jnp.zeros(n), a=jnp.zeros(n, jnp.int8),
                r=jnp.zeros(n), ptr=jnp.int32(0), filled=jnp.int32(0))


def buf_add(b, win21, ah, a, r):
    i = b["ptr"]
    n = b["r"].shape[0]
    return dict(win21=b["win21"].at[i].set(win21.astype(jnp.int8)), ah=b["ah"].at[i].set(ah),
                a=b["a"].at[i].set(a.astype(jnp.int8)), r=b["r"].at[i].set(r), ptr=(i + 1) % n,
                filled=jnp.minimum(b["filled"] + 1, n))


def buf_sample(b, key, n, recent=None):
    """Uniform over the filled part, or over the `recent` newest items when given."""
    size = b["r"].shape[0]
    hi = b["filled"] if recent is None else jnp.minimum(recent, b["filled"])
    off = jax.random.randint(key, (n,), 0, jnp.maximum(hi, 1))
    idx = (b["ptr"] - 1 - off) % size
    valid = jnp.broadcast_to(hi > 0, (n,))
    return dict(win21=b["win21"][idx].astype(jnp.int32), ah=b["ah"][idx], a=b["a"][idx].astype(jnp.int32),
                r=b["r"][idx]), valid


# ----------------------------------------------------------------------------- training
def make_train(args):
    opt = G.make_opt(args.lr)
    NE, K = args.ne, args.k

    def collect(p, task, st, hist, buf, key):
        def body(c, k):
            st, hist, buf, n_ep = c
            k1, k2, k3, k4 = jax.random.split(k, 4)
            cb, valid = buf_sample(buf, k1, NE, recent=n_ep)
            valid = valid & (n_ep > 0)
            g, prec, pm = G.enc_factors(p["enc"], G.ctx_vec(cb["win21"], cb["a"], cb["r"]))
            ah, _ = G.act(p, hist[1:], (g, prec, pm, valid), k2)
            a = (ah >= 0).astype(jnp.int32)
            st, o, _ = E.step(task, st, a, k3)
            r = E.reward(o)
            hist = jnp.concatenate([hist[1:], E.obs_index(a, o)[None].astype(jnp.int32)])
            buf = buf_add(buf, hist, ah, a, r)
            return (st, hist, buf, n_ep + 1), r
        (st, hist, buf, _), rs = jax.lax.scan(body, (st, hist, buf, jnp.int32(0)), jax.random.split(key, args.nc))
        return st, hist, buf, rs.mean()

    def episode(state, tasks_k):
        key, k1, k2, _ = jax.random.split(state["key"], 4)
        p = state["p"]
        sts, hists, bufs, ret = jax.vmap(lambda t, s, h, b, k: collect(p, t, s, h, b, k))(
            tasks_k, state["sts"], state["hists"], state["bufs"], jax.random.split(k1, K))

        def gstep(c, k):
            p, os_ = c
            ka, kb, kc = jax.random.split(k, 3)
            tb, _ = jax.vmap(lambda b, kk: buf_sample(b, kk, NE))(bufs, jax.random.split(ka, K))
            cb, valid = jax.vmap(lambda b, kk: buf_sample(b, kk, NE))(bufs, jax.random.split(kb, K))
            ctx = dict(c=G.ctx_vec(cb["win21"], cb["a"], cb["r"]), valid=valid)
            p, os_, m = G.train_step(p, os_, tb, ctx, kc, opt, args.gamma, args.beta, args.eta)
            return (p, os_), m["jq"]
        (p, os_), jq = jax.lax.scan(gstep, (p, state["os"]), jax.random.split(k2, args.gsteps))
        return dict(state, key=key, p=p, os=os_, sts=sts, hists=hists, bufs=bufs), dict(ret=ret.mean(), jq=jq.mean())

    def init(key, tasks_k):
        k1, k2, k3 = jax.random.split(key, 3)
        p = G.init(k1, args.experts)
        sts = jax.vmap(lambda t, k: E.init_state(t, 0, jax.random.uniform(k, (E.K,))))(tasks_k, jax.random.split(k3, K))
        return dict(key=k2, p=p, os=G.opt_init(p, opt), sts=sts, hists=jnp.full((K, L + 1), NOTOK, jnp.int32),
                    bufs=jax.vmap(lambda _: empty_buf(args.buf))(jnp.arange(K)))
    return init, episode


# ----------------------------------------------------------------------------- test (Alg. 2) on a stream
def gma_stream(p_meta, stream, changes, T, key, sched, U=150, nbuf=1000, ne=64, lr=3e-3, gamma=0.9,
               eta=0.005, n_grad=1, block=50, do_mask=None):
    """sched: array of slots-since-task-start after which one update (n_grad gradient steps) runs. The context,
    buffer and parameters are reset at each change (the paper's protocol). Changes must be multiples of `block`."""
    opt = G.make_opt(lr)
    os0 = G.opt_init(p_meta, opt)
    M = p_meta["enc"]["gate"]["b"].shape[0]
    ctx0 = (jnp.zeros((U, M)), jnp.ones((U, M, G.D)), jnp.zeros((U, M, G.D)), jnp.zeros(U, bool))
    k0, key = jax.random.split(key)
    st = E.init_state(E.take(stream, 0), 0, jax.random.uniform(k0, (E.K,)))
    carry = dict(st=st, hist=jnp.full(L + 1, NOTOK, jnp.int32), ctx=ctx0, cptr=jnp.int32(0), buf=empty_buf(nbuf),
                 p=p_meta, os=os0, tau=jnp.int32(0), seg=jnp.int32(0))

    def slot(c, inp):
        t, k = inp
        k1, k2, k3 = jax.random.split(k, 3)
        seg = E.seg_index(changes, t)
        task = E.take(stream, seg)
        new = seg != c["seg"]
        st = jax.tree_util.tree_map(lambda a_, b_: jnp.where(new, a_, b_),
                                    E.init_state(task, t, jax.random.uniform(k3, (E.K,))), c["st"])
        reset = new
        sel = lambda a_, b_: jax.tree_util.tree_map(lambda x, y: jnp.where(reset, x, y), a_, b_)
        ctx, buf, p, os_ = sel(ctx0, c["ctx"]), sel(empty_buf(nbuf), c["buf"]), sel(p_meta, c["p"]), sel(os0, c["os"])
        cptr = jnp.where(reset, 0, c["cptr"])
        tau = jnp.where(reset, 0, c["tau"])
        ah, _ = G.act(p, c["hist"][1:], ctx, k1)
        a = (ah >= 0).astype(jnp.int32)
        st, o, info = E.step(task, st, a, k2)
        r = E.reward(o)
        hist = jnp.concatenate([c["hist"][1:], E.obs_index(a, o)[None].astype(jnp.int32)])
        g, prec, pm = G.enc_factors(p_meta["enc"], G.ctx_vec(hist, a, r))
        ctx = (ctx[0].at[cptr].set(g), ctx[1].at[cptr].set(prec), ctx[2].at[cptr].set(pm), ctx[3].at[cptr].set(True))
        buf = buf_add(buf, hist, ah, a, r)
        c = dict(st=st, hist=hist, ctx=ctx, cptr=(cptr + 1) % U, buf=buf, p=p, os=os_, tau=tau + 1, seg=seg)
        return c, dict(r=r, a=a.astype(jnp.int8), sa=info["succ_agent"], so=info["succ_other"], o=o.astype(jnp.int8))

    def blk(c, inp):
        t0, k, dm = inp
        kb, ku = jax.random.split(k)
        c, out = jax.lax.scan(slot, c, (t0 + jnp.arange(block), jax.random.split(kb, block)))
        do = jnp.any(sched == c["tau"]) if do_mask is None else dm

        def upd(cc):
            def one(x, kk):
                p, os_ = x
                k1, k2 = jax.random.split(kk)
                g, prec, pm, valid = cc["ctx"]
                Gw, mean, var = G.posterior(g, prec, pm, valid)
                z = G.sample_z(k1, Gw, mean, var)
                b, _ = buf_sample(cc["buf"], k2, ne)
                p, os_ = G.test_update(p, os_, b, z, k2, opt, gamma, eta)
                return (p, os_), 0.0
            (p, os_), _ = jax.lax.scan(one, (cc["p"], cc["os"]), jax.random.split(ku, n_grad))
            return dict(cc, p=p, os=os_)
        c = jax.lax.cond(do, upd, lambda cc: cc, c)
        return c, out

    nb = T // block
    dm = jnp.zeros(nb, bool) if do_mask is None else do_mask
    _, out = jax.lax.scan(blk, carry, (jnp.arange(nb) * block, jax.random.split(key, nb), dm))
    return jax.tree_util.tree_map(lambda x: x.reshape((nb * block,) + x.shape[2:]), out)


SCHED = {"none": np.array([-1]), "fig5": np.array([200, 250, 300]), "fig6": np.arange(1, 17) * 50}


def gma_score(p_meta, streams, changes, T, key, sched="fig5", n_grad=1, chunk=128):
    streams, changes = C.to_j(streams), jnp.asarray(changes)
    sc = jnp.asarray(SCHED[sched])
    dm = None
    ch = np.asarray(changes)
    if (ch == ch[:1]).all():
        # same change times on every stream: the update slots are known in advance, so the update is a real branch
        ends = np.arange(T // 50) * 50 + 49
        last = np.array([max([0] + [int(x) for x in ch[0] if x <= e]) for e in ends])
        dm = jnp.asarray(np.isin(ends + 1 - last, SCHED[sched]))
    f = jax.jit(jax.vmap(lambda s, c, k: gma_stream(p_meta, s, c, T, k, sc, n_grad=n_grad, do_mask=dm)))
    n = changes.shape[0]
    keys = jax.random.split(key, n)
    outs = []
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)
        outs.append(jax.device_get(f(jax.tree_util.tree_map(lambda x: x[sl], streams), changes[sl], keys[sl])))
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--gsteps", type=int, default=100)     # gradient steps per episode (not stated in the paper)
    ap.add_argument("--nc", type=int, default=200)         # collection steps per task per episode (Sec. V-A)
    ap.add_argument("--ne", type=int, default=64)
    ap.add_argument("--buf", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--gamma", type=float, default=0.9)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--eta", type=float, default=0.005)
    ap.add_argument("--experts", type=int, default=3)
    ap.add_argument("--eval_every", type=int, default=25)
    ap.add_argument("--n_val", type=int, default=32)
    args = ap.parse_args()

    tr, _ = E.paper_tasks()
    tasks_k = C.to_j(E.stack(list(tr.values())))
    args.k = len(tr)
    init, episode = make_train(args)
    keys = jax.random.split(jax.random.PRNGKey(1000 + args.seed0), args.seeds)
    state = jax.jit(jax.vmap(lambda k: init(k, tasks_k)))(keys)
    tk_all = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (args.seeds,) + x.shape), tasks_k)
    ep_j = jax.jit(jax.vmap(episode))
    # checkpoint selection: zero-update throughput on the eight training tasks (slots 300-1,000)
    vt = E.stack(list(tr.values()) * (args.n_val // 8))
    vs, vc = C.stationary(vt)

    def val(p):
        return gma_score(p, vs, vc, 1000, jax.random.PRNGKey(3), "none")["r"][:, 300:].mean()
    curve, t0 = [], time.time()
    best_v, best_p, best_ep = np.full(args.seeds, -1.0), None, np.zeros(args.seeds, int)
    for ep in range(args.episodes):
        state, m = ep_j(state, tk_all)
        if (ep + 1) % args.eval_every == 0:
            v = [float(val(jax.tree_util.tree_map(lambda x: x[i], state["p"]))) for i in range(args.seeds)]
            up = jnp.asarray(np.array(v) > best_v)
            best_p = state["p"] if best_p is None else jax.tree_util.tree_map(
                lambda n_, o_: jnp.where(up.reshape((-1,) + (1,) * (n_.ndim - 1)), n_, o_), state["p"], best_p)
            best_ep = np.where(np.array(v) > best_v, ep + 1, best_ep)
            best_v = np.maximum(best_v, np.array(v))
            curve.append(dict(ep=ep + 1, val=v, ret=np.asarray(m["ret"]).tolist(), jq=np.asarray(m["jq"]).tolist(),
                              sec=time.time() - t0))
            print(f"[{args.tag}] ep {ep + 1} val {np.round(v, 3)} ret {np.round(np.asarray(m['ret']), 3)} "
                  f"{time.time() - t0:.0f}s", flush=True)
    os.makedirs(args.out, exist_ok=True)
    pickle.dump(dict(args=vars(args), params=jax.device_get(state["p"])), open(os.path.join(args.out, f"{args.tag}.pkl"), "wb"))
    pickle.dump(dict(args=vars(args), params=jax.device_get(best_p)), open(os.path.join(args.out, f"{args.tag}_best.pkl"), "wb"))
    json.dump(dict(args=vars(args), curve=curve, best=dict(val=best_v.tolist(), ep=best_ep.tolist())),
              open(os.path.join(args.out, f"train_{args.tag}.json"), "w"))
    print("DONE best episodes", best_ep.tolist(), flush=True)


if __name__ == "__main__":
    main()
