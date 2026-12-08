"""Train the published DQN on one fixed setting: double DQN with experience replay (Wang Table I).
All seeds (and learning rates) of one setting train at once (vmap).

  python scripts/train_dqn.py --setting VIIB_rr_p0.9 --lrs 1e-5,1e-4,1e-3 --tag dqn_VIIB_rr_p0.9

Each iteration, `n_envs` fresh trials of T slots are played with epsilon-greedy actions and stored whole in the
replay buffer; then `updates` gradient steps are taken on minibatches of `batch` stored trials (every slot of a trial
is a transition). Validation reward is the greedy policy on the same setting.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

import agents as A
import env as E

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.environ.get("RUNS_DIR", os.path.join(HERE, "..", "runs"))


def to_j(d):
    return jax.tree_util.tree_map(jnp.asarray, d)


def draw(task, n):
    """n copies of the fixed setting."""
    return jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (n,) + x.shape), task)


def make(args, net, task):
    T, NE, B, S = args.T, args.n_envs, args.batch, args.buf
    opt = optax.chain(optax.clip_by_global_norm(10.0), optax.scale_by_adam())   # times -lr (per run)

    def loss_fn(p, pt, a, o):
        X = jax.vmap(A.seq_feats)(a, o)                                          # (B, T+1, D)
        q = A.apply(net, p, X)                                                   # (B, T+1, N)
        qt = A.apply(net, jax.lax.stop_gradient(pt), X)
        r = jnp.where(o, 1.0, -1.0)
        an = jnp.argmax(q[:, 1:], -1)
        y = r + args.gamma * jnp.take_along_axis(qt[:, 1:], an[..., None], -1)[..., 0]
        qa = jnp.take_along_axis(q[:, :-1], a.astype(jnp.int32)[..., None], -1)[..., 0]
        return jnp.mean((qa - jax.lax.stop_gradient(y)) ** 2)

    def iteration(state, it):
        key, k1, k2, k3 = jax.random.split(state["key"], 4)
        eps = jnp.maximum(args.eps, 1.0 - (1.0 - args.eps) * it / args.eps_iters)   # linear anneal 1 -> eps
        tasks = draw(task, NE)
        out = jax.vmap(lambda t_, k: A.rollout(net, state["p"], t_, k, T, eps))(tasks, jax.random.split(k2, NE))
        ptr = state["ptr"]
        idx = (ptr + jnp.arange(NE)) % S
        bufa = state["bufa"].at[idx].set(out["a"])
        bufo = state["bufo"].at[idx].set(out["o"])
        filled = jnp.minimum(state["filled"] + NE, S)

        def upd(c, k):
            p, pt, os_, n = c
            bi = jax.random.randint(k, (B,), 0, filled)
            l, g = jax.value_and_grad(loss_fn)(p, pt, bufa[bi], bufo[bi])
            u, os_ = opt.update(g, os_, p)
            u = jax.tree_util.tree_map(lambda x: -state["lr"] * x, u)
            p = optax.apply_updates(p, u)
            n = n + 1
            pt = jax.tree_util.tree_map(lambda a_, b_: jnp.where(n % args.target_period == 0, a_, b_), p, pt)
            return (p, pt, os_, n), l

        (p, pt, os_, n), ls = jax.lax.scan(upd, (state["p"], state["pt"], state["opt"], state["n"]),
                                           jax.random.split(k3, args.updates))
        st = dict(state, key=key, p=p, pt=pt, opt=os_, n=n, bufa=bufa, bufo=bufo, ptr=(ptr + NE) % S, filled=filled)
        return st, dict(loss=ls.mean(), ret=out["r"].mean())

    def chunk(state, it0):
        def f(s, i):
            return iteration(s, it0 + i)
        return jax.lax.scan(f, state, jnp.arange(args.chunk))

    def init_state(key, lr):
        k1, k2 = jax.random.split(key)
        p = A.init(net, k1)
        return dict(lr=lr, key=k2, p=p, pt=p, opt=opt.init(p), n=jnp.int32(0),
                    bufa=jnp.zeros((S, T), jnp.int8), bufo=jnp.zeros((S, T), bool),
                    ptr=jnp.int32(0), filled=jnp.int32(0))

    return init_state, chunk


def evaluate(net, p, task, key, n, T):
    """Greedy policy on n copies of the setting, T slots each. Returns rewards (n, T)."""
    tasks = draw(task, n)
    ks = jax.random.split(jax.random.fold_in(key, 7), n)
    return jax.vmap(lambda t_, k: A.rollout(net, p, t_, k, T, 0.0))(tasks, ks)["r"]


def flatten_params(p):
    return {f"{a}/{b}": np.asarray(v) for a, d in p.items() for b, v in d.items()}


def unflatten_params(d):
    p = {}
    for k, v in d.items():
        a, b = k.split("/")
        p.setdefault(a, {})[b] = jnp.asarray(v)
    return p


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, help="a key of env.paper_settings()")
    ap.add_argument("--lrs", default="1e-4")       # comma list; every lr x every seed trains at once
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--n_envs", type=int, default=128)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--buf", type=int, default=8192)       # trials x T = 1,048,576 transitions (Table I: 1e6)
    ap.add_argument("--updates", type=int, default=2)
    ap.add_argument("--gamma", type=float, default=0.9)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--target_period", type=int, default=200)
    ap.add_argument("--n_val", type=int, default=256)
    ap.add_argument("--eps_iters", type=int, default=300)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args(argv)

    net = A.Net()
    task = to_j(E.paper_settings()[args.setting])
    init_state, chunk = make(args, net, task)
    lrs = [float(x) for x in args.lrs.split(",")]
    keys = jnp.tile(jax.random.split(jax.random.PRNGKey(args.seed0), args.seeds), (len(lrs), 1))
    lr_arr = jnp.repeat(jnp.array(lrs, jnp.float32), args.seeds)       # run i: lr i // seeds, seed i % seeds
    state = jax.vmap(init_state)(keys, lr_arr)
    chunk_j = jax.jit(jax.vmap(chunk, in_axes=(0, None)))
    ev = jax.jit(lambda ps: jax.lax.map(lambda p: evaluate(net, p, task, jax.random.PRNGKey(99), args.n_val,
                                                           args.T).mean(), ps))
    curve = []
    t0 = time.time()
    os.makedirs(RUNS, exist_ok=True)
    for c in range(args.iters // args.chunk):
        state, m = chunk_j(state, c * args.chunk)
        v = np.asarray(ev(state["p"]))
        it = (c + 1) * args.chunk
        curve.append(dict(it=it, steps=it * args.n_envs * args.T, val=v.tolist(),
                          train_ret=np.asarray(m["ret"][:, -1]).tolist(), loss=np.asarray(m["loss"][:, -1]).tolist(),
                          sec=time.time() - t0))
        print(f"[{args.tag}] it {it} val {v.round(3)} loss {np.asarray(m['loss'][:, -1]).round(3)} {time.time()-t0:.0f}s",
              flush=True)
    n = len(curve)
    V = np.array([c["val"] for c in curve]).reshape(n, len(lrs), args.seeds).mean(2)    # (chunks, lrs)
    k = max(n // 5, 1)
    flat = {str(lr): dict(last_fifth_first=float(V[n - k, i]), last_fifth_last=float(V[-1, i]),
                          at80=float(V[max(int(0.8 * n) - 1, 0), i]), at100=float(V[-1, i]),
                          last_fifth_mean=float(V[n - k:, i].mean()))
            for i, lr in enumerate(lrs)}
    json.dump(dict(args=vars(args), lrs=lrs, curve=curve, flat=flat), open(os.path.join(RUNS, f"train_{args.tag}.json"), "w"))
    P = flatten_params(jax.device_get(state["p"]))
    np.savez(os.path.join(RUNS, f"{args.tag}_params.npz"), lrs=np.array(lrs), seeds=args.seeds, **P)
    print("DONE", flat, flush=True)


if __name__ == "__main__":
    main()
