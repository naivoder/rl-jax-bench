"""Train one learner on one published scenario: all seeds x learning rates in one vmapped program.

  python scripts/train.py --algo tabq --scenario S1                  testbed paper: tabular Q-learning, 100 episodes
  python scripts/train.py --algo dqn  --scenario S2                  follow-up's DQN, 32 iterations x 64 episodes
  python scripts/train.py --algo ppo  --scenario MA2

Writes runs/<tag>/curve.json (training curves per agent) and runs/<tag>/params.pkl. The "learning rate" grid is the
step size alpha for the tabular learner. Seeds come from the tag, so the same tag gives the same agents.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time
import zlib

import jax
import jax.numpy as jnp
import numpy as np

import agents as AG
import env as E
import scenarios as S
import tabular as TB

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.environ.get("RUNS_DIR", os.path.join(HERE, "..", "runs"))
SCENARIOS = list(S.PUBLISHED)


def published(name):
    """Scenario name (S1-S4, MA2) -> one Task (no batch axis)."""
    return E.index(E.stack([E.task_from_scenario(S.PUBLISHED[name])]), 0)


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, choices=["tabq", "dqn", "ppo"])
    ap.add_argument("--scenario", required=True, choices=SCENARIOS)
    ap.add_argument("--iters", type=int, default=32, help="deep learners: iterations of n_envs episodes")
    ap.add_argument("--n_envs", type=int, default=64)
    ap.add_argument("--lrs", default=None, help="default: 0.1,0.3,0.5 (tabq alpha) or 1e-4,3e-4,1e-3")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--log_every", type=int, default=32, help="deep learners: iterations between curve points")
    ap.add_argument("--chunk", type=int, default=8, help="deep learners: iterations per jitted call")
    ap.add_argument("--grad_steps", type=int, default=8)
    ap.add_argument("--eps_end", type=float, default=0.02)
    ap.add_argument("--eps_frac", type=float, default=0.2)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--tab_episodes", type=int, default=100)
    ap.add_argument("--tab_eps", type=float, default=0.1)
    ap.add_argument("--tab_gamma", type=float, default=0.9)
    ap.add_argument("--tag", default=None, help="default: <algo>_<scenario>")
    ap.add_argument("--out", default=RUNS)
    a = ap.parse_args(argv)
    a.tag = a.tag or f"{a.algo}_{a.scenario}"
    if a.lrs is None:
        a.lrs = "0.1,0.3,0.5" if a.algo == "tabq" else "1e-4,3e-4,1e-3"
    return a


def save(args, curve, params):
    d = os.path.join(args.out, args.tag)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "curve.json"), "w") as f:
        json.dump(curve, f)
    with open(os.path.join(d, "params.pkl"), "wb") as f:
        pickle.dump(jax.device_get(params), f)


def run_tabq(args):
    tk = published(args.scenario)
    lrs = [float(x) for x in args.lrs.split(",")]
    alphas = jnp.asarray(np.repeat(lrs, args.seeds), jnp.float32)
    keys = jax.random.split(jax.random.PRNGKey(zlib.crc32(args.tag.encode())), len(alphas))
    T = int(tk.T)
    t0 = time.time()
    Qs, rets = jax.jit(jax.vmap(lambda k, a: TB.tabq_train(tk, k, a, args.tab_episodes, args.tab_eps,
                                                           args.tab_gamma, T)))(keys, alphas)
    out = dict(tag=args.tag, algo="tabq", scenario=args.scenario, lrs=lrs, seeds=args.seeds,
               episodes=args.tab_episodes, eps=args.tab_eps, gamma=args.tab_gamma,
               train_return=np.asarray(rets[0]).tolist(), greedy_return=np.asarray(rets[1]).tolist(),
               wall=time.time() - t0)
    save(args, out, dict(Q=np.asarray(Qs, np.float16)))


def run_deep(args):
    cfg = AG.Cfg(algo=args.algo, n_envs=args.n_envs, iters=args.iters, grad_steps=args.grad_steps,
                 eps_end=args.eps_end, eps_frac=args.eps_frac, hidden=args.hidden)
    init, iterate = AG.make_trainer(cfg, published(args.scenario))
    lrs = [float(x) for x in args.lrs.split(",")]
    lr_a = jnp.asarray(np.repeat(lrs, args.seeds), jnp.float32)
    keys = jax.random.split(jax.random.PRNGKey(zlib.crc32(args.tag.encode())), len(lr_a))
    state = jax.jit(jax.vmap(init))(keys, lr_a)

    @jax.jit
    def chunk(state):
        def f(s, _):
            return jax.vmap(iterate)(s)
        return jax.lax.scan(f, state, None, length=args.chunk)

    curve = dict(tag=args.tag, algo=args.algo, scenario=args.scenario, lrs=lrs, seeds=args.seeds, n_envs=args.n_envs,
                 iters=args.iters, grad_steps=args.grad_steps, cfg=cfg.__dict__, it=[], train_ret=[],
                 env_steps_per_iter=args.n_envs * cfg.T)
    t0 = time.time()
    for i in range(0, args.iters, args.chunk):
        state, m = chunk(state)
        it = i + args.chunk
        if it % args.log_every == 0 or it >= args.iters:
            curve["it"].append(it)
            curve["train_ret"].append(np.asarray(m["ret"][-1]).tolist())
            vb = np.asarray(m["ret"][-1]).reshape(len(lrs), args.seeds).mean(1)
            print(f"[{args.tag}] it {it} {time.time() - t0:.0f}s train return by lr {np.round(vb, 2).tolist()}",
                  flush=True)
    curve["wall"] = time.time() - t0
    save(args, curve, state["p"])


def main(argv=None):
    a = parse(argv)
    (run_tabq if a.algo == "tabq" else run_deep)(a)
    print("done", flush=True)


if __name__ == "__main__":
    main()
