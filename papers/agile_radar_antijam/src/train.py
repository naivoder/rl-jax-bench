"""Train the paper's RPPO (or its memoryless PPO) on one fixed jamming schedule, all runs vmapped together.

  python scripts/train_rppo.py --tag rppo_s0 --sched 0 --epochs 8 --flat_stop --min_iters 400
  python scripts/train_rppo.py --tag ppo_s0 --sched 0 --ff --epochs 8 --flat_stop --min_iters 400

A run is one (schedule, learning rate, seed) triple. Writes runs/<tag>/train.json (curves) and runs/<tag>/params.pkl.
Validation reward is the greedy policy on the paper setting of the run's own schedule.
"""
import argparse
import itertools
import json
import os
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np

import agent as AG
import tasks as TK

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "runs")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="output folder runs/<tag>")
    ap.add_argument("--sched", default="0", help="comma-separated schedule indices 0..7 (MPJ_1..4, SPJ_1..4)")
    ap.add_argument("--lrs", default="1e-3")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--n_envs", type=int, default=128)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--chunk", type=int, default=50, help="iterations per device call and per validation point")
    ap.add_argument("--n_mb", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--flat_stop", action="store_true",
                    help="stop once the best lr group's validation changed < 0.005 over the last fifth")
    ap.add_argument("--min_iters", type=int, default=200)
    ap.add_argument("--ff", action="store_true", help="memoryless PPO (the paper's PPO baseline)")
    ap.add_argument("--n_val", type=int, default=4, help="validation episodes (the setting is deterministic)")
    ap.add_argument("--group", type=int, default=0, help="runs per device call (0 = all)")
    a = ap.parse_args(argv)

    cfg = AG.Cfg(H=a.H, n_envs=a.n_envs, iters=a.iters, recurrent=not a.ff, n_mb=a.n_mb, epochs=a.epochs)
    scheds = [int(x) for x in a.sched.split(",")]
    lrs = [float(x) for x in a.lrs.split(",")]
    seeds = [int(x) for x in a.seeds.split(",")]
    runs = list(itertools.product(scheds, lrs, seeds))
    R = len(runs)
    sc = jnp.array([r[0] for r in runs], jnp.int32)
    lr = jnp.array([r[1] for r in runs], jnp.float32)
    keys = jnp.stack([jax.random.fold_in(jax.random.PRNGKey(r[2]), 1000 * (r[0] + 1) + int(r[1] * 1e5))
                      for r in runs])
    ts = jax.device_get(jax.jit(jax.vmap(lambda k: AG.init_run(cfg, k)))(keys))
    block = AG.make_block(cfg, a.chunk)

    ev = {s: AG.make_eval(cfg, TK.paper_sampler(s), a.n_val, TK.VAL_SEED, a.H)[0] for s in set(scheds)}

    out_dir = os.path.join(RUNS, a.tag)
    os.makedirs(out_dir, exist_ok=True)
    log = dict(args=vars(a), cfg=cfg.__dict__, runs=runs, it=[], train_ret=[], train_jam=[], val=[], wall=[])
    t0 = time.time()
    n_chunks = a.iters // a.chunk
    for c in range(n_chunks):
        G = a.group if a.group > 0 else R            # runs per device call (memory); results identical per run
        outs, auxs = [], []
        for g0 in range(0, R, G):
            sl = lambda q: jnp.asarray(q[g0:g0 + G])
            tg, ag = block(jax.tree_util.tree_map(sl, ts), lr[g0:g0 + G], sc[g0:g0 + G])
            outs.append(jax.device_get(tg)); auxs.append(jax.device_get(ag))
            del tg, ag
        cat = lambda *xs: np.concatenate(xs, 0)
        ts = jax.tree_util.tree_map(cat, *outs)
        aux = jax.tree_util.tree_map(cat, *auxs)
        vo = jnp.stack([ev[int(sc[i])](jax.tree_util.tree_map(lambda q: q[i:i + 1], ts["p"]))["rew"].mean()
                        for i in range(R)])
        log["it"].append((c + 1) * a.chunk)
        log["train_ret"].append(np.asarray(aux["ret"][:, -1]).tolist())
        log["train_jam"].append(np.asarray(aux["jam"][:, -1]).tolist())
        log["val"].append(np.asarray(vo).tolist())
        log["wall"].append(time.time() - t0)
        print(f"[{a.tag}] it {(c+1)*a.chunk} t={time.time()-t0:.0f}s ret={np.asarray(aux['ret'][:, -1]).mean():.3f} "
              f"val={np.asarray(vo).mean():.3f} ent={np.asarray(aux['ent'][:, -1]).mean():.2f}", flush=True)
        stop = False
        if a.flat_stop and log["it"][-1] >= a.min_iters:
            V = np.array(log["val"])
            grp = {}
            for i, r in enumerate(runs):
                grp.setdefault(r[1], []).append(i)
            best = max(grp, key=lambda l: V[-1, grp[l]].mean())
            cur = V[:, grp[best]].mean(1)
            w = max(2, len(cur) // 5)
            w = max(w, 4)
            stop = abs(cur[-2:].mean() - cur[-w:-w + 2].mean()) < 0.005
            if stop:
                log["flat_stop_at"] = log["it"][-1]
        if (c + 1) % 5 == 0 or c == n_chunks - 1 or stop:
            json.dump(log, open(os.path.join(out_dir, "train.json"), "w"))
            pickle.dump(dict(p=jax.device_get(ts["p"]), runs=runs, cfg=cfg.__dict__),
                        open(os.path.join(out_dir, "params.pkl"), "wb"))
        if stop:
            print(f"FLAT at it {log['it'][-1]}", flush=True)
            break
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
