"""Scenario 1 (Fig. 1) and the continual scenarios Env 1 -> Env 2 -> Env 3 (Tables IV, V, VI) for the three DQN
variants (No pretraining, Pretrained, PackNet), all seeds and variants vmapped together.

  python scripts/run_paper.py --out runs/dqn                     # the paper's budget, lr 0.01 (about 1 GPU-hour)
  python scripts/run_paper.py --lr 1e-4 --out runs/dqn_lr1e-4
  python scripts/run_paper.py --epochs 20 --s1_epochs 30 --seeds 2 --out runs/check   # small check of the pipeline

Writes <out>/paper.json (the numbers the report reads) and <out>/params.pkl (the networks).
"""
import argparse
import json
import os
import pickle
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import dqn  # noqa: E402
import env as E  # noqa: E402
import nets  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/dqn")
    ap.add_argument("--epochs", type=int, default=500, help="epochs per environment in the sequence")
    ap.add_argument("--s1_epochs", type=int, default=450, help="epochs of Scenario 1")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--lr", type=float, default=dqn.LR)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    seeds = jnp.arange(a.seeds)
    res = {}

    # Scenario 1 (Fig. 1): Env 1, 4 actions, +/-1 reward
    def s1(seed):
        key = jax.random.fold_in(dqn.stream(1, dqn.S1_STREAM), seed)
        p = nets.init_mlp(key, E.N)
        owner = [jnp.zeros(l["W"].shape, jnp.int32) for l in p["mlp"]]
        _, _, logs = dqn.train_task(p, owner, 1, E.paper_task(1), jax.random.fold_in(key, 1), a.s1_epochs, E.N,
                                    s1=True, lr=a.lr)
        return logs
    logs = jax.jit(jax.vmap(s1))(seeds)
    succ = np.stack([dqn.epoch_means(jax.tree_util.tree_map(lambda x: x[i], logs))[1][:a.s1_epochs]
                     for i in range(a.seeds)])
    res["scenario1"] = dict(success_per_epoch_mean=succ.mean(0).tolist(), success_mean=float(succ.mean()),
                            success_after_10=float(succ[:, 10:].mean()), per_seed=succ.mean(1).tolist())
    print("scenario 1 success", res["scenario1"]["success_mean"], res["scenario1"]["success_after_10"],
          round(time.time() - t0), flush=True)

    seq = [E.paper_task(1), E.paper_task(2), E.paper_task(3)]
    runs_s = jnp.repeat(seeds, 3)
    runs_v = jnp.tile(jnp.arange(3), a.seeds)
    outs, params = jax.jit(jax.vmap(lambda s, v: dqn.run_sequence(s, v, a.epochs, seq, lr=a.lr)))(runs_s, runs_v)
    print("sequence trained", round(time.time() - t0), flush=True)
    names = ["env1", "env2", "env3"]
    curves = {}
    for ti, nm in enumerate(names):
        per = {v: [] for v in dqn.VARIANTS}
        for r in range(len(runs_s)):
            em = dqn.epoch_means(jax.tree_util.tree_map(lambda x: x[r], outs[ti]))[0][:a.epochs]
            per[dqn.VARIANTS[int(runs_v[r])]].append(em)
        curves[nm] = {v: np.stack(x) for v, x in per.items()}
    # Table IV: mean over the epochs of Env 2; Table VI: of Env 3 (mean and sd over seeds)
    for tab, nm in (("table_IV_env2", "env2"), ("table_VI_env3", "env3"), ("env1_training", "env1")):
        res[tab] = {v: dict(mean=float(c.mean()), sd=float(c.mean(1).std()), last50=float(c[:, -50:].mean()))
                    for v, c in curves[nm].items()}
        print(tab, json.dumps({v: round(d["mean"], 3) for v, d in res[tab].items()}), flush=True)
    res["curves"] = {nm: {v: c.mean(0).tolist() for v, c in d.items()} for nm, d in curves.items()}

    # Table V: networks at the end of Scenario 2 (after Env 2), frozen, on Env 1. PackNet uses the Env 1 mask.
    ev = jax.jit(jax.vmap(lambda p, k, eps: dqn.eval_frozen(p, E.paper_task(1), k, eps=eps), in_axes=(0, None, None)))
    kk = dqn.stream(3, "tableV")
    tv = {}
    for eps in (0.0, 0.1):
        out = {}
        for key_name in ("latest", "m1"):
            m, mf, end = (np.asarray(x) for x in ev(params[2][key_name], kk, eps))
            for vi, v in enumerate(dqn.VARIANTS):
                if (v == "packnet") != (key_name == "m1"):
                    continue
                sel = np.asarray(runs_v) == vi
                lab = v if v != "packnet" else "packnet_m1"
                out[lab] = dict(mean=float(m[sel].mean()), sd=float(m[sel].std()), fixed_len_mean=float(mf[sel].mean()),
                                slots=float(end[sel].mean()))
        tv[f"eps{eps}"] = out
        print("table V eps", eps, json.dumps({k: round(d["mean"], 3) for k, d in out.items()}), flush=True)
    res["table_V_env1_after_env2"] = tv
    res["lr"] = a.lr
    res["n_seeds"] = a.seeds
    res["epochs"] = a.epochs
    res["s1_epochs"] = a.s1_epochs
    json.dump(res, open(os.path.join(a.out, "paper.json"), "w"))

    sets = {}
    for vi, v in enumerate(dqn.VARIANTS):
        sel = np.where(np.asarray(runs_v) == vi)[0]
        keys = ["latest"] + ([f"m{k}" for k in (1, 2, 3)] if v == "packnet" else [])
        for kn in keys:
            sets[f"{v}_{kn}" if v == "packnet" else v] = jax.device_get(
                jax.tree_util.tree_map(lambda x: x[sel], params[3][kn]))
        # the same networks at the end of Scenario 2 (after Env 1 -> Env 2), the state of Table V
        for kn in ["latest"] + (["m1", "m2"] if v == "packnet" else []):
            sets[f"s2_{v}_{kn}" if v == "packnet" else f"s2_{v}"] = jax.device_get(
                jax.tree_util.tree_map(lambda x: x[sel], params[2][kn]))
    pickle.dump(sets, open(os.path.join(a.out, "params.pkl"), "wb"))
    print("done", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
