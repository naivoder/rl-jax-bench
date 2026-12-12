"""Tabular Q-learning of Secs. III-V on the paper's protocol (Table I, four h_TJ phases).

Trains 3 detector-noise settings x --seeds lanes in one vmapped run, carrying the Q-tables and the
exploration rate across the four phases (h_TJ = 0.5, 1.0, 0.5, 1.0). Writes <out>/qlearn_<mode>_<channels>ch.{npz,json}.

Usage: python scripts/repro.py [--seeds 5] [--mode pc|pcam] [--channels 1|2] [--out runs]
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import env  # noqa: E402
import qlearn  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--mode", default="pc", choices=["pc", "pcam"])
    ap.add_argument("--channels", type=int, default=1, choices=[1, 2])
    ap.add_argument("--episodes_per_phase", type=int, default=5000)
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()

    n_mod = 1 if args.mode == "pc" else 6
    rt = env.REWARD_SHANNON if args.mode == "pc" else env.REWARD_QAM
    cfg = qlearn.QCfg(n_mod=n_mod, reward_type=rt)
    nA = env.n_actions(args.channels, n_mod)
    sigmas = [0.0, 1e-4, 1e-3]
    gains = [0.5, 1.0, 0.5, 1.0]
    L = len(sigmas) * args.seeds

    def batch_params(h, s2s):
        ps = [env.paper_params(h_tj=h, sigma_j2=s, n_ch=args.channels) for s in s2s]
        return jax.tree_util.tree_map(lambda *x: jnp.stack(x)[:, None], *ps)

    s2s = [s for s in sigmas for _ in range(args.seeds)]
    vrun = jax.vmap(qlearn.run, in_axes=(0, 0, 0, 0, None, None, None, None))
    q = jnp.zeros((L, 2, nA))
    eps = jnp.ones(L)
    keys = jax.random.split(jax.random.PRNGKey(2025), L)
    change_at = jnp.array([0])
    out = {"ep_reward": [], "ep_power": [], "ep_jam": []}
    t0 = time.time()
    for ph, h in enumerate(gains):
        keys = jax.vmap(lambda k: jax.random.fold_in(k, ph))(keys)
        res = vrun(keys, q, eps, batch_params(h, s2s), change_at, cfg, args.episodes_per_phase, nA)
        q, eps = res["q"], res["eps"]
        for k in out:
            out[k].append(np.asarray(res[k]))
        print(f"phase {ph} h={h} done {time.time() - t0:.0f}s", flush=True)
    for k in out:
        out[k] = np.concatenate(out[k], 1)
    tag = f"qlearn_{args.mode}_{args.channels}ch"
    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(f"{args.out}/{tag}.npz", sigmas=np.array(s2s), **out)

    E = args.episodes_per_phase
    summ = {}
    for i, s in enumerate(sigmas):
        sl = slice(i * args.seeds, (i + 1) * args.seeds)
        r, pw, jm = out["ep_reward"][sl], out["ep_power"][sl], out["ep_jam"][sl]
        d = {"total_per_seed": r.sum(1).tolist()}
        for ph in range(4):
            seg = slice(ph * E, (ph + 1) * E)
            d[f"phase{ph}_last500_reward"] = float(r[:, seg][:, -500:].mean())
            d[f"phase{ph}_last500_power"] = float(pw[:, seg][:, -500:].mean())
            d[f"phase{ph}_last500_jam"] = float(jm[:, seg][:, -500:].mean())
        summ[str(s)] = d
    json.dump({"mode": args.mode, "channels": args.channels, "episodes_per_phase": E, "seeds": args.seeds,
               "by_sigma_j2": summ}, open(f"{args.out}/{tag}.json", "w"), indent=1)
    print("done", tag)


if __name__ == "__main__":
    main()
