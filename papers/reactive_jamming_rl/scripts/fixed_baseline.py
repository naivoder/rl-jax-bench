"""The paper's fixed baseline: maximum power, and for PCAM the best fixed modulation.

Single channel: exact total (finite-horizon chain, episodes start in the low-threshold state) and a
sampled check through env.step. Two channels: the channel changes every --period slots (the paper
does not give the period); sampled only, plus a sweep over the period. Totals follow Tables II-IV: the sum over the 20 000
episodes of the per-episode mean reward, with h_TJ = 0.5, 1.0, 0.5, 1.0 over four phases.

Usage: python scripts/fixed_baseline.py [--episodes 2000] [--period 1] [--out runs]
"""
import argparse
import json
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import env  # noqa: E402
import exact  # noqa: E402

PHASE_EPISODES, H = 5000, 200
GAINS = [0.5, 1.0, 0.5, 1.0]
SIGMAS = [0.0, 1e-4, 1e-3]


def exact_total(sigma, mod_idx):
    tot = 0.0
    for h in GAINS:
        task = dict(h_tj=h, h_jr=0.5 if h > 0.75 else 1.0, tau_low=0.2, tau_high=0.4, sigma_j2=sigma)
        tot += PHASE_EPISODES * exact.fixed_per_step(task, env.K, H, mod_idx)
    return tot


def episode_means(key, h, sigma, channels, n_mod, mod_idx, period, n_episodes):
    p = env.paper_params(h_tj=h, sigma_j2=sigma, n_ch=channels)
    rt = env.REWARD_SHANNON if n_mod == 1 else env.REWARD_QAM

    def episode(k):
        def f(c, t):
            st, key = c
            key, kx = jax.random.split(key)
            ch = (t // period) % channels
            a = (ch * (env.K + 1) + env.K) * n_mod + mod_idx
            st, _, r, _ = env.step(kx, st, a, p, n_mod, rt)
            return (st, key), r
        _, r = jax.lax.scan(f, (env.reset(p), k), jnp.arange(H))
        return r.mean()

    return np.asarray(jax.jit(jax.vmap(episode))(jax.random.split(key, n_episodes)))


def sampled_total(key, sigma, channels, n_mod, mod_idx, period, n_episodes):
    tot, var = 0.0, 0.0
    for i, h in enumerate(GAINS):
        m = episode_means(jax.random.fold_in(key, i), h, sigma, channels, n_mod, mod_idx, period, n_episodes)
        tot += PHASE_EPISODES * m.mean()
        var += PHASE_EPISODES ** 2 * m.var(ddof=1) / n_episodes
    return float(tot), float(np.sqrt(var))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=2000, help="sampled episodes per phase")
    ap.add_argument("--period", type=int, default=1)
    ap.add_argument("--sweep_periods", type=int, nargs="*", default=[1, 2, 5, 10, 25, 50, 100, 200])
    ap.add_argument("--sweep_episodes", type=int, default=500)
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    key = jax.random.PRNGKey(7)
    res = {"sampled_episodes_per_phase": args.episodes, "hop_period": args.period, "rows": []}
    for mode, n_mod, channels in (("pc", 1, 1), ("pcam", 6, 1), ("pcam", 6, 2)):
        for sigma in SIGMAS:
            if channels == 1:   # modulation by the exact total
                mi = int(np.argmax([exact_total(sigma, m) for m in range(n_mod)])) if n_mod > 1 else 0
                cand = [mi]
            else:
                cand = range(n_mod)
            best = None
            for mi in cand:
                mean, se = sampled_total(key, sigma, channels, n_mod, mi, args.period, args.episodes)
                if best is None or mean > best[1]:
                    best = (mi, mean, se)
            mi, mean, se = best
            row = dict(mode=mode, channels=channels, sigma_j2=sigma, mod=float(env.MODS[mi]) if n_mod > 1 else None,
                       sampled=mean, sampled_se=se)
            if channels == 1:
                row["exact"] = float(exact_total(sigma, mi if n_mod > 1 else None))
            res["rows"].append(row)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    res["period_sweep"] = []   # two channels, sigma_J^2 = 0: the hop period is not given in the paper
    for per in args.sweep_periods:
        best = max((*sampled_total(key, 0.0, 2, 6, mi, per, args.sweep_episodes), mi) for mi in range(6))
        res["period_sweep"].append(dict(mode="pcam", period=per, mod=float(env.MODS[best[2]]),
                                        sampled=best[0], sampled_se=best[1]))
        print(res["period_sweep"][-1], flush=True)
    os.makedirs(args.out, exist_ok=True)
    json.dump(res, open(f"{args.out}/fixed_baseline.json", "w"), indent=1)


if __name__ == "__main__":
    main()
