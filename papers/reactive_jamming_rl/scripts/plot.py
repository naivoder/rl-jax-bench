"""Reward, transmit power and jamming rate over episodes (cf. Figs. 1-3) from <dir>/qlearn_pc_1ch.npz.

Usage: python scripts/plot.py [--dir runs] [--out results/fig_pc_single_channel.png]
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def smooth(x, w=100):
    c = np.cumsum(np.pad(x, (w - 1, 0), mode="edge"))
    c[w:] = c[w:] - c[:-w]
    return c[w - 1:] / w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs")
    ap.add_argument("--out", default="results/fig_pc_single_channel.png")
    args = ap.parse_args()
    z = np.load(f"{args.dir}/qlearn_pc_1ch.npz")
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    for s in sorted(set(z["sigmas"].tolist())):
        idx = z["sigmas"] == s
        for a, k, name in zip(ax, ("ep_reward", "ep_power", "ep_jam"), ("Reward", "Transmit power", "Jamming rate")):
            a.plot(smooth(z[k][idx].mean(0)), lw=1, label=f"sigma_J^2 = {s:g}")
            a.set_xlabel("Episode")
            a.set_title(name)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=90)


if __name__ == "__main__":
    main()
