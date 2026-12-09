"""Evaluate the trained GMA, DLMA trained from scratch on the stream, and the Optimal reference on the paper's tasks.

Cells (same streams and the same evaluation key for every row):
  fig5  the six test tasks (Sec. V-C), `--reps` streams per task, 2,000 slots. Rows: GMA with zero updates, GMA with the
        Fig. 5 schedule (three updates, after 200 / 250 / 300 slots), DLMA (`--dlma_runs` independent runs), Optimal.
  fig6  the dynamic run (Fig. 6): TDMA(4) -> TDMA(2)+q(0.1) -> TDMA(3)+q(0.2) -> FW(2), a change every 2,000 slots,
        8,000 slots, `--reps` streams. GMA updates 16 times after each change (every 50 slots), context, buffer and
        parameters reset at each change; DLMA never resets.
  fig4  the eight training tasks, `--reps` streams, 2,000 slots (the paper's Fig. 4 runs 20,000 slots): GMA rows and Optimal.

Writes <out>/<cell>.json: per row, per task label, the per-seed mean throughput over slots 300-end and over the last
500 slots, and 50-slot block means of the per-slot curve (averaged over streams and seeds).

  python scripts/evaluate.py --ckpt runs/train/gma_best.pkl --cells fig5,fig6,fig4 --out runs/eval
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import dlma as D  # noqa: E402
import env as E  # noqa: E402
import gma_train as GT  # noqa: E402
import optimal as O  # noqa: E402
import streams as C  # noqa: E402


def build_cell(name, reps):
    """-> streams, changes, T, labels (per stream)."""
    tr, te = E.paper_tasks()
    if name in ("fig5", "fig4"):
        tasks = te if name == "fig5" else tr
        s, c = C.stationary(E.stack([tasks[n] for n in tasks for _ in range(reps)]))
        return s, c, 2000, [n for n in tasks for _ in range(reps)]
    if name == "fig6":
        s, c = E.paper_dynamic()
        return ({k: np.repeat(v[None], reps, 0) for k, v in s.items()}, np.repeat(c[None], reps, 0), 8000, ["dynamic"] * reps)
    raise ValueError(name)


def summarize(r, labels, T):
    """r (seeds, n, T) per-slot rewards -> dict label -> per-seed means, plus block curves."""
    labels = np.array(labels)
    out = {}
    for lab in dict.fromkeys(labels):
        x = r[:, labels == lab]                                   # (seeds, streams, T)
        out[lab] = dict(from300=x[:, :, 300:].mean((1, 2)).tolist(), last500=x[:, :, -500:].mean((1, 2)).tolist(),
                        curve=x.mean((0, 1)).reshape(-1, 50).mean(1).tolist())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="pickle written by src/gma_train.py (params with a leading seed axis)")
    ap.add_argument("--cells", default="fig5,fig6,fig4")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--dlma_runs", type=int, default=10)
    ap.add_argument("--n_grad", type=int, default=100, help="gradient steps per scheduled test update (not stated in the paper)")
    ap.add_argument("--no_dlma", action="store_true")
    ap.add_argument("--out", default="runs/eval")
    args = ap.parse_args()
    d = pickle.load(open(args.ckpt, "rb"))
    S = d["args"]["seeds"]
    pars = [jax.tree_util.tree_map(lambda x: jnp.asarray(x[i]), d["params"]) for i in range(S)]
    os.makedirs(args.out, exist_ok=True)
    key = jax.random.PRNGKey(2024)
    for cell in args.cells.split(","):
        s, c, T, labels = build_cell(cell, args.reps)
        sched = "fig6" if cell == "fig6" else "fig5"
        rows, t0 = {}, time.time()
        rows["optimal"] = summarize(O.optimal_score(s, c, T, key)["r"][None], labels, T)
        rows["gma_zero_shot"] = summarize(np.stack([GT.gma_score(p, s, c, T, key, "none")["r"] for p in pars]), labels, T)
        rows["gma_few_shot"] = summarize(np.stack([GT.gma_score(p, s, c, T, key, sched, n_grad=args.n_grad)["r"]
                                                    for p in pars]), labels, T)
        if cell != "fig4" and not args.no_dlma:
            rows["dlma"] = summarize(np.stack([D.dlma_score(s, c, T, jax.random.fold_in(key, i))["r"]
                                               for i in range(args.dlma_runs)]), labels, T)
        for k, v in rows.items():
            print(f"[{cell}] {k}: " + " ".join(f"{lab[:14]} {np.mean(x['from300']):.3f}" for lab, x in v.items()), flush=True)
        json.dump(dict(cell=cell, T=T, reps=args.reps, n_grad=args.n_grad, seeds=S, dlma_runs=args.dlma_runs,
                       train_args={k: d["args"][k] for k in ("seeds", "episodes", "gsteps", "nc", "ne", "buf", "lr", "gamma", "beta", "eta", "experts") if k in d["args"]}, rows=rows), open(os.path.join(args.out, f"{cell}.json"), "w"))
        print(f"[{cell}] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
