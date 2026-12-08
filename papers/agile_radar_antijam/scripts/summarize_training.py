"""Summarize training logs: iterations, environment steps and final validation reward of every run.

  python scripts/summarize_training.py <out.json> runs/<tag>/train.json [runs/<tag2>/train.json ...]
Each log is the train.json written by src/train.py. The summary lists one record per run:
[schedule, seed, iterations, pulses of experience, final validation reward]."""
import json
import sys


def summarize(paths):
    out = []
    for p in paths:
        lg = json.load(open(p))
        cfg, n = lg["cfg"], len(lg["it"])
        for i, (s, lr, seed) in enumerate(lg["runs"]):
            its = lg["it"][-1]
            out.append(dict(sched=s, lr=lr, seed=seed, iters=its, pulses=its * cfg["n_envs"] * cfg["H"],
                            final_val=lg["val"][-1][i], epochs=cfg["epochs"], recurrent=cfg["recurrent"],
                            flat_stopped="flat_stop_at" in lg, log=p.split("/")[-2]))
    return out


if __name__ == "__main__":
    res = summarize(sys.argv[2:])
    json.dump(res, open(sys.argv[1], "w"))
    print(len(res), "runs")
