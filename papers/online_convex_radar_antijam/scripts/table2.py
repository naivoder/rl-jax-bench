"""Table II of the paper: pulses until the trial-averaged SINR holds 3 dB, for the paper's online learners on the
paper's three jammers.

python scripts/table2.py --algo ome --k 1 --mode a --etas 1,3,10,30 --trials 100 --N 10000 --out runs/table2/ome_a1

--blocks B splits the trials into B independent groups and also reports the metric per group (for a standard error).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import omd  # noqa: E402
from src.env import sinr_db  # noqa: E402
from src.jammers import paper_jammer  # noqa: E402
from src.metrics import pulses_to_hold  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True, help="exp3 | ame | ome | random")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--kstat", type=int, default=None, help="history length on the stationary jammer")
    ap.add_argument("--mode", default="ab", help='OMD-OME history: "ab" (pulse, jam) pairs or "a" own pulses only')
    ap.add_argument("--etas", default="1")
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--blocks", type=int, default=1)
    ap.add_argument("--N", type=int, default=10000)
    ap.add_argument("--jammers", default="stat,smsp,snj")
    ap.add_argument("--seed0", type=int, default=300000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {}
    for kind in a.jammers.split(","):
        jammer = paper_jammer(kind)
        k = a.kstat if (kind == "stat" and a.kstat is not None) else a.k
        for eta in [float(e) for e in a.etas.split(",")]:
            t0 = time.time()
            R = np.stack([omd.run(jammer, omd.make(a.algo, eta, k, mode=a.mode), a.N, a.seed0 + s)
                          for s in range(a.trials)])
            m = R.mean(0)
            n3 = pulses_to_hold(m)
            out = dict(kind=kind, eta=eta, k=k, n3=n3, mean_sinr_db=float(sinr_db(m.mean())),
                       curve_1e2=[float(x) for x in m.reshape(-1, 100).mean(1)] if a.N % 100 == 0 else None,
                       first100=[float(x) for x in m[:100]])
            if a.blocks > 1:
                out["n3_blocks"] = [pulses_to_hold(b.mean(0)) for b in np.array_split(R, a.blocks)]
            res[f"{kind}/eta={eta}"] = out
            print(json.dumps(dict(kind=kind, eta=eta, k=k, n3=n3, sinr=round(float(sinr_db(m.mean())), 3),
                                  sec=round(time.time() - t0))), flush=True)
    args = {k: v for k, v in vars(a).items() if k != "out"}
    json.dump(dict(args=args, res=res), open(os.path.join(a.out, "table2.json"), "w"))
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
