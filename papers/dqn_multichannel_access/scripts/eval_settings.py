"""Evaluate trained DQNs on their own fixed settings (reproduction table rows).
  python scripts/eval_settings.py --settings VIIB_rr_p0.9,VIIC_arb5,VIID_arb_g4,VIIIA_neg1
Reads runs/train_dqn_<setting>.json and runs/dqn_<setting>_params.npz, writes runs/eval_settings.json."""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import eval as EV  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--settings", default="VIIB_rr_p0.9,VIIC_arb5,VIID_arb_g4,VIIIA_neg1")
ap.add_argument("--runs", default=os.path.join(HERE, "..", "runs"))
ap.add_argument("--slots", type=int, default=EV.SLOTS)
ap.add_argument("--worlds", type=int, default=EV.N_WORLDS)
ap.add_argument("--out", default="eval_settings.json")
args = ap.parse_args()
out = {}
for s in args.settings.split(","):
    params, lr = EV.load_params(args.runs, f"dqn_{s}")
    out[s] = dict(EV.evaluate_setting(s, params, T=args.slots, n=args.worlds), lr=lr)
    print(s, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[s].items() if k != "dqn_seed_means"},
          flush=True)
json.dump(out, open(os.path.join(args.runs, args.out), "w"), indent=1)
