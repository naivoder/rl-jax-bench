"""Train the paper's RPPO (or memoryless PPO with --ff) on a fixed jamming schedule. See src/train.py.
  python scripts/train_rppo.py --tag rppo_s0 --sched 0 --epochs 8 --flat_stop --min_iters 400
Writes runs/<tag>/train.json and runs/<tag>/params.pkl."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import train  # noqa: E402

if __name__ == "__main__":
    train.main()
