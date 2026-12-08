"""Train the published DQN on one fixed setting. See src/train.py for the arguments.
  python scripts/train_dqn.py --setting VIIB_rr_p0.9 --lrs 1e-5,1e-4,1e-3 --tag dqn_VIIB_rr_p0.9
Writes runs/train_<tag>.json and runs/<tag>_params.npz."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import train  # noqa: E402

if __name__ == "__main__":
    train.main()
