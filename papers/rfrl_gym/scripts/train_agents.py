"""Train one learner on one published scenario. See src/train.py for the arguments.
  python scripts/train_agents.py --algo tabq --scenario S1
  python scripts/train_agents.py --algo dqn --scenario S2
Writes runs/<tag>/curve.json and runs/<tag>/params.pkl (tag defaults to <algo>_<scenario>)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import train  # noqa: E402

if __name__ == "__main__":
    train.main()
