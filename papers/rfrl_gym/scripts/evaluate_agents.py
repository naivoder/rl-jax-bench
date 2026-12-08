"""Evaluate trained agents on their own scenario (1,000 episodes). See src/eval.py.
  python scripts/evaluate_agents.py [--tags tabq_S1,dqn_S1]
Reads runs/<tag>/, writes runs/eval/<tag>.json."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import eval as evaluate  # noqa: E402

if __name__ == "__main__":
    evaluate.main()
