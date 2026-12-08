"""Evaluate trained policies or the random baseline on the paper's schedules. See src/eval.py.
  python scripts/evaluate.py --ckpt runs/rppo_s0/params.pkl --out runs/eval_rppo_s0.json"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import eval as ev  # noqa: E402

if __name__ == "__main__":
    ev.main()
