#!/bin/sh
# Train GMA (5 seeds, 100 episodes), evaluate on the paper's tasks, regenerate the tables. Run from the paper folder.
# Training takes about 3 minutes on one GPU for the 5 seeds (CPU: much longer, see README).
set -e
PY=${PY:-"uv run python"}
$PY src/gma_train.py --tag gma --out runs/train --seeds 5 --episodes 100 --gsteps 100 --lr 3e-3
$PY scripts/evaluate.py --ckpt runs/train/gma_best.pkl --cells fig5,fig6,fig4 --out runs/eval
$PY scripts/report.py --eval runs/eval --out runs/report
