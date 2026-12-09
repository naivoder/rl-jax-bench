#!/bin/sh
# The full reproduction: Scenario 1 and the continual scenarios at the paper's budget (450 epochs of Scenario 1,
# 500 epochs per environment, 5 seeds), once per learning rate, then the table.
# The paper's learning rate is 0.01; the other three rates are the ones reported next to it in the README.
# One GPU: about an hour per rate. On two CPU cores it is about 70 minutes per rate.
# Usage: sh scripts/train_all.sh        (PY=python sh scripts/train_all.sh to pick the interpreter)
PY=${PY:-"uv run python"}
set -e
$PY scripts/run_paper.py --lr 0.01 --out runs/dqn_lr0.01
for LR in 1e-3 1e-4 1e-5; do
  $PY scripts/run_paper.py --lr $LR --out runs/dqn_lr$LR
done
mkdir -p runs/results
for LR in 0.01 1e-3 1e-4 1e-5; do
  cp runs/dqn_lr$LR/paper.json runs/results/paper_lr$LR.json
done
$PY scripts/report.py runs/results
