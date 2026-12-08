#!/bin/sh
# Train and evaluate every learner on every scenario, then rebuild the results table.
# CPU: the tabular learner takes about a minute per scenario; each deep learner (15 agents: 3 learning rates x 5 seeds,
# 2,048 episodes each) takes a few minutes on a GPU and much longer on two CPU cores. Usage: sh scripts/train_all.sh
PY=${PY:-"uv run python"}
set -e
for S in S1 S2 S3 S4 MA2; do
  for A in tabq dqn ppo; do
    $PY scripts/train_agents.py --algo $A --scenario $S
  done
done
$PY scripts/evaluate_agents.py
mkdir -p runs/results
cp runs/eval/*.json runs/results/
for S in S1 S2 S3 S4 MA2; do cp runs/tabq_$S/curve.json runs/results/curve_tabq_$S.json; done
$PY scripts/report.py runs/results
