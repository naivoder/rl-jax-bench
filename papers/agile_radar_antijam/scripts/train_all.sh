#!/bin/sh
# Train RPPO and the memoryless PPO on each of the eight jamming schedules (5 seeds each), evaluate them and rebuild
# the results table. Sequential, one process. On one GPU a schedule (5 seeds at once) took 13-25 minutes for RPPO
# at 400 iterations, about 1.5 hours for the 2,000-iteration SPJ_1-3 runs and 9-21 minutes for PPO. On CPU it is
# much slower (about 3 s per iteration per run on one core), so use a GPU for the full set.
# Usage: sh scripts/train_all.sh        (PY=python sh scripts/train_all.sh to pick the interpreter)
PY=${PY:-"uv run python"}
set -e
# RPPO, flat-stop rule (stop once validation moved < 0.005 over the last fifth, at least 400 iterations)
for S in 0 1 2 3 7; do
  $PY scripts/train_rppo.py --tag rppo_s$S --sched $S --epochs 8 --chunk 25 --flat_stop --min_iters 400 --iters 6000
done
# RPPO on SPJ_1-3: fixed 2,000 iterations, no early stop (the 400-iteration runs had not left a 3-carrier plateau)
for S in 4 5 6; do
  $PY scripts/train_rppo.py --tag rppo_s$S --sched $S --epochs 8 --chunk 25 --iters 2000
done
# memoryless PPO, same flat-stop rule
for S in 0 1 2 3 4 5 6 7; do
  $PY scripts/train_rppo.py --tag ppo_s$S --sched $S --ff --epochs 8 --chunk 25 --flat_stop --min_iters 400 --iters 6000
done
# evaluation on the paper settings, with a random initial phase, and the random baseline
$PY scripts/evaluate.py --ckpt runs/rppo_s?/params.pkl --out runs/eval_rppo.json
$PY scripts/evaluate.py --ckpt runs/ppo_s?/params.pkl --out runs/eval_ppo.json
$PY scripts/evaluate.py --ckpt runs/rppo_s?/params.pkl --random_phase --mean_only --out runs/eval_rppo_random_phase.json
$PY scripts/evaluate.py --ckpt runs/ppo_s?/params.pkl --random_phase --mean_only --out runs/eval_ppo_random_phase.json
$PY scripts/evaluate.py --random --n_tasks 500 --mean_only --out runs/eval_random.json
$PY scripts/summarize_training.py runs/train_summary.json runs/rppo_s?/train.json runs/ppo_s?/train.json
mkdir -p runs/results
cp runs/eval_*.json runs/train_summary.json runs/results/
$PY scripts/report.py runs/results
