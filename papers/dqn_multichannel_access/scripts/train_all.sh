#!/bin/sh
# Train the published DQN on the four settings of the reproduction table, evaluate it and rebuild the table.
# GPU: about 20-30 minutes per setting (3 learning rates x 5 seeds at once). Usage: sh scripts/train_all.sh
# Needs the trace for the last step: sh scripts/official/setup.sh
PY=${PY:-"uv run python"}
set -e
for S in VIIB_rr_p0.9 VIIC_arb5 VIID_arb_g4; do
  $PY scripts/train_dqn.py --setting $S --lrs 1e-5,1e-4,1e-3 --tag dqn_$S
done
$PY scripts/train_dqn.py --setting VIIIA_neg1 --lrs 1e-5,1e-4,1e-3 --n_val 128 --tag dqn_VIIIA_neg1   # 128 validation worlds
$PY scripts/eval_settings.py
$PY scripts/summarize_training.py
$PY scripts/trace_table.py
mkdir -p runs/results && cp runs/eval_settings.json runs/train_summary.json runs/trace_table.json runs/results/
$PY scripts/report.py runs/results
