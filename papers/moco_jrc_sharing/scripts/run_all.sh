#!/bin/sh
# The whole reproduction: the paper's experiment (100 runs; with the same-slot counter variant), four more
# independent batches of 100 runs for the spread between batches, then the table and figure. About 2 minutes on CPU.
# Run from the paper folder.
PY=${PY:-"uv run python"}
$PY scripts/regret.py --immediate --seed 0 --out runs/regret.json
for s in 2 4 6 8; do
  $PY scripts/regret.py --seed $s --out runs/regret_seed$s.json
done
$PY scripts/report.py --runs-dir runs --out results
