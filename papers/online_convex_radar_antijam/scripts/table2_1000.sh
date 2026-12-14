#!/bin/sh
# The paper's trial count (1000 trials x 10000 pulses), split into 10 blocks of 100 trials for a standard error,
# at the settings that bracket the paper's Table II (about 45 CPU minutes).
# Writes runs/table2_1000/<tag>/table2.json; copy the folders to results/table2_1000/ to refresh the report.
PY=${PY:-"uv run python"}
O=${OUT:-runs/table2_1000}
run() { tag=$1; shift; $PY scripts/table2.py "$@" --trials 1000 --blocks 10 --out $O/$tag; }
run exp3 --algo exp3 --jammers stat --etas 0.003
run ame --algo ame --jammers stat --etas 0.03
run ome_stat --algo ome --k 0 --mode ab --jammers stat --etas 30
run ome_own_k1 --algo ome --k 1 --mode a --jammers smsp,snj --etas 1,3
run ome_pairs_k2 --algo ome --k 2 --mode ab --jammers smsp,snj --etas 30
