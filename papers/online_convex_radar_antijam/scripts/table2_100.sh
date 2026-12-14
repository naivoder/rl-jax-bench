#!/bin/sh
# Step-size / history grids of Table II at 100 trials x 10000 pulses (about 30 CPU minutes, one core).
# Writes runs/table2_100/<tag>/table2.json; copy the folders to results/table2_100/ to refresh the report.
PY=${PY:-"uv run python"}
O=${OUT:-runs/table2_100}
run() { tag=$1; shift; $PY scripts/table2.py "$@" --trials 100 --out $O/$tag; }
# literal history of Sec. IV-B: k = 2 (pulse, jam) pairs on the reactive jammers, k = 0 on the stationary one
run ome_pairs_k2 --algo ome --k 2 --kstat 0 --mode ab --etas 1,3,10,30
run ome_pairs_k2_hi --algo ome --k 2 --mode ab --jammers smsp,snj --etas 100,300
# one (pulse, jam) pair
run ome_pairs_k1 --algo ome --k 1 --mode ab --jammers smsp,snj --etas 1,3,10,30
# radar's own past pulses only
run ome_own_k2 --algo ome --k 2 --mode a --jammers smsp,snj --etas 1,3,10,30
run ome_own_k1 --algo ome --k 1 --mode a --jammers smsp,snj --etas 1,3,10,30
run ome_own_k1_hi --algo ome --k 1 --mode a --jammers smsp,snj --etas 100,300
run ome_own_k1_stat --algo ome --k 1 --mode a --jammers stat --etas 30,100
# baselines on the stationary jammer
run exp3 --algo exp3 --jammers stat --etas 0.003,0.01,0.03,0.1
run ame --algo ame --jammers stat --etas 0.01,0.03,0.1,0.3
# baselines on the reactive jammers (the paper reports them as not reached within 1e4 pulses)
run exp3_reactive --algo exp3 --jammers smsp,snj --etas 0.03,0.1
run ame_reactive --algo ame --jammers smsp,snj --etas 0.1,0.3
