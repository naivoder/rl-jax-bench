#!/bin/sh
# Every run behind results/. One CPU core is enough; about 5-15 minutes in total.
PY=${PY:-"uv run python"}
export JAX_PLATFORMS=${JAX_PLATFORMS:-cpu}
$PY scripts/repro.py --mode pc --channels 1 --out runs
$PY scripts/repro.py --mode pcam --channels 1 --out runs
$PY scripts/repro.py --mode pcam --channels 2 --out runs
$PY scripts/fixed_baseline.py --out runs
$PY scripts/report.py --dir runs
$PY scripts/plot.py --dir runs --out runs/fig_pc_single_channel.png
