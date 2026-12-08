#!/bin/sh
# Fetch the authors' RFRL Gym repository at the commit the environment was checked against. The oracle test
# (tests/test_oracle.py) imports its environment and entity code from the clone; it needs no extra packages beyond the
# root environment (the GUI and renderer modules are stubbed by scripts/official/oracle.py).
# Usage (from the paper folder): sh scripts/official/setup.sh
set -e
ROOT=${OFFICIAL_ROOT:-external/official}
COMMIT=dd9aa132ff12a05ff3d936fdf551a022c17bde9c
mkdir -p "$ROOT"
[ -d "$ROOT/rfrl-gym/.git" ] || git clone https://github.com/vtnsiSDD/rfrl-gym "$ROOT/rfrl-gym"
git -C "$ROOT/rfrl-gym" checkout "$COMMIT"
echo "authors' code in $ROOT/rfrl-gym at $COMMIT"
