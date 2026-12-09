#!/bin/sh
# Fetch the DLMA authors' code (the environment this paper builds on) at the pinned commit into $OFFICIAL_ROOT/DLMA.
# Only the numpy environment files under codes/FNN/agent+*/environment.py are used (by make_fixtures.py); no venv needed.
# Usage (from the paper folder): sh scripts/official/setup.sh      OFFICIAL_ROOT defaults to external/official.
set -e
cd "$(dirname "$0")/../.."
OFFICIAL_ROOT=${OFFICIAL_ROOT:-external/official}
COMMIT=d839f85f1f0d01ad70269a6972f53b719fab99ac
mkdir -p "$OFFICIAL_ROOT"
cd "$OFFICIAL_ROOT"
if [ ! -d DLMA/.git ]; then
  git clone https://github.com/YidingYu/DLMA.git DLMA
fi
git -C DLMA checkout -q "$COMMIT"
echo "DLMA author code ready in $(pwd)/DLMA"
