#!/bin/sh
# Fetch the authors' channel-model repository (simulation settings and the real data trace; it has no learning code)
# at the commit used here and place the trace where scripts/trace_table.py expects it.
# Usage (from the paper folder): sh scripts/official/setup.sh
set -e
ROOT=${OFFICIAL_ROOT:-external/official}
COMMIT=a59051dd1d61c3b0bb9fa5f949fcce3b60079592
mkdir -p "$(dirname "$ROOT")" external/data
[ -d "$ROOT/.git" ] || git clone https://github.com/ANRGUSC/MultichannelDQN-channelModel "$ROOT"
git -C "$ROOT" checkout "$COMMIT"
cp "$ROOT/real_data_trace.csv" external/data/real_data_trace.csv
echo "trace in external/data/real_data_trace.csv; settings file: $ROOT/simulation_channel_model"
