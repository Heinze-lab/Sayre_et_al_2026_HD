#!/usr/bin/env bash
# Reproduce fit_bee.py's extrapolations from bee-projectome.json + bee-structure.json with extrapolate.py.
# Usage: ./extrapolate-bee.sh [output directory]   (default ../results/data/connectome/cli)
set -euo pipefail
cd "$(dirname "$0")"
OUT="${1:-../results/data/connectome/cli}"
mkdir -p "$OUT"

# Same settings as fit_bee.py: ROIs PB, EB; open EB; bee cell table; Delta7 inhibitory
COMMON=(../results/bee-projectome.json ../results/bee-structure.json
        --cells ../data/connectome/bee-cells.parquet --rois PB EB --open-eb)
# SAMPLE in cx/bee.py (columns covered by the ROI sample)
SAMPLE=(L2L L3L L3R L4L L4R L5L L5R L6R c1L c1R c2L c2R)

python3 extrapolate.py "${COMMON[@]}" --inhibitory Delta7            -o "$OUT/bee-mean-conn.npy"
python3 extrapolate.py "${COMMON[@]}" --inhibitory Delta7 --per-cell -o "$OUT/bee-extrapolated-full.npy"
python3 extrapolate.py "${COMMON[@]}" --columns "${SAMPLE[@]}"       -o "$OUT/bee-extrapolated-sample-mean.npy"
