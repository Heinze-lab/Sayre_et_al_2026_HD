#!/usr/bin/env bash
# Reproduce fit_fly.py's extrapolations from fly-projectome.json + fly(-truth)-structure.json with extrapolate.py.
# Usage: ./extrapolate-fly.sh [output directory]   (default ../results/data/connectome/cli)
set -euo pipefail
cd "$(dirname "$0")"
OUT="${1:-../results/data/connectome/cli}"
mkdir -p "$OUT"

# Same settings as fit_fly.py: ROIs PB, EB (NO is not used); closed EB; fly cell groups
# (fly-cells-grouped.csv = fly-cells.csv without L4R6, L6R4, L7R3, as in cx/fly.py); Delta7 inhibitory
OPTS=(--cells ../data/connectome/fly-cells-grouped.csv --rois PB EB --closed-eb)
FLY=(../results/fly-projectome.json ../results/fly-structure.json "${OPTS[@]}")
TRUTH=(../results/fly-projectome.json ../results/fly-truth-structure.json "${OPTS[@]}")
# SAMPLE in cx/fly.py (columns covered by the ROI sample)
SAMPLE=(L3L L3R L4L L4R L5L L5R L6R c1L c2L c2R c3R)

python3 extrapolate.py "${FLY[@]}" --inhibitory Delta7            -o "$OUT/fly-mean-conn.npy"
python3 extrapolate.py "${FLY[@]}" --inhibitory Delta7 --per-cell -o "$OUT/fly-extrapolated-full.npy"
python3 extrapolate.py "${FLY[@]}" --columns "${SAMPLE[@]}"       -o "$OUT/fly-extrapolated-sample-mean.npy"
python3 extrapolate.py "${TRUTH[@]}" --inhibitory Delta7          -o "$OUT/fly-truth-simplified.npy"
