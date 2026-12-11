#!/usr/bin/env bash
# Hybrid connectomes on the fly projectome (fly columns, projections and cells):
#   hybrid-fly-bee-scales-*   fly kernels, bee scales
#   hybrid-fly-bee-kernels-*  bee kernels, fly scales
# Scales into Delta7 are matched to the Delta7 input kernel peak they are used with; see extrapolate.py --help.
# Usage: ./extrapolate-hybrid.sh [output directory]   (default ../results/data/connectome)
set -euo pipefail
cd "$(dirname "$0")"
OUT="${1:-../results/data/connectome}"
mkdir -p "$OUT"

FLY=(--cells ../data/connectome/fly-cells-grouped.csv --rois PB EB --closed-eb --inhibitory Delta7)

BEE_SCALES=(../results/fly-projectome.json ../results/fly-structure.json --scales-from ../results/bee-structure.json "${FLY[@]}")
python3 extrapolate.py "${BEE_SCALES[@]}"            -o "$OUT/hybrid-fly-bee-scales-mean-conn.npy"
python3 extrapolate.py "${BEE_SCALES[@]}" --per-cell -o "$OUT/hybrid-fly-bee-scales-full.npy"

BEE_KERNELS=(../results/fly-projectome.json ../results/bee-structure.json --scales-from ../results/fly-structure.json "${FLY[@]}")
python3 extrapolate.py "${BEE_KERNELS[@]}"            -o "$OUT/hybrid-fly-bee-kernels-mean-conn.npy"
python3 extrapolate.py "${BEE_KERNELS[@]}" --per-cell -o "$OUT/hybrid-fly-bee-kernels-full.npy"
