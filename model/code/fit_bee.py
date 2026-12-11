"""Fit the extrapolation model to the bee ROI sample and write the structure and connectomes.

Headless version of extrapolate-bee.ipynb. Run from anywhere; data paths are relative to code/.

Writes, under --results (default ../results):
  bee-projectome.json                       columns and projections per ROI
  bee-structure.json                        fitted kernels (unnormalized) and scales
  data/connectome/bee-kernels.npy           fitted parameter vector (theta)
  data/connectome/bee-sample-full.npy       ROI sample, per cell, signed
  data/connectome/bee-sample-mean.npy       ROI sample, per group (fit target)
  data/connectome/bee-extrapolated-sample-mean.npy   fit evaluated on the sample columns
  data/connectome/bee-mean-conn.npy         extrapolation over all columns, per group, signed
  data/connectome/bee-extrapolated-full.npy extrapolation over all columns, per cell, signed
  data/connectome/bee-grafted-full.npy      noisy out-of-sample extrapolation + mirror-extended sample, per cell, signed
  data/connectome/bee-grafted.npy           the same, per group, signed
Signed: outgoing Delta7 weights negated.
"""

import argparse
import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
os.chdir(CODE)                       # cx.bee reads ../data relative to code/
sys.path.insert(0, str(CODE))
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog=__doc__.split("\n\n", 1)[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("../results"), help="output directory (default ../results)")
    p.add_argument("--seed", type=int, default=0, help="seed for the mirror extension and grafting noise")
    p.add_argument("--init", type=Path, help="start the fit from this parameter vector (.npy) instead of init_theta()")
    p.add_argument("--restarts", type=int, default=0, help="extra fits from random kernels; the lowest cost is kept (default 0)")
    p.add_argument("-v", "--verbose", action="count", default=0, help="print optimizer progress")
    args = p.parse_args()

    from cx import extrapolation, pipeline
    from cx.bee import CELLS, ROIS, COLUMNS_BY_ROI, COLUMNS, PROJECTIONS, W_sample, SAMPLE, EXTENDED_SAMPLE

    rng = np.random.default_rng(args.seed)
    fit_rng = np.random.default_rng([args.seed, 1])  # separate stream: restarts don't change the noise draws
    out = pipeline.Writer(args.results)
    ex = pipeline.build_extrapolator(
        ROIS, CELLS, COLUMNS_BY_ROI, PROJECTIONS, closed_eb=False,
        kernel_settings=lambda roi: dict(columnar_kernel_size=3, symmetric_epgs=roi == "PB", epg_width=3,
                                         symmetric_delta7=False))
    cell_types, group_types = CELLS["type"].to_list(), ex.grouped["type"].to_list()

    out.json("bee-projectome", pipeline.projectome(COLUMNS_BY_ROI, PROJECTIONS))
    out.npy("bee-sample-full", pipeline.signed(W_sample, cell_types))

    W_sample_mean = ex.group(W_sample)
    W_sample_std = np.sqrt(ex.group_var(W_sample, W_sample_mean))
    W_sample_extended = pipeline.mirror_extend(
        ex, W_sample, W_sample_mean, W_sample_std, "../data/connectome/bee-cells-mirror.csv", rng)

    x0 = np.load(args.init) if args.init else None
    result = pipeline.fit_best(ex, W_sample_mean, SAMPLE, x0=x0, restarts=args.restarts, rng=fit_rng,
                              verbose=2 if args.verbose else 0)
    theta = result.x
    print(f"fit: {ex.theta_len()} parameters, cost {result.cost:.6g}, {result.nfev} evaluations, {result.message}")

    out.npy("bee-kernels", theta)
    out.structure("bee-structure", extrapolation.Structure.from_extrapolator(ex, theta))
    out.npy("bee-sample-mean", W_sample_mean)
    out.npy("bee-extrapolated-sample-mean", ex.extrapolate(theta, SAMPLE))

    W_full = ex.extrapolate(theta, COLUMNS)
    W_full_cells = extrapolation.expand_grouped(ex, W_full)
    out.npy("bee-mean-conn", pipeline.signed(W_full, group_types))
    out.npy("bee-extrapolated-full", pipeline.signed(W_full_cells, cell_types))

    W_grafted, noise_std = pipeline.graft(
        ex, W_sample, W_sample_extended, W_full_cells, set(COLUMNS) - set(EXTENDED_SAMPLE), theta, rng)
    print(f"grafting noise std: {noise_std:.4g}")
    out.npy("bee-grafted-full", pipeline.signed(W_grafted, cell_types))
    out.npy("bee-grafted", pipeline.signed(ex.group(W_grafted), group_types))

    err = pipeline.check_structure_roundtrip(ex, theta, args.results / "bee-structure.json", COLUMNS)
    print(f"structure file reproduces the fit (max |diff| {err:.2g})")
    print("wrote:")
    out.report()


if __name__ == "__main__":
    main()
