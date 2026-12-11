"""Fit the extrapolation model to the fly ROI sample and write the structure and connectomes.

Headless version of extrapolate-fly.ipynb. Run from anywhere; data paths are relative to code/.
The fly has a full (hemibrain) ground truth, so the model is also fitted to all columns of it
("simplified ground truth") for validation.

Writes, under --results (default ../results):
  fly-projectome.json                       columns and projections per ROI
  fly-structure.json                        kernels (unnormalized) and scales fitted to the ROI sample
  fly-truth-structure.json                  kernels and scales fitted to the full ground truth
  data/connectome/fly-kernels.npy           parameter vector fitted to the sample
  data/connectome/fly-truth-kernels.npy     parameter vector fitted to the ground truth
  data/connectome/fly-truth-full.npy        ground truth, per cell, signed
  data/connectome/fly-truth-mean-conn.npy   ground truth, per group, signed
  data/connectome/fly-truth-simplified.npy  fit to ground truth, all columns, per group, signed
  data/connectome/fly-sample-full.npy       ROI sample, per cell, signed
  data/connectome/fly-sample-mean.npy       ROI sample, per group (fit target)
  data/connectome/fly-extrapolated-sample-mean.npy   fit evaluated on the sample columns
  data/connectome/fly-mean-conn.npy         extrapolation over all columns, per group, signed
  data/connectome/fly-extrapolated-full.npy extrapolation over all columns, per cell, signed
  data/connectome/fly-grafted-full.npy      noisy out-of-sample extrapolation + mirror-extended sample, per cell, signed
Signed: outgoing Delta7 weights negated.
"""

import argparse
import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
os.chdir(CODE)                       # cx.fly reads ../data relative to code/
sys.path.insert(0, str(CODE))
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog=__doc__.split("\n\n", 1)[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("../results"), help="output directory (default ../results)")
    p.add_argument("--seed", type=int, default=0, help="seed for the mirror extension and grafting noise")
    p.add_argument("--init", type=Path, help="start the sample fit from this parameter vector (.npy) instead of init_theta()")
    p.add_argument("--restarts", type=int, default=0, help="extra fits from random kernels; the lowest cost is kept (default 0)")
    p.add_argument("-v", "--verbose", action="count", default=0, help="print optimizer progress")
    args = p.parse_args()

    from cx import extrapolation, pipeline
    from cx.fly import (CELLS, ROIS, COLUMNS_BY_ROI, COLUMNS, PROJECTIONS, W_sample, W_ground,
                        SAMPLE, EXTENDED_SAMPLE)

    rng = np.random.default_rng(args.seed)
    fit_rng = np.random.default_rng([args.seed, 1])  # separate stream: restarts don't change the noise draws
    out = pipeline.Writer(args.results)
    ex = pipeline.build_extrapolator(
        ROIS, CELLS, COLUMNS_BY_ROI, PROJECTIONS, closed_eb=True,
        kernel_settings=lambda roi: dict(columnar_kernel_size=5, symmetric_epgs=True, epg_width=5,
                                         symmetric_delta7=False))
    cell_types, group_types = CELLS["type"].to_list(), ex.grouped["type"].to_list()
    verbose = 2 if args.verbose else 0

    out.json("fly-projectome", pipeline.projectome(COLUMNS_BY_ROI, PROJECTIONS))
    out.npy("fly-truth-full", pipeline.signed(W_ground, cell_types))
    out.npy("fly-sample-full", pipeline.signed(W_sample, cell_types))

    W_sample_mean = ex.group(W_sample)
    W_sample_std = np.sqrt(ex.group_var(W_sample, W_sample_mean))
    W_sample_extended = pipeline.mirror_extend(
        ex, W_sample, W_sample_mean, W_sample_std, "../data/connectome/fly-cells-mirror.csv", rng)

    # Fit to the ROI sample
    x0 = np.load(args.init) if args.init else None
    result = pipeline.fit_best(ex, W_sample_mean, SAMPLE, x0=x0, restarts=args.restarts, rng=fit_rng, verbose=verbose)
    theta = result.x
    print(f"sample fit: {ex.theta_len()} parameters, cost {result.cost:.6g}, {result.nfev} evaluations, {result.message}")

    out.npy("fly-kernels", theta)
    out.structure("fly-structure", extrapolation.Structure.from_extrapolator(ex, theta))
    out.npy("fly-sample-mean", W_sample_mean)
    out.npy("fly-extrapolated-sample-mean", ex.extrapolate(theta, SAMPLE))

    W_full = ex.extrapolate(theta, COLUMNS)
    W_full_cells = extrapolation.expand_grouped(ex, W_full)
    out.npy("fly-mean-conn", pipeline.signed(W_full, group_types))
    out.npy("fly-extrapolated-full", pipeline.signed(W_full_cells, cell_types))

    W_grafted, noise_std = pipeline.graft(
        ex, W_sample, W_sample_extended, W_full_cells, set(COLUMNS) - set(EXTENDED_SAMPLE), theta, rng)
    print(f"grafting noise std: {noise_std:.4g}")
    out.npy("fly-grafted-full", pipeline.signed(W_grafted, cell_types))

    # Fit to the full ground truth ("simplified ground truth")
    W_ground_mean = ex.group(W_ground)
    out.npy("fly-truth-mean-conn", pipeline.signed(W_ground_mean, group_types))
    result_truth = pipeline.fit_best(ex, W_ground_mean, COLUMNS, restarts=args.restarts, rng=fit_rng, verbose=verbose)
    theta_truth = result_truth.x
    print(f"ground-truth fit: cost {result_truth.cost:.6g}, {result_truth.nfev} evaluations, {result_truth.message}")
    out.npy("fly-truth-kernels", theta_truth)
    out.structure("fly-truth-structure", extrapolation.Structure.from_extrapolator(ex, theta_truth))
    out.npy("fly-truth-simplified", pipeline.signed(ex.extrapolate(theta_truth, COLUMNS), group_types))

    for name, th in (("fly-structure", theta), ("fly-truth-structure", theta_truth)):
        err = pipeline.check_structure_roundtrip(ex, th, args.results / f"{name}.json", COLUMNS)
        print(f"{name}.json reproduces its fit (max |diff| {err:.2g})")
    print("wrote:")
    out.report()


if __name__ == "__main__":
    main()
