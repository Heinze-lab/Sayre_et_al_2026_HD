"""Shared steps of the headless extrapolation pipelines (fit_bee.py, fit_fly.py).

Each function is one step of the original extrapolate-*.ipynb notebooks, without plotting.
"""

import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import least_squares

from cx import extrapolation

INHIBITORY_TYPES = ("Delta7",)


def sorted_projections(projections):
    """Projections with each column list sorted.

    cx.bee / cx.fly build some lists with list(set(...)), whose order changes with Python's
    hash seed. The order changes floating-point rounding in the extrapolation, which is
    enough to send the optimizer to a different (sometimes much worse) local minimum.
    """
    return {roi: {t: {s: sorted(cols) for s, cols in by_s.items()} for t, by_s in by_t.items()}
            for roi, by_t in projections.items()}


def build_extrapolator(rois, cells, columns_by_roi, projections, kernel_settings, closed_eb):
    """`kernel_settings(roi)` returns the keyword arguments for `build_kernel_parameters`."""
    projections = sorted_projections(projections)
    kernel_parameters_by_roi = {}
    next_index = 0
    for roi in rois:
        kernel_parameters_by_roi[roi], next_index = extrapolation.build_kernel_parameters(
            next_index, cells, **kernel_settings(roi))
    return extrapolation.Extrapolator(
        rois, cells, columns_by_roi, projections, kernel_parameters_by_roi,
        kernel_parameter_count=next_index, closed_eb=closed_eb)


def signed(W, types):
    """Copy of W with the outgoing (pre) weights of inhibitory types negated."""
    W = W.copy()
    W[:, np.isin(np.asarray(types), INHIBITORY_TYPES), :] *= -1
    return W


def mirror_extend(ex, W_sample, W_sample_mean, W_sample_std, mirror_path, rng):
    """Fill each group pair with draws from the statistics of its mirror-image pair in the sample.

    Row k of the mirror table describes group k; the group mirroring group g is the row whose
    `mirrored_subtype` is g's subtype (looked up by position, as in the notebooks).
    """
    mirror = pl.read_csv(mirror_path).with_row_index()
    mirror_index = {}
    for k, t, ms in mirror.select("index", "type", "mirrored_subtype").rows():
        mirror_index.setdefault((t, ms), k)  # first match, as in the notebooks
    groups = ex.grouped.select("type", "subtype", "indices").rows()
    W_mirrored = np.zeros_like(W_sample)
    for r in range(len(ex.rois)):
        for pre_type, pre_subtype, pre in groups:
            k = mirror_index[(pre_type, pre_subtype)]
            for post_type, post_subtype, post in groups:
                count = len(pre) * len(post) - (len(pre) if np.array_equal(pre, post) else 0)
                if count <= 0:
                    continue
                l = mirror_index[(post_type, post_subtype)]
                W_mirrored[np.ix_([r], pre, post)] = np.maximum(0, rng.normal(
                    loc=W_sample_mean[r, k, l], scale=W_sample_std[r, k, l], size=(len(pre), len(post))))
    diag = np.arange(W_mirrored.shape[1])
    W_mirrored[:, diag, diag] = 0
    return W_sample + W_mirrored


def fit(ex, target, columns, x0=None, verbose=0):
    """Least-squares fit of the kernels and scales so that `ex.extrapolate(theta, columns)` ≈ target."""
    if x0 is None:
        x0 = ex.init_theta()
    result = least_squares(
        lambda theta: (ex.extrapolate(theta, columns) - target).ravel(),
        jac=lambda theta: ex.jacobian_extrapolate(theta, columns),
        x0=x0, bounds=ex.theta_bounds(), ftol=1e-7, x_scale="jac", verbose=verbose)
    return result


def fit_best(ex, target, columns, x0=None, restarts=0, rng=None, verbose=0, log=print):
    """`fit` from x0 (default init_theta), plus `restarts` fits from random kernels; keep the lowest cost."""
    best = fit(ex, target, columns, x0=x0, verbose=verbose)
    log(f"  start {'given' if x0 is not None else 'init_theta'}: cost {best.cost:.6g}")
    for i in range(restarts):
        start = ex.init_theta()
        start[ex.M * ex.N * ex.N:] = rng.random(ex.kernel_parameter_count)
        result = fit(ex, target, columns, x0=start, verbose=verbose)
        log(f"  random start {i + 1}/{restarts}: cost {result.cost:.6g}")
        if result.cost < best.cost:
            best = result
    return best


def graft(ex, W_sample, W_sample_extended, W_full_cells, out_of_sample_columns, theta, rng):
    """Noisy out-of-sample extrapolation plus the (mirror-extended) sample, per cell.

    Noise is multiplicative with the spread of sample/extrapolation over strong connections.
    """
    W_oos = extrapolation.expand_grouped(ex, ex.extrapolate(theta, out_of_sample_columns))
    strong = W_full_cells > 10
    std = float(np.std(W_sample[strong] / W_full_cells[strong]))
    W_oos_noisy = np.maximum(0, W_oos * rng.normal(1, std, W_oos.shape))
    return W_oos_noisy + W_sample_extended, std


def projectome(columns_by_roi, projections):
    """Projectome as written to *-projectome.json (column lists sorted for stable output)."""
    return {
        "columns": columns_by_roi,
        "projections": {roi: {t: {s: sorted(cols) for s, cols in by_s.items()} for t, by_s in by_t.items()}
                        for roi, by_t in projections.items()},
    }


class Writer:
    """Writes outputs under a results directory and keeps a list of what was written."""

    def __init__(self, results: Path):
        self.results = Path(results)
        self.connectome = self.results / "data" / "connectome"
        self.connectome.mkdir(parents=True, exist_ok=True)
        self.written = []

    def npy(self, name, array):
        path = self.connectome / f"{name}.npy"
        np.save(path, array)
        self.written.append((path, f"shape {array.shape}"))

    def json(self, name, data):
        path = self.results / f"{name}.json"
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        self.written.append((path, ""))

    def structure(self, name, structure):
        path = self.results / f"{name}.json"
        structure.save(path)
        self.written.append((path, ""))

    def report(self):
        for path, note in self.written:
            print(f"  {path}  {note}")


def check_structure_roundtrip(ex, theta, structure_path, columns):
    """The saved structure, applied through `Structure`, must reproduce the fitted extrapolation."""
    structure = extrapolation.Structure.load(structure_path)
    ex2, theta2, _ = structure.extrapolator(
        ex.cells.select("index", "type", "subtype"), ex.columns_by_roi, ex.projections,
        rois=ex.rois, closed_eb=ex.closed_eb)
    a, b = ex.extrapolate(theta, columns), ex2.extrapolate(theta2, columns)
    err = float(np.abs(a - b).max())
    if err > 1e-9 * max(1.0, float(np.abs(a).max())):
        raise RuntimeError(f"saved structure does not reproduce the fit (max |diff| {err})")
    return err
