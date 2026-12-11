"""Plot fly ground truth, simplified ground truth and extrapolation side by side (grouped, summed over ROIs).

Reads the outputs of fit_fly.py and writes ../results/extrapolation-full-comparison.pdf.
"""

import argparse
import os
from pathlib import Path

CODE = Path(__file__).resolve().parent
os.chdir(CODE)
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from cx.plotting import plot_grouped_weights


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--results", type=Path, default=Path("../results"), help="results directory (default ../results)")
    args = p.parse_args()

    connectome = args.results / "data" / "connectome"
    groups = pl.read_csv("../data/connectome/fly-cells-grouped.csv")
    labels = groups["type"] + "_" + groups["subtype"]

    panels = [
        ("ground truth", "fly-truth-mean-conn"),
        ("simplified fly ground truth", "fly-truth-simplified"),
        ("extrapolated fly", "fly-mean-conn"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(24, 6))
    for ax, (title, name) in zip(axes, panels):
        W = np.load(connectome / f"{name}.npy")
        if W.shape[1] != len(labels):
            raise ValueError(f"{name}.npy has {W.shape[1]} groups, fly-cells-grouped.csv {len(labels)}")
        ax.set_title(title)
        plot_grouped_weights(W.sum(0), labels, ax=ax)

    out = args.results / "extrapolation-full-comparison.pdf"
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
