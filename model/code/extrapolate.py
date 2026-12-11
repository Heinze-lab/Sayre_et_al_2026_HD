"""Extrapolate a full central-complex connectome from a projectome and a fitted structure.

The projectome says which columns exist in each ROI and where each cell type/subtype
projects (e.g. results/bee-projectome.json). The structure holds the fitted arborization
kernels and connection scales (e.g. results/bee-structure.json). The two need not come
from the same species, which is how hybrid models are made.

Examples (run from code/):

    # bee, grouped mean connectivity per cell pair, Delta7 inhibitory
    python extrapolate.py ../results/bee-projectome.json ../results/bee-structure.json \\
        -o ../results/data/connectome/bee-mean-conn.npy \\
        --cells ../data/connectome/bee-cells.parquet --inhibitory Delta7 \\
        --groups-out ../results/data/connectome/bee-mean-conn-groups.csv

    # per-cell matrix instead of per-group
    python extrapolate.py ... --cells ../data/connectome/bee-cells.parquet --per-cell -o out.npy
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from cx.extrapolation import Structure, expand_grouped


def load_cells(path: Path | None, projections: dict) -> tuple[pl.DataFrame, bool]:
    """Return a one-row-per-cell table (index, type, subtype) and whether counts are known.

    Accepts CSV or parquet with "type" and "subtype" columns, either one row per cell or one
    row per group with a "count" column (the *-cells-grouped.csv format). Without a file, one
    group per (type, subtype) in the projectome is used, in first-seen order.
    """
    if path is None:
        groups = []
        for by_type in projections.values():
            for cell_type, by_subtype in by_type.items():
                for subtype in by_subtype:
                    if (cell_type, subtype) not in groups:
                        groups.append((cell_type, subtype))
        # Counts unknown: two placeholder rows per group so that the Extrapolator's
        # "no autapses in single-cell groups" rule does not zero any group diagonal.
        rows = [g for g in groups for _ in range(2)]
        cells = pl.DataFrame(rows, schema=["type", "subtype"], orient="row")
        return cells.with_row_index("index"), False

    cells = pl.read_parquet(path) if path.suffix == ".parquet" else pl.read_csv(path)
    missing = {"type", "subtype"} - set(cells.columns)
    if missing:
        sys.exit(f"error: {path} lacks column(s) {sorted(missing)}")
    if "count" in cells.columns:
        cells = cells.select("type", "subtype", pl.col("count").cast(pl.Int64)).filter(pl.col("count") > 0)
        cells = cells.select(pl.col("type", "subtype").repeat_by("count").explode())
    return cells.select("type", "subtype").with_row_index("index"), True


def check_subtypes(cells: pl.DataFrame, projections: dict, rois: list[str]) -> list[str]:
    """Report subtypes in the cell table that never project anywhere, and vice versa."""
    notes = []
    known = set(cells.select("type", "subtype").unique().rows())
    projected = {(t, s) for roi in rois for t, by_s in projections[roi].items() for s in by_s}
    for t, s in sorted(known - projected):
        notes.append(f"{t} {s}: in cell table but has no projections in {rois}; it will be unconnected")
    for t, s in sorted(projected - known):
        notes.append(f"{t} {s}: in projectome but not in cell table; ignored")
    return notes


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog=__doc__.split("\n\n", 2)[2],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("projectome", type=Path, help="JSON with 'columns' (per ROI) and 'projections' (ROI -> type -> subtype -> columns)")
    p.add_argument("structure", type=Path, help="JSON with fitted 'kernels' and 'scales'")
    p.add_argument("-o", "--output", type=Path, required=True, help="output .npy, shape (ROI, pre, post)")
    p.add_argument("--cells", type=Path, help="cell table (CSV/parquet, one row per cell or with a 'count' column); "
                   "fixes group order and counts. Required for --per-cell and for removing autapses in single-cell groups")
    p.add_argument("--per-cell", action="store_true", help="output (ROI, cell, cell) instead of (ROI, group, group)")
    p.add_argument("--inhibitory", nargs="*", default=[], metavar="TYPE", help="negate outgoing weights of these cell types (e.g. Delta7)")
    p.add_argument("--rois", nargs="+", help="ROIs to include, in output order (default: projectome order, where the structure has kernels)")
    cols = p.add_mutually_exclusive_group()
    cols.add_argument("--columns", nargs="+", metavar="COL", help="only use these columns (e.g. to extrapolate within a sample)")
    cols.add_argument("--exclude-columns", nargs="+", default=[], metavar="COL", help="columns to leave out (e.g. to extrapolate outside a sample)")
    eb = p.add_mutually_exclusive_group()
    eb.add_argument("--closed-eb", dest="closed_eb", action="store_true", default=None, help="treat EB columns as a ring")
    eb.add_argument("--open-eb", dest="closed_eb", action="store_false", help="treat EB columns as a line (bee fit)")
    p.add_argument("--groups-out", type=Path, help="write group order as CSV (index,type,subtype,count), as read by cx.model.Model")
    p.add_argument("--scales-from", type=Path, metavar="STRUCTURE", help="take the scales from this structure file "
                   "(kernels still come from `structure`), e.g. for hybrids of one fit's kernels and another's scales. "
                   "Scales into a type are multiplied by the ratio of its input-kernel peaks (scales file / structure), "
                   "since a fit only determines scale x peak; this changes only non-columnar kernels (Delta7 input)")
    p.add_argument("--allow-normalized", action="store_true", help="accept a structure file whose kernels were normalized to max 1 (old notebook export)")
    args = p.parse_args(argv)

    projectome = json.loads(args.projectome.read_text())
    columns_by_roi, projections = projectome["columns"], projectome["projections"]
    structure = Structure.load(args.structure)
    sources = [(args.structure, structure)]
    peak_factors = {}
    if args.scales_from:
        scales_structure = Structure.load(args.scales_from)
        structure, peak_factors = structure.with_scales_from(scales_structure)
        sources.append((args.scales_from, scales_structure))

    for path, s in sources:
        if s.is_normalized:
            msg = (f"{path} was written with every kernel divided by its maximum, which changes "
                   "results wherever a kernel's maximum is not 1 (e.g. fitted Delta7 input kernels). "
                   "Re-export it with Structure.from_extrapolator(...).save(...)")
            if not args.allow_normalized:
                sys.exit(f"error: {msg}, or pass --allow-normalized to use it anyway.")
            print(f"warning: {msg}.", file=sys.stderr)

    cells, counts_known = load_cells(args.cells, projections)
    if args.per_cell and not counts_known:
        sys.exit("error: --per-cell needs --cells")

    all_columns = {c for cols in columns_by_roi.values() for c in cols}
    excluded = set(args.exclude_columns) if args.columns is None else all_columns - set(args.columns)
    unknown = (set(args.exclude_columns) | set(args.columns or [])) - all_columns
    if unknown:
        sys.exit(f"error: unknown column(s) {sorted(unknown)}")

    extrapolator, theta, warnings = structure.extrapolator(
        cells, columns_by_roi, projections, rois=args.rois, closed_eb=args.closed_eb,
    )
    warnings += check_subtypes(cells, projections, extrapolator.rois)
    for inh in args.inhibitory:
        if inh not in extrapolator.types["type"].to_list():
            warnings.append(f"--inhibitory {inh}: no such cell type")
    if not counts_known:
        warnings.append("no --cells given: group order from projectome, group sizes unknown (diagonals kept)")

    columns = {c for roi in extrapolator.rois for c in columns_by_roi[roi]} - excluded
    W = extrapolator.extrapolate(theta, columns)
    if args.per_cell:
        W = expand_grouped(extrapolator, W)
        pre_types = extrapolator.cells["type"]
    else:
        pre_types = extrapolator.grouped["type"]
    W[:, pre_types.is_in(args.inhibitory).to_numpy(), :] *= -1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, W)
    if args.groups_out:
        groups = extrapolator.grouped.select(pl.row_index("index"), "type", "subtype", "count")
        if not counts_known:
            groups = groups.with_columns(count=pl.lit(None, dtype=pl.UInt32))
        args.groups_out.parent.mkdir(parents=True, exist_ok=True)
        groups.write_csv(args.groups_out)

    for (roi, post), f in sorted(peak_factors.items()):
        print(f"note: scales into {post} in {roi} multiplied by {f:.4g} (ratio of input-kernel peaks, "
              f"{args.scales_from.name} / {args.structure.name})", file=sys.stderr)
    for w in dict.fromkeys(warnings):
        print(f"warning: {w}", file=sys.stderr)
    axis = "cell" if args.per_cell else "group"
    n_cells = f", {len(extrapolator.cells)} cells" if counts_known else ""
    print(f"wrote {args.output}: shape {W.shape} (ROI x pre {axis} x post {axis}), "
          f"ROIs {extrapolator.rois}, closed EB {extrapolator.closed_eb}, "
          f"{len(extrapolator.grouped)} groups{n_cells}", file=sys.stderr)


if __name__ == "__main__":
    main()
