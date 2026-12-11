# Hybrid models

A connectome is extrapolated from three ingredients, each of which can come from a different fit or species:

| Ingredient | File | Contents |
|---|---|---|
| Projectome | `results/<species>-projectome.json` | Columns per ROI, and the columns each cell type/subtype projects to |
| Kernels | `results/<species>-structure.json` | Fitted output and input arborization kernels per ROI and cell type |
| Scales | `results/<species>-structure.json` | Fitted connection scale per ROI and pre/post cell-type pair |

`fit_bee.py` and `fit_fly.py` write the projectome and structure files. `extrapolate.py` combines them:

```bash
python extrapolate.py PROJECTOME STRUCTURE [--scales-from STRUCTURE2] --cells CELLS -o OUT.npy [options]
```

The kernels come from `STRUCTURE`. The scales come from `STRUCTURE2` if given, otherwise from `STRUCTURE`. The output is an `.npy` array of shape (ROI, pre, post): per group by default, per cell with `--per-cell`. Add `--inhibitory Delta7` for the signed matrices the model expects, and `--groups-out groups.csv` to write the group order in the format `cx.model.Model` reads.

## Recipes

Everything below runs from `code/` and uses the fly projectome. `extrapolate-hybrid.sh` builds both hybrids into `results/data/connectome/`.

```bash
FLY="--cells ../data/connectome/fly-cells-grouped.csv --rois PB EB --closed-eb --inhibitory Delta7"

# Fly kernels, bee scales
python extrapolate.py ../results/fly-projectome.json ../results/fly-structure.json \
    --scales-from ../results/bee-structure.json $FLY -o hybrid-fly-bee-scales-mean-conn.npy

# Bee kernels, fly scales
python extrapolate.py ../results/fly-projectome.json ../results/bee-structure.json \
    --scales-from ../results/fly-structure.json $FLY -o hybrid-fly-bee-kernels-mean-conn.npy

# Bee kernels and scales on fly anatomy
python extrapolate.py ../results/fly-projectome.json ../results/bee-structure.json $FLY -o bee-structure-on-fly.npy
```

Match the anatomy options to the projectome, not to the structure:

- **`--cells`**: a cell table for the projectome's species. It sets the group order and cell counts, which are needed to remove self-connections in single-cell groups and for `--per-cell`.
- **`--closed-eb` / `--open-eb`**: whether the projectome's EB columns form a ring.
- **`--rois`**: the ROIs to keep, in output order. ROIs without kernels, such as the fly's NO, are skipped with a warning.

## The Delta7 scale correction

A connection is computed as

    W[pre, post] = scale[pre type, post type] × Σ_columns min(output_pre(c), input_post(c))

Columnar kernels have their centre fixed at 1, so their scales mean the same thing in every fit. The Delta7 input kernel in the PB is not fixed that way, and both fits made it tiny: its peak is 0.00028 in the bee and 0.00074 in the fly. That is far below the output kernels it meets, so `min(output, input)` is the input kernel almost everywhere. Connections into Delta7 are therefore close to scale × Delta7 input kernel, and the data only pin down the product scale × peak, not either factor alone. This is why the scales into Delta7 run to the tens of thousands.

If you copy scales between fits unchanged, the product changes. For example, bee scales with the fly kernel make connections into Delta7 2.6× stronger than in the bee.

`--scales-from` corrects this. Each scale into a post type is multiplied by

    (input-kernel peak in the scales file) / (input-kernel peak in the kernels file)

which keeps the scales file's scale × peak (`Structure.with_scales_from` in `cx/extrapolation.py`). For columnar kernels both peaks are 1, so their scales are copied unchanged. The CLI prints every factor it applies:

    note: scales into Delta7 in PB multiplied by 0.3804 (ratio of input-kernel peaks, bee-structure.json / fly-structure.json)

The correction is exact where the Delta7 input kernel is below the presynaptic output kernel in every column. It is approximate at the edges of an output kernel that dip below the Delta7 input: the fly's EPG output kernel goes down to 3e-7.

Normalizing kernels to their peak does not remove the ambiguity, whether during the fit or afterwards:

- **After the fit:** rescaling one kernel cannot be absorbed into the scale, because `min(a, c·b) ≠ c·min(a, b)`. The structure files from the original notebook export were normalized this way, and `extrapolate.py` refuses them unless you pass `--allow-normalized`.
- **During the fit:** the optimizer gets around it. It puts the peak at offset 0, which only affects Delta7→Delta7 connections, and keeps the rest of the kernel tiny. Those fits were also worse, especially for Delta7 inputs against the fly ground truth.

## Caveats

- **Unconstrained scales.** A scale for a type pair whose kernels barely overlap in the fitted species is hardly constrained by that fit, and can take any value. Paired with kernels that do overlap, it applies in full. Example: the fly EB PEG→PEG scale is 3,701. With the fly's kernels this gives 72 synapses in total; with the bee's kernels it gives 9,850. Before trusting a hybrid, compare its totals per type pair with both source species.
- **Column layouts.** Kernels are defined in column offsets. Where species divide an ROI into different numbers of columns, the same offset covers a different anatomical span. Kernels narrower than the projectome's column range are padded with zeros.
- **Missing pieces.** A cell type with projections but no kernel in an ROI gets no connections there, and a missing scale counts as 0. Both are reported as warnings. Read them.

## Checks

These checks should hold for every hybrid:

1. A structure combined with itself reproduces the unmixed extrapolation. For example, `--scales-from ../results/fly-structure.json` with the fly structure gives `fly-mean-conn.npy`.
2. With the same kernels, swapping scales gives each entry × (new scale × new peak) / (old scale × old peak).
3. `extrapolate-bee.sh` and `extrapolate-fly.sh` reproduce the fit scripts' own matrices from the saved projectome and structure files.
