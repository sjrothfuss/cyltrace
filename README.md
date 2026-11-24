# cyltrace

GPU-accelerated reimplementation of the cylinder-correlation + filament-tracing
method of Rigort et al. (2012, *J. Struct. Biol.* 177:135–144) and Weber et al.
(2012, *J. Struct. Biol.* 178:129–138), as shipped in Amira's
`Cylinder Correlation` and `Trace Correlation Lines` modules.

`cyltrace` is a working name.

**Status:** both steps reproduce Amira on reference data — cylinder
correlation (`cyltrace correlate`) and line tracing (`cyltrace trace`) — and
run headless on multiple GPUs, separately or together (`cyltrace run`, with
`--species` presets). Beyond Amira: a slice-wise missing wedge from the actual
tilt angles, the missing wedge (tilt axis, its elevation, every tilt angle)
measured from the tomogram's power spectrum, an optional restricted
orientation search, an exclusion mask, and a centerline label volume. See
[docs/algorithm_notes.md](docs/algorithm_notes.md) for what is verified and
what is still open.

## Install

```bash
conda create -n cyltrace python=3.12 pip
# Pick the torch CUDA build that matches your driver (driver 550 -> cu126 works)
/path/to/envs/cyltrace/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
/path/to/envs/cyltrace/bin/python -m pip install -e ".[dev]"
```

## Quick start: correlate and trace in one command

```bash
cyltrace run tomo.mrc --contrast dark --species microtubule
```

runs `correlate` and then `trace` on its output, writing
`tomo.CorrelationField.am`, `tomo.OrientationField.am` and
`tomo.CorrelationLines.am` next to the input. `run` takes every `correlate`
and `trace` option below. Defaults shared by the commands:

- `--species actin|microtubule`: preset template and tracing parameters
  (`cyltrace.presets`, in nm, converted to the input's units). Any preset
  value given explicitly (e.g. `--min-length 500`) overrides it. Without
  `--species`, `--length`, `--outer-radius`, `--mask-radius` and
  `--cone-length` are required.

  | Preset (nm) | length | outer r | inner r | mask r | cone | angle | min step | min distance | min length |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | `actin` | 42 | 4 | 0 | 8 | 100 | 37° | 0.1 | 10 | 70 |
  | `microtubule` | 150 | 14 | 8.6 | 19 | 150 | 20° | 0.1 | 25 | 360 |

- `--device`: comma-separated GPU indices (`0,1`), or `-1` for the CPU.
  Default: all GPUs, or the CPU if there are none. Tracing uses the first.
- `-o`: default is the input's path without its extension.
- `--wedge`: default `estimate`, or `slices` / `solid` when `--tilt-angles` /
  `--tilt-range` is given. Pass `--wedge none` for inputs without a missing
  wedge (e.g. segmentations).
- `--min-seed` / `--min-continuation`: default 80 % / 70 % of the
  correlation field's maximum, with a note that this may not suit your data.

## Missing wedge from the tomogram (headless)

```bash
cyltrace wedge tomo_bin2.rec --mrc-bytes signed --device 0 -o tomo_est.tlt
```

measures the tilt axis, its elevation (IMOD `XAXISTILT`), the tilt range and,
when the tilt planes are resolved, every tilt angle (to ~0.05° on IMOD
reconstructions), writes them as a `.tlt` and prints the matching `correlate`
options. Single-axis tilt series (x or y) are assumed. Run it on the full,
unfiltered reconstruction (denoising removes what it measures), then correlate
any crop or filtered version of that tomogram — or let `correlate` do both
with `--wedge estimate` (below).

## Cylinder correlation (headless)

```bash
cyltrace correlate tomo.rec -o tomo --mrc-bytes signed \
    --length 1500 --outer-radius 140 --inner-radius 86 --mask-radius 190 \
    --contrast dark \
    --tilt-angles tomo_fid.tlt --tilt-axis y \
    --device 0,1,2,3
```

writes `tomo.CorrelationField.am` (byte, 255 × CC; `--float` for raw CC) and
`tomo.OrientationField.am` (Amira orientation codes). Lengths are in the unit
of the input's voxel size (Angstrom for MRC). Options:

- `--wedge none|solid|slices` (default: see the quick start): no correction,
  Amira's solid wedge
  (`--tilt-range MIN MAX` or `--tilt-angles`), or one Fourier plane per tilt
  (`--tilt-angles`: IMOD `.tlt` preferred — it includes the alignment angle
  offset and omits excluded views — SerialEM `.mdoc`, or the output of
  `cyltrace wedge`).
- `--wedge estimate [--estimate-from RAW.rec]`: measure the wedge first, as
  `cyltrace wedge` does, on the input or on `RAW.rec` (use the unfiltered
  reconstruction when the input is denoised), then correlate with it. Cannot
  be combined with `--tilt-angles`, `--tilt-range`, `--tilt-axis` or
  `--axis-elevation`.
- `--tilt-axis y|x|xy` (`xy` = dual-axis) and `--axis-elevation DEG`.
- `--min-angle-to-z DEG`: skip cylinder axes within DEG of z (faster; such
  filaments are mostly lost in the missing wedge anyway).
- `--mask MASK.mrc`: binary exclusion mask (e.g. 0/1), same shape as the
  input. CC is 0 where the mask is set (above the middle of its value range).
  Label maps with several values (e.g. one per membrane species) are not
  supported: binarize them first.
  Entirely masked tiles are skipped and the computation is cropped to the
  unmasked region where that is cheaper; unmasked voxels get the same CC as
  without the mask. A byte mask with values other than 0/1 needs
  `--mrc-bytes`.
- `--mrc-bytes signed|unsigned`: required for byte (mode 0) MRCs.
- Large volumes are tiled automatically to fit GPU memory (`--tile-size` to
  override); results do not depend on tiling.

## Trace lines (headless)

Input: the fields from `cyltrace correlate`, or Amira's Cylinder Correlation
output saved as uncompressed AmiraMesh.

```bash
cyltrace trace \
    --correlation tomo.CorrelationField.am \
    --orientation tomo.OrientationField.am \
    -o tomo.CorrelationLines.am \
    --min-seed 70 --min-continuation 55 \
    --cone-length 150 --cone-angle 20 --min-step 0.1 \
    --direction-coefficient 0.3 --min-distance 25 --min-length 360 \
    --device 0
```

Options map one-to-one onto Amira's *Trace Correlation Lines* ports; lengths
are in the input files' units (nm in this example of Amira-exported fields;
Å for fields written by `cyltrace correlate` from an MRC). With `--species`,
`trace --correlation tomo.CorrelationField.am --orientation
tomo.OrientationField.am --species microtubule` is enough. The output opens in
Amira as a spatial graph.

`--label-volume tomo.labels.mrc` also writes the centerlines as an
instance-label volume (uint16 MRC, the correlation field's grid, voxel size
and origin in Å), like Amira's *Convert Geometry to Label*: one-voxel,
26-connected lines, label n = the n-th traced line (edge n − 1 of the spatial
graph), 0 = background. Where lines cross, the line traced first keeps the
voxel. More than 65 535 lines is an error.

From Python:

```python
from cyltrace.io.amira import read_lattice, orientation_code_table
from cyltrace.trace import TraceParameters, trace_lines

corr = read_lattice("tomo.CorrelationField.am")
orient = read_lattice("tomo.OrientationField.am")
params = TraceParameters(min_seed_correlation=70, min_continuation_quality=55,
                         search_cone_length=150, search_cone_angle=20,
                         min_distance=25, min_length=360)
lines = trace_lines(corr.data, orient.data, orientation_code_table(), params,
                    voxel_size=float(corr.voxel_size[0]), device="cuda:0")
labels = lines_to_label_volume(lines, corr.data.shape)  # from cyltrace.trace
```

## Test

```bash
/path/to/envs/cyltrace/bin/python -m pytest
```

Tests against Amira reference outputs run when `data/amira_reference/` is
present (see [data/README.md](data/README.md)) and are skipped otherwise.

## License

MIT — see [LICENSE](LICENSE).
