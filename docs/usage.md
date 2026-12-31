# Using Harold

Full reference for the `cyltrace` commands and the Python API. For the short
version, see the [README](../README.md).

## `cyltrace run`

```bash
cyltrace run tomo.mrc --contrast dark --species microtubule
```

correlates the tomogram, then traces the result, writing
`tomo_CorrelationField.mrc`, `tomo_OrientationField.mrc`,
`tomo_CorrelationLines.mrc` and `tomo_CorrelationLines.star` next to the
input. `run` accepts every `correlate` and `trace` option below;
`cyltrace <command> --help` lists them all.

Defaults shared by the commands:

- Lengths (template, cone, distances) are in nm on every command, converted
  to voxels with the input's pixel size: the MRC header's (Å), or the unit
  stated in an `.am` file. `--angpix Å` replaces it when it is missing or wrong
  (the Amira microtubule tutorial data, for example, says 117.8 Å for 11.78 Å),
  and the outputs are written with the corrected value, so later commands on
  them need no override. Without `--angpix`, a header with no pixel size, an
  `.am` file with an unknown unit or anisotropic voxels is an error; a pixel
  size of exactly 1 and lengths under a voxel or longer than the volume give
  warnings. The log shows the pixel size used and where it came from.
- `--species actin|microtubule` fills in the template and tracing parameters
  below (nm). Options given explicitly override the preset. Without `--species`,
  `--length`, `--outer-radius`, `--mask-radius` (correlate) and
  `--cone-length` (trace) are required.

  | Preset (nm) | length | outer r | inner r | mask r | cone | angle | min step | min distance | min length |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | `actin` | 42 | 4 | 0 | 8 | 100 | 37° | 0.1 | 10 | 70 |
  | `microtubule` | 150 | 14 | 8.6 | 19 | 150 | 20° | 0.1 | 25 | 360 |

- `--device`: comma-separated GPU indices (`0,1`) or `-1` for the CPU;
  default all GPUs, or the CPU if there are none. `trace` and `wedge` use the
  first.
- `--wedge`: `estimate` unless `--tilt-angles` (→ `slices`) or `--tilt-range`
  (→ `solid`) is given. Use `--wedge none` for inputs without a missing wedge,
  e.g. segmentations.
- `--min-seed` / `--min-continuation`: 80 % / 70 % of the correlation field's
  maximum, with a note that this may not suit your data.
- Outputs: every command writes `<prefix>_<Type>.<ext>`, e.g.
  `tomo_CorrelationField.mrc`. `-o PREFIX` defaults to the input's path
  without its extension (`correlate`, `run`) or the correlation file's path
  without `_CorrelationField.<ext>` (`trace`).
- `--amira` also writes each output as an Amira `.am` file (the fields as
  AmiraMesh lattices, the lines as a spatial graph), e.g. to compare with
  Amira.

## Missing wedge: `cyltrace wedge`

```bash
cyltrace wedge tomo_bin2.rec -o tomo_est.tlt
```

measures the tilt axis, its elevation (IMOD `XAXISTILT`), the tilt range and,
when the tilt planes are resolved, every tilt angle (to ~0.05° on IMOD
reconstructions); writes them as a `.tlt` and prints the matching `correlate`
options. Single-axis tilt series (x or y) are assumed. Run it on the full,
unfiltered reconstruction (denoising removes what it measures); `correlate`
does the same by default, optionally on another tomogram
(`--estimate-from RAW.rec`).

## Step 1: `cyltrace correlate`

```bash
cyltrace correlate tomo.rec \
    --length 150 --outer-radius 14 --inner-radius 8.6 --mask-radius 19 \
    --contrast dark --tilt-angles tomo_fid.tlt --tilt-axis y
```

writes `tomo_CorrelationField.mrc` (byte scale, 255 × CC, stored as 16-bit
because MRC has no unsigned byte) and
`tomo_OrientationField.mrc` (Amira orientation codes, 16-bit). Lengths are
in nm. The template must fit the volume: an outer or mask cylinder diameter
wider than the smallest axis (often z), or a template box (about
2·√((length/2)² + mask radius²) voxels, needed in any orientation) larger than
it, is an error. Main options:

- `--contrast bright|dark` (default bright on dark, as in segmentations; raw
  tomograms are usually dark); `--inner-radius` 0 gives a solid cylinder.
- `--help` lists rarely needed options under *advanced*.
- `--wedge none|solid|slices|estimate`: no correction; Amira's solid wedge
  (`--tilt-range MIN MAX` or `--tilt-angles`); one Fourier plane per tilt
  (`--tilt-angles`: IMOD `.tlt` preferred, as it includes the alignment angle
  offset and omits excluded views; SerialEM `.mdoc`; or `cyltrace wedge`
  output); or measured from the tomogram (`--estimate-from RAW.rec` for
  denoised or cropped inputs; cannot be combined with the tilt options).
  `--tilt-axis y|x|xy` (default y; `xy` = dual-axis), `--axis-elevation DEG`.
- `--angular-sampling DEG` (default 5) and `--min-angle-to-z DEG` (skip axes
  near z: faster, and such filaments are mostly lost in the missing wedge).
- `--mask MASK.mrc`: binary exclusion mask (e.g. 0/1), same shape as the
  input; CC is 0 where it is set (above the middle of its value range;
  nonzero for byte masks, whose sign does not matter).
  Binarize label maps first. Fully masked regions are skipped; other voxels
  get the same CC as without a mask.
- Empty regions are handled automatically: CC is 0 where the input's standard
  deviation under the mask cylinder is below 1 % of the whole volume's.
- Byte (mode 0) MRCs are read as signed or unsigned the way IMOD reads them:
  IMOD's header flag if present (IMOD 4.8.24 and later writes signed bytes),
  otherwise signed only if the header minimum is negative. The log says which
  reading was used and why, with a warning when the header gives no clue.
- `--downsample-to Å`: pixel size to correlate at, for speed. With `--species
  microtubule` it is 25 by default (skipped if the input's pixel size is above
  20 Å); otherwise it is off, and 0 turns it off. The correlation and
  orientation fields have the coarser pixel size, but the traced lines are
  written on the input's grid, so they overlay it directly. The missing wedge
  is estimated before downsampling. A `--mask` covers every coarse voxel it
  touches. Never upsamples.
- Large volumes are tiled to fit GPU memory (`--tile-size` to override);
  results do not depend on tiling.

## Step 2: `cyltrace trace`

Input: fields from `cyltrace correlate` (`.mrc`, or `.am` from `--amira`), or
Amira's Cylinder Correlation output saved as uncompressed AmiraMesh.

```bash
cyltrace trace \
    --correlation tomo_CorrelationField.mrc \
    --orientation tomo_OrientationField.mrc \
    --species microtubule --min-seed 180 --min-continuation 140
```

writes the lines as `tomo_CorrelationLines.star` and
`tomo_CorrelationLines.mrc` (below). The
options follow Amira's *Trace Correlation Lines* ports: `--min-seed`,
`--min-continuation` (on the field's scale: 255 × CC),
`--cone-length`, `--cone-angle` (full angle, default 37°), `--min-step`
(a fraction of the cone length, default 0.1; Amira's port is a percentage),
`--direction-coefficient` (default 0.3), `--min-distance` and `--min-length`.
Lengths are in nm (`--angpix` as for `correlate`; Amira exports state their
unit, so check it is right). Without `--species`, `--min-distance` defaults to 0,
which re-traces each filament from many seeds: set it.

`<prefix>_CorrelationLines.star` is a RELION-style STAR file with one row per
line point, each line's points in order: `rlnHelicalTubeID` (the line's
number, from 1 in the order traced), `rlnCoordinateX/Y/Z` (voxels of the
tomogram, from 0; fractional if it was downsampled for the correlation), `rlnHelicalTrackLengthAngst` (distance along the
line from its first point, Å) and `cylContinuationQuality`. The optics block
holds the voxel size (`rlnImagePixelSize`, Å).

`<prefix>_CorrelationLines.mrc` holds the same centerlines as an
instance-label volume, like Amira's *Convert Geometry to Label*: uint16, on
the tomogram's grid (voxel size and origin in Å), one-voxel
26-connected lines, label n = line n of the STAR file (edge n − 1 of the
`--amira` spatial graph), 0 = background. Where lines cross, the line traced
first keeps the voxel. With more than 65 535 lines the STAR file is still
written, but the mask is not, and the command ends with an error.

If the fields were downsampled, `correlate` records the tomogram's grid in
their headers (MRC and `.am`) and `trace` writes the lines on it. Fields without
that record (e.g. rewritten by another program) give lines on the fields' own
grid: the header origins still place the mask and the Amira graph correctly, but
the STAR coordinates are then in the fields' coarser voxels.

## Python

```python
from cyltrace.correlate import CylinderTemplate, cylinder_correlation
from cyltrace.trace import TraceParameters, lines_to_label_volume, trace_lines

# volume: (z, y, x) array; lengths in the unit of voxel_size (here Å;
# the command line converts its nm options the same way)
template = CylinderTemplate(length=1500, outer_radius=140, inner_radius=86,
                            mask_radius=190, contrast="dark")
result = cylinder_correlation(volume, template, voxel_size=13.2,
                              devices=["cuda:0", "cuda:1"])
params = TraceParameters(min_seed_correlation=0.7,  # CC in [-1, 1]
                         min_continuation_quality=0.55,
                         search_cone_length=1500, search_cone_angle=20,
                         min_distance=250, min_length=3600)
lines = trace_lines(result.correlation, result.orientation_index,
                    result.orientations.axes, params, voxel_size=13.2,
                    device="cuda:0")
labels = lines_to_label_volume(lines, result.correlation.shape)
```

`cyltrace.io.star.write_lines_star` and `cyltrace.io.mrc.write_mrc`
write the files the commands produce.

To trace Amira's fields instead, read them with
`cyltrace.io.amira.read_lattice` and pass
`cyltrace.correlate.orientation_code_table()` as the directions.
