<p align="center">
  <img src="docs/logo/harold_logo.svg" alt="A purple crayon labelled Harold, drawing a line" width="600">
</p>

# Harold's cyltrace (beta)

Harold uses cylinder correlation and tracing to create filamentous objects out of your tomograms or segmentations.

<img width="3225" height="1429" alt="20261208-harold_vs_easymode_p51-ltp_28" src="https://github.com/user-attachments/assets/dc1698e1-c014-402e-ba57-7bd07dff6bf3" />

*Example of Harold connecting fragments in an [easymode](https://mgflast.github.io/easymode/) actin segmentation to make a single 250nm filament.*

🚧 This project is under active development and may not be stable. 🚧

**Status and features:** both steps (`correlate` and `trace`) reproduce Amira on reference tomograms and segmentations and run headless on multiple GPUs.
Beyond Amira: a slice-wise missing wedge from the actual tilt angles, the missing wedge measured from the tomogram's power spectrum, a restricted orientation search, an exclusion mask option, microtubule/actin species presets and a centerline label volume. 
See [docs/algorithm_notes.md](docs/algorithm_notes.md) for what is verified and what is still open.

## Citing

If you use Harold in your research, please cite this repository and the papers that produce its algorithm: Rigort et al. *J Struct Biol.* 2012[^rigort] and Weber et al. *J Struct Biol.* 2012.[^weber]

## Install

```bash
conda create -n haroldcyltrace python=3.12 pip
conda activate haroldcyltrace
python -m pip install "git+https://github.com/sjrothfuss/cyltrace.git"
```

If you can't access GPUs after installing, you may need to install the torch CUDA build that matches your local drivers separately. Driver 550 on cu126 works for me. `nvidia-smi` shows your driver version; NVIDIA's [CUDA release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) list the minimum driver for each CUDA version (a driver runs any build of its CUDA major version, e.g. 550 runs cu126), and PyTorch's [install selector](https://pytorch.org/get-started/locally/) gives the command for each build.

```bash
python -m pip install --force-reinstall --no-deps torch --index-url https://download.pytorch.org/whl/cu126
```

## Quick start

```bash
cyltrace run tomo.mrc --contrast dark --species microtubule
```

correlates the tomogram, then traces the result, writing
`tomo.CorrelationField.am`, `tomo.OrientationField.am` and
`tomo.CorrelationLines.am` next to the input. `run` accepts every `correlate`
and `trace` option below; `cyltrace <command> --help` lists them all.

Defaults shared by the commands:

- `--species actin|microtubule` fills in the template and tracing parameters
  below (nm, converted to the input's units, which must then be known: Å for
  MRC). Options given explicitly override the preset. Without `--species`,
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
- Outputs: `correlate` / `run` write `<prefix>.*` with `-o PREFIX` defaulting
  to the input's path without its extension; `trace -o` defaults to the
  correlation file's prefix + `.CorrelationLines.am`.

## Missing wedge: `cyltrace wedge`

```bash
cyltrace wedge tomo_bin2.rec --mrc-bytes signed -o tomo_est.tlt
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
cyltrace correlate tomo.rec --mrc-bytes signed \
    --length 1500 --outer-radius 140 --inner-radius 86 --mask-radius 190 \
    --contrast dark --tilt-angles tomo_fid.tlt --tilt-axis y
```

writes `tomo.CorrelationField.am` (byte scale, 255 × CC; `--float` for CC in
[-1, 1]) and `tomo.OrientationField.am` (Amira orientation codes). Lengths are
in the input's voxel-size unit (Å for MRC). Main options:

- `--contrast bright|dark` (default bright on dark; raw tomograms are
  usually dark); `--inner-radius` 0 gives a solid cylinder.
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
  input; CC is 0 where it is set (above the middle of its value range).
  Binarize label maps first. Fully masked regions are skipped; other voxels
  get the same CC as without a mask.
- `--threshold`: CC = 0 where the local standard deviation is below it
  (default 1e-5).
- `--mrc-bytes signed|unsigned`: required for byte (mode 0) MRCs and byte
  masks other than 0/1.
- Large volumes are tiled to fit GPU memory (`--tile-size` to override);
  results do not depend on tiling.

## Step 2: `cyltrace trace`

Input: fields from `cyltrace correlate`, or Amira's Cylinder Correlation output
saved as uncompressed AmiraMesh.

```bash
cyltrace trace \
    --correlation tomo.CorrelationField.am \
    --orientation tomo.OrientationField.am \
    --species microtubule --min-seed 180 --min-continuation 140 \
    --label-volume tomo.labels.mrc
```

writes the lines as an Amira spatial graph (`tomo.CorrelationLines.am`). The
options follow Amira's *Trace Correlation Lines* ports: `--min-seed`,
`--min-continuation` (on the field's scale: 255 × CC unless `--float`),
`--cone-length`, `--cone-angle` (full angle, default 37°), `--min-step`
(a fraction of the cone length, default 0.1; Amira's port is a percentage),
`--direction-coefficient` (default 0.3), `--min-distance` and `--min-length`.
Lengths are in the fields' units (Å from `cyltrace correlate` on an MRC; often
nm for Amira exports). Without `--species`, `--min-distance` defaults to 0,
which re-traces each filament from many seeds: set it.

`--label-volume FILE.mrc` also writes the centerlines as an instance-label
volume, like Amira's *Convert Geometry to Label*: uint16, on the correlation
field's grid (voxel size and origin in Å), one-voxel 26-connected lines, label
n = the n-th traced line (edge n − 1 of the spatial graph), 0 = background.
Where lines cross, the line traced first keeps the voxel. More than 65 535
lines is an error.

## Python

```python
from cyltrace.correlate import CylinderTemplate, cylinder_correlation
from cyltrace.trace import TraceParameters, lines_to_label_volume, trace_lines

# volume: (z, y, x) array; lengths in the unit of voxel_size (here Å)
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

To trace Amira's fields instead, read them with
`cyltrace.io.amira.read_lattice` and pass `orientation_code_table()` as the
directions.

## History

The algorithm reimplemented here was first published in 2012 by Rigort et al.,[^rigort] who used it to segment actin. 
Later that same year, Weber et al.[^weber] adapted it to trace microtubules and added missing-wedge compensation.
Subsequently, it was shipped in Amira's XFiber extension as the `Cylinder Correlation` and `Trace Correlation Lines` modules. 

Initially, Harold was built as a pixel-perfect recreation of Amira's outputs. 
Once that was achieved, we made a few changes to improve speed and missing-wedge modeling such that it now matches Amira to within 1-3 voxels and is likely more accurate.

## Support

If you have any [issues](https://github.com/sjrothfuss/cyltrace/issues) or questions, please reach out. I would love nothing more than to hear that you tried Harold.

SJ Rothfuss spencer.j.rothfuss [at] vanderbilt.edu 

*S.D.G.*

[^rigort]: Rigort et al. (2012), *J. Struct. Biol.* 177:135–144. https://www.sciencedirect.com/science/article/pii/S1047847711002516
[^weber]: Weber et al. (2012), *J. Struct. Biol.* 178:129–138. https://www.sciencedirect.com/science/article/pii/S1047847711003509
