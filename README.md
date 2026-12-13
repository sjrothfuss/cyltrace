<p align="center">
  <img src="docs/logo/harold_logo.svg" alt="A purple crayon labelled Harold, drawing a line" width="600">
</p>

# Harold's cyltrace (beta)

Harold uses cylinder correlation and tracing to create filamentous objects out of your tomograms or segmentations.
It writes the filaments as MRC and STAR files, so you can use them without Amira.

🚧 This project is under active development and may not be stable. 🚧

## What Harold can do

### Join segmentation fragments into filaments

<img width="3225" height="1429" alt="20261208-harold_vs_easymode_p51-ltp_28" src="https://github.com/user-attachments/assets/dc1698e1-c014-402e-ba57-7bd07dff6bf3" />

*An [easymode](https://mgflast.github.io/easymode/) actin segmentation (top, cyan) breaks this filament into three fragments.
Harold traces the segmentation and bridges the gaps, returning a single 258 nm filament (bottom, orange).*

```bash
cyltrace run actin_segmentation.mrc \
    --wedge none \
    --length 500 \
    --outer-radius 40 \
    --mask-radius 70 \
    --threshold 0.1 \
    --min-seed 106 \
    --min-continuation 90 \
    --cone-length 600 \
    --direction-coefficient 0.2 \
    --min-distance 80 \
    --min-length 700
```

### Trace microtubules directly in a tomogram

<img width="700" alt="A raw tomogram slice of an axon with a membrane mask in cyan and the microtubules Harold traced drawn as purple tubes through it" src="docs/figures/microtubules_p12.jpg" />

*Harold traces the eight microtubules of this axon (purple, drawn as tubes through the slice) directly from a raw tomogram.
A membrane segmentation (cyan) is given as an exclusion mask, which stops Harold from tracing between closely apposed membranes.
This 448 × 543 × 108 voxel volume (25 Å per voxel) takes 32 s on one RTX 2080 Ti, or under 20 s on four.*

[Watch a slice sweep of this trace](docs/figures/microtubules_p12_sweep.mp4) (32 MB).

```bash
cyltrace run tomo_crop.mrc \
    --mrc-bytes signed \
    --contrast dark \
    --species microtubule \
    --min-seed 70 \
    --min-continuation 55 \
    --estimate-from tomo.rec \
    --mask membrane_mask.mrc
```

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

## Citing

If you use Harold in your research, please cite this repository and the papers that produce its algorithm: Rigort et al. *J Struct Biol.* 2012[^rigort] and Weber et al. *J Struct Biol.* 2012.[^weber]

## Usage

```bash
cyltrace run tomo.mrc --contrast dark --species microtubule
```

correlates the tomogram with a cylinder template, then traces the result.
It writes four files next to the input:

| File | Contents |
| --- | --- |
| `tomo.CorrelationLines.star` | the traced filaments: one row per point, numbered by filament |
| `tomo.CorrelationLines.mrc` | the same filaments as an instance mask (label *n* = filament *n*) |
| `tomo.CorrelationField.mrc` | the cylinder correlation at every voxel |
| `tomo.OrientationField.mrc` | the best cylinder orientation at every voxel |

- `--species actin|microtubule` sets the template and tracing parameters; any option given explicitly overrides the preset.
- `--min-seed` and `--min-continuation` decide what gets traced. They default to 80 % and 70 % of the correlation maximum, which rarely suits real data: set them.
- Lengths are in the input's voxel-size unit (Å for MRC).
- Use `--wedge none` for segmentations; for tomograms, Harold measures the missing wedge itself unless you give `--tilt-angles` or `--tilt-range`.
- `--amira` also writes the fields and the filaments (as a spatial graph) as Amira `.am` files.
- `cyltrace correlate` and `cyltrace trace` run the two steps separately; `cyltrace wedge` only measures the missing wedge.

`cyltrace <command> --help` lists every option, and [docs/usage.md](docs/usage.md) explains them, the presets and the Python API.
Both steps reproduce Amira on reference tomograms and segmentations; [docs/algorithm_notes.md](docs/algorithm_notes.md) records what is verified and what is still open.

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
