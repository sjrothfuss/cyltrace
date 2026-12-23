<p align="center">
  <img src="docs/logo/harold_logo.svg" alt="A purple crayon labelled Harold, drawing a line" width="600">
</p>

# Harold's cyltrace (beta)

Harold uses cylinder correlation and tracing to create filamentous objects out of your tomograms or segmentations.
It writes the filaments as MRC and STAR files, so you can use them without Amira.

🚧 This project is under active development and may not be stable. 🚧

## What Harold can do

### Use 1: Join segmentation fragments into filaments

<img width="3225" height="1429" alt="20261208-harold_vs_easymode_p51-ltp_28" src="https://github.com/user-attachments/assets/dc1698e1-c014-402e-ba57-7bd07dff6bf3" />

*An [easymode](https://mgflast.github.io/easymode/) actin segmentation breaks this filament into three fragments.
Harold traces the segmentation and bridges the gaps, returning a single 250 nm filament.*

```bash
cyltrace run actin_segmentation.mrc \
    --contrast bright \
    --wedge none \
    --length 50 \
    --outer-radius 4 \
    --mask-radius 7 \
    --min-std 0.1 \
    --min-seed 106 \
    --min-continuation 90 \
    --cone-length 60 \
    --direction-coefficient 0.2 \
    --min-distance 8 \
    --min-length 70
```

<details>
<summary>What the options do</summary>

| Option | Why |
| --- | --- |
| `--wedge none` | no missing wedge in a segmentation |
| `--length 50`, `--outer-radius 4` | template used for searching (nm) |
| `--mask-radius 7` | the template is scored against a background shell out to this radius, which avoids picking all high-contrast objects |
| `--min-std 0.1` | skip black regions, will be automatic in a subsequent version |
| `--min-seed 106`, `--min-continuation 90` | seed and continuation scores are set per tomogram if the defaults don't render ideal results |
| `--min-distance 8` | no filaments within this distance (nm) of another |
| `--min-length 70` | filaments at least this long (nm) |

</details>

### Use 2: Trace directly in a tomogram

https://github.com/user-attachments/assets/9a9cd456-2007-45e2-b9c0-d890be63198a

*Harold traces the eight microtubules of this axon directly from a raw tomogram binned to 25 Å per voxel.
A membrane segmentation is passed as `--mask`, which stops Harold from tracing membranes.
Tracing this 450 × 540 × 100 voxel volume takes 30 s on one RTX 2080 Ti.*

```bash
cyltrace run tomo_crop.mrc \
    --contrast dark \
    --species microtubule \
    --min-seed 70 \
    --min-continuation 55 \
    --estimate-from tomo.rec \
    --mask membrane_mask.mrc
```

<details>
<summary>What the options do</summary>

| Option | Why |
| --- | --- |
| `--species microtubule` | supplies MT dimensions automatically |
| `--estimate-from tomo.rec` | if you crop your tomo, supplying the full tomo for missing wedge estimation can help |
| `--mask membrane_mask.mrc` | any regions you want excluded from tracing |

</details>

## Install

```bash
conda create -n haroldcyltrace python=3.12 pip
conda activate haroldcyltrace
python -m pip install "git+https://github.com/sjrothfuss/cyltrace.git"
```

If you can't reach your GPUs after installing, you may need to install the torch CUDA build that matches your local drivers separately. `nvidia-smi` shows your driver version; NVIDIA's [CUDA release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) list the minimum driver for each CUDA version, and PyTorch's [install selector](https://pytorch.org/get-started/locally/) gives the command for each build. Driver 550 on cu126 works for me:

```bash
python -m pip install --force-reinstall --no-deps torch --index-url https://download.pytorch.org/whl/cu126
```

## Citing

If you use Harold in your research, please cite this repository and the papers that produced its algorithm: Rigort et al. *J Struct Biol.* 2012[^rigort] and Weber et al. *J Struct Biol.* 2012.[^weber]

## Detailed Usage

```bash
cyltrace run tomo.mrc --contrast dark --species microtubule
```

correlates the tomogram with a cylinder template, then traces the result.
It writes four files next to the input:

| File | Contents |
| --- | --- |
| `tomo_CorrelationLines.star` | the traced filaments: one row per point, numbered by filament |
| `tomo_CorrelationLines.mrc` | the same filaments as an instance mask (label *n* = filament *n*) |
| `tomo_CorrelationField.mrc` | the cylinder correlation at every voxel |
| `tomo_OrientationField.mrc` | the best cylinder orientation at every voxel |

- `--species actin|microtubule` sets template and tracing parameters that are typical for that molecule; any option given explicitly overrides the preset.
- `--min-seed` and `--min-continuation` decide what gets traced. They default to 80 % and 70 % of the correlation maximum.
- All lengths are in nm. The pixel size comes from the input's header; if it is missing or wrong, give it with `--angpix` (Å), and the outputs are written with it.
- Use `--wedge none` for segmentations; for tomograms, Harold measures the missing wedge itself or you can give `--tilt-angles` or `--tilt-range`.
- `--amira` also writes the fields and the filament spatial graph as Amira `.am` files. These are smaller than `.mrc`s but are not widely supported.
- `cyltrace correlate` and `cyltrace trace` run the two steps separately; `cyltrace wedge` only measures the missing wedge.

`cyltrace <command> --help` lists every option, and [docs/usage.md](docs/usage.md) explains them, the presets and the Python API.
Both steps reproduce Amira on reference tomograms and segmentations; [docs/algorithm_notes.md](docs/algorithm_notes.md) records what is verified and what is still open.

## History

The algorithm reimplemented here was first published in 2012 by Rigort et al.,[^rigort] who used it to segment actin.
Later that same year, Weber et al.[^weber] adapted it to trace microtubules and improved its missing-wedge compensation.
Subsequently, it was shipped in Amira's XFiber extension as the `Cylinder Correlation` and `Trace Correlation Lines` modules.

Initially, Harold was built as a pixel-perfect recreation of Amira's outputs.
Once that was achieved, we made a few changes to improve speed and missing-wedge modeling such that it now matches Amira to within 1–3 voxels and is likely more accurate.

## Support

If you have any [issues](https://github.com/sjrothfuss/cyltrace/issues) or questions, please reach out. I would love nothing more than to hear that you tried Harold.

SJ Rothfuss spencer.j.rothfuss [at] vanderbilt.edu

*S.D.G.*

[^rigort]: Rigort et al. (2012), *J Struct Biol.* 177:135–144. https://www.sciencedirect.com/science/article/pii/S1047847711002516
[^weber]: Weber et al. (2012), *J Struct Biol.* 178:129–138. https://www.sciencedirect.com/science/article/pii/S1047847711003509
