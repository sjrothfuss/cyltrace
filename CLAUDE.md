# CLAUDE.md — cyltrace

GPU-accelerated Python reimplementation of Rigort et al. 2012 cylinder
correlation + filament tracing (Amira `Cylinder Correlation` /
`Trace Correlation Lines`). Package name `cyltrace` is provisional.

**Scientific spec and open questions: [docs/algorithm_notes.md](docs/algorithm_notes.md).**
Read it before touching algorithm code.
Never resolve an OPEN item by assumption — check Amira reference data, or ask.

## Environment

Developed on two machines, each with a conda env named `cyltrace` (editable
install, `pip install -e ".[dev]"`), and in Claude app cloud sessions.
Activation is unreliable on both machines (other Pythons come first on PATH),
so always call the env's binaries by full path. Check where you are: `/dataX`
exists only on the GPU server, `/Users/spencer` only on the Mac; a cloud
session has neither, and the repo is at `/home/user/cyltrace`.

| | GPU server (Linux) | Mac (Apple silicon) | Cloud (Claude app) |
| --- | --- | --- | --- |
| Python | `/dataX/bash_spencer_4/miniconda3/envs/cyltrace/bin/python` | `/Users/spencer/miniconda3/envs/cyltrace/bin/python` (3.12) | `/opt/cyltrace/bin/python` (venv made by the environment's setup script; then `pip install -e . --no-deps`). If it is missing, make a venv in the scratchpad and `pip install -e ".[dev]"` |
| PATH clash | VS Code terminal puts the `playground` env first | python.org Python 3.10 `pip` precedes conda's | none |
| torch | cu126 build (driver 550 supports CUDA ≤ 12.4; cu126 works via minor-version compatibility; cu130 does NOT). 4× RTX 2080 Ti, 11 GB each | default pip wheel (CPU / MPS); no CUDA | CPU wheel; no GPU |
| Reference data | `data/amira_reference/` present | absent: those tests skip, as do `gpu` tests | absent: same skips as the Mac |

- Tests: `$PY -m pytest` (`$PY` = the Python above).
- Format + lint (88 cols, matches the IDE's linter): `$PY -m ruff format src tests && $PY -m ruff check src tests`
- Validation against Amira and anything timing- or memory-related belongs on
  the GPU server; on the Mac or in the cloud, a pass with skips is not a full
  pass.

## Layout

- `src/cyltrace/` — library code (all logic lives here)
  - `io/amira.py` — AmiraMesh lattices + spatial graphs
  - `io/mrc.py` — MRC volumes with voxel size and origin in nm, Å in the header (`read_mrc`, `write_mrc`)
  - `io/star.py` — traced lines as a RELION-style STAR file (`write_lines_star`)
  - `correlate.py` — step 1 cylinder correlation (`cylinder_correlation`, `CylinderTemplate`, Amira-compatible orientations and their 16-bit codes)
  - `downsample.py` — averages volumes to a coarser voxel size before correlation; `InputGrid` maps lines back to the input's grid
  - `wedge_estimate.py` — tilt axis / elevation / angles from a tomogram's power spectrum
  - `wedge.py` — missing-wedge models (solid, slice-wise via torch-fourier-slice), tilt-angle reading
  - `trace.py` — step 2 tracer (`trace_lines`, `TraceParameters`, `lines_to_spatial_graph`, `lines_to_label_volume`)
  - `evaluate.py` — compares two line sets (`compare_lines`): missed, extra and duplicate length, breaks, joins, distances; Weber's FPR/FNR
  - `presets.py` — per-species template + tracing presets (nm) for `--species`
  - `cli.py` — `cyltrace wedge | correlate | trace | run`
- `tests/` — pytest; mark GPU tests `@pytest.mark.gpu`
- `docs/` — algorithm notes (tracked)
- `data/amira_reference/<dataset>/` — Amira ground truth (git-ignored; see `data/README.md`)
- `reference/` — papers/manuals (git-ignored)

## Plan

1. **Step 2 first:** correlation + orientation fields → traced centerlines,
   validated against Amira's output on the same fields.
2. Then step 1: tomogram → correlation + orientation fields, validated by
   feeding into the already-validated step 2.
3. Headless CLI wrapping both.

## Conventions

- Volumes as `torch.Tensor`, shape `(z, y, x)` (mrcfile order) — **confirm against Amira's axis order when reading `.am` files**.
- Lengths in the public API are physical (nm), converted with the pixel size internally; state units in every docstring.
- I/O: `mrcfile` for MRC, `starfile` for STAR. Check `cryoCAT` / `teamtomo` (sibling dirs in `gitrepos/`) before writing new I/O or geometry helpers.
