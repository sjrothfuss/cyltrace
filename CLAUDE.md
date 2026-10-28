# CLAUDE.md — cyltrace

GPU-accelerated Python reimplementation of Rigort et al. 2012 cylinder
correlation + filament tracing (Amira `Cylinder Correlation` /
`Trace Correlation Lines`). Package name `cyltrace` is provisional.

**Scientific spec and open questions: [docs/algorithm_notes.md](docs/algorithm_notes.md).**
Read it before touching algorithm code. 
Never resolve an OPEN item by assumption — check Amira reference data, or ask.

## Environment

- Conda env `cyltrace`. VS Code's terminal puts the `playground` env first on
  PATH, so `conda activate` is not enough — always call binaries by full path:
  `/dataX/bash_spencer_4/miniconda3/envs/cyltrace/bin/python`
- torch is the cu126 build (driver 550 supports CUDA ≤ 12.4; cu126 works via
  minor-version compatibility; cu130 does NOT). 4× RTX 2080 Ti, 11 GB each.
- Tests: `/dataX/bash_spencer_4/miniconda3/envs/cyltrace/bin/python -m pytest`
- Format + lint (88 cols, matches the IDE's linter): `... -m ruff format src tests && ... -m ruff check src tests`

## Layout

- `src/cyltrace/` — library code (all logic lives here)
  - `io/amira.py` — AmiraMesh lattices + spatial graphs; Amira orientation-code decoding
  - `correlate.py` — step 1 cylinder correlation (`cylinder_correlation`, `CylinderTemplate`, Amira-compatible orientations)
  - `wedge_estimate.py` — tilt axis / elevation / angles from a tomogram's power spectrum
  - `wedge.py` — missing-wedge models (solid, slice-wise via torch-fourier-slice), tilt-angle reading
  - `trace.py` — step 2 tracer (`trace_lines`, `TraceParameters`, `lines_to_spatial_graph`)
  - `evaluate.py` — Weber FPR/FNR point-matching between line sets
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
