# Code review walkthrough — progress

SJR is reading the Claude-written code one file or function at a time, to
understand and trust every line. Format: Claude explains a chunk line by line
(with line links), flags anything questionable, and SJR asks questions or
edits comments and docstrings as we go. Claude does not change code unless
asked.

## Order

1. `trace.py` — part 1 (setup, cone) ✅ · part 2 (tracing loop) ✅ · part 3 (`lines_to_spatial_graph`) ✅
2. `io/amira.py` ✅ — `.am` lattices and spatial graphs
3. `evaluate.py` ⏭ **next** — compares two line sets (what "validated" means);
   rewritten 2026-12-31, see below
4. `cli.py` — `trace` command (wires 1–3 together), with its `--species`,
   `--device` and threshold defaults (`_apply_species`, `_devices`)
5. `correlate.py` → `wedge.py` → `wedge_estimate.py` (step 1)
6. Rest of `cli.py` (`correlate`, `run`, `wedge`; wedge default) and
   `presets.py`; each module's tests after the module

## Done so far

### `trace.py` part 1 — `TraceParameters`, `TracedLine`, `trace_lines`, `_Tracer.__init__`, `_cone_offsets`

- Defaults (w 0.3, 37°, 10 % min step, min distance 0, min length 0) confirmed by SJR.
- `min_step_fraction` is a fraction (0.1), Amira's port is a percent (10);
  `validate()` rejects 10. Left as is.
- `_cone_offsets` builds, once, the shell of integer voxel offsets with
  `min step ≤ |offset| ≤ cone length` (both inclusive), sorted nearest first,
  plus their unit vectors. The cone angle, volume bounds and exclusion are
  applied per step in `_best_step`. SJR rewrote its docstring and added comments.
- Point made: with short cones (few voxels) the 37° cone quantizes to very few
  voxels; at realistic sizes (~50–76 voxels) it holds ~47 k candidates.

### `trace.py` part 2 — `run`, `_trace_from`, `_trace_half`, `_best_step`, `_mark_excluded`

- Cone axis = local orientation; previous step only picks the sign.
- Ties: seeds by stable sort (z, y, x raster order); steps go to the nearest
  candidate (first argmax).
- Exclusion happens after the whole line, before the min-length check, and is
  a capsule around each segment.

### `trace.py` part 3 — `lines_to_spatial_graph`

- Physical point = `origin + voxel_size · index`, assuming `origin` is the
  centre of voxel 0 (Amira's convention; check where `origin` is read in
  `amira.py`). Two new vertices per line, no junctions — as in Amira.
- Only `CurvedLength` and `ContinuationQuality` are written; Amira also has
  `ChordLength`, `OrientationTheta`, `OrientationPhi` (θ/φ are OPEN #5).
- **Bug found and fixed:** `write_spatial_graph` crashed on a zero-line graph
  (`reshape(0, -1)`), so `cyltrace trace` crashed after any run with no lines.
  Fixed in `amira.py`; zero-line CLI test added; empty case in
  `lines_to_spatial_graph` is now an explicit early return (SJR's suggestion).

### `io/amira.py` (2026-12-31, on the side-by-side review page)

- `origin` is the centre of voxel 0: the bounding box holds voxel centres, so
  the voxel size is `(max - min) / (n - 1)` (2.5 nm on the synapse data).
- Two fields or attributes with the same name are now an error on read and on
  write (the second used to replace the first).
- `missing` in `read_spatial_graph` stays outside `validate()`, which needs a
  graph to check; without the core fields none can be built.
- `edge_points` rebuilding its offsets is fine: < 10,000 filaments expected (SJR).
- Comments give the axis order, in the style of `torch-transform-image`.
- Left as is: field lines with unusual spacing are skipped; a missing
  `CoordType` is read as uniform; `validate()` does not check that lines end
  on their vertices.

### `evaluate.py` (rewritten 2026-12-31 before its review)

- The old version followed Weber §2.5 (checked against the paper), which cannot
  see broken, joined or duplicate lines. `compare_lines` matches lines by
  distance and direction and reports missed, extra and duplicate length, breaks,
  joins, distances and line counts, per line and in total. Weber's rates are
  kept (`weber_fpr`, `weber_fnr`); the Amira tests use those, limits unchanged.
- In text, say "missed" and "extra" (or recall and precision): Weber's "FPR" is
  FP / (TP + FP), the false discovery rate.
- For any accuracy claim: score Harold and Amira against the same manual
  tracings. Fix `radius` and `max_angle` beforehand and report other values too.

## Open flags from the review (not yet acted on)

1. **`min_distance = 0` → duplicate lines.** Nothing is excluded, so every
   above-threshold voxel re-traces the same filament (synthetic test: 31 lines
   vs 1 at min distance 2). Reference runs all use min distance > 0. Question
   for SJR/Amira: does Amira produce duplicates at min distance 0?
2. ~~**Border:**~~ — a line stops only when the *whole* cone is outside the
   volume; a partly-outside cone continues with the inside candidates. SJR
   confirmed this is the right behaviour;
   `test_partly_outside_cone_continues_to_volume_edge` now covers it.
3. ~~`trace_lines` fails on CUDA tensors~~ — fixed by SJR (`torch.as_tensor`
   instead of `np.asarray`). SJR also made `validate()` report every invalid
   parameter at once.
4. ~~Minor: redundant list comprehension at `_trace_from` (`neighbour_q`)~~ —
   removed. Per-step GPU syncs cost speed only; left as is.

## To do

1. **Output formats — moving away from Amira (plan below; final decisions
   pending).** Implement once the open items in that section are settled.
2. **Amira load check (SJR, low priority — Amira compatibility is not
   critical):** open a cyltrace empty graph (`define VERTEX 0`) and a one-line
   graph in Amira. Confirms the writer and whether Amira accepts empty graphs.
3. **Centerline volumes as `--mask` input.** We will likely want a traced
   centerline volume (e.g. microtubules) as the exclusion mask of a later run
   (e.g. actin), as in SJR's Amira workflow. `--mask` currently requires a
   binary mask (threshold at half the range), so an instance-label volume
   would leave low IDs unmasked. Options: a binary output switch on `trace`,
   or the whole-number rule (integer-valued mask → exclude > 0; fractional →
   half the range; `--mask-threshold` override). Masks also usually need
   dilating; cyltrace writes no dilation option (decided), so that happens
   downstream or in `correlate`.
4. **Test the centerline volume on the workstation (SJR adding an Amira
   `HxDiscretizeData` example volume there).** It is not in git, so the
   comparison runs on that machine: check orientation (y flips have bitten
   before), label values and that the volume is usable. Voxel-for-voxel
   agreement with Amira is not required.
5. ~~Time tracing on GPU vs CPU~~ — done 2026-12-23: GPU 6.2 s vs CPU 8.2 s
   (synapse, 540 x 760 x 181) and 3.2 vs 3.8 s (P74), identical line counts
   and lengths. The GPU stays the default.
6. ~~First real end-to-end `cyltrace run` on the GPU server~~ — done
   2026-12-23 (results below). Threshold defaults: see #10.
7. **Investigate a relative stopping threshold.** VolTrac (Rusu et al. 2012,
   *J. Struct. Biol.* 178:121–128, doi:10.1016/j.jsb.2012.03.001; in
   Situs/Sculptor) traces actin in cryo-ET without a precomputed correlation
   field: a genetic algorithm places a cylinder template (continuous
   position and rotation, fitness = CC with the denoised, locally normalized
   density) as a seed, then a bidirectional expansion with half-size
   templates follows the filament, re-fitting the axis, until the score falls
   below a set fraction of **that filament's own seed score** (75 % used; 50–70 %
   for α-helices); a 6 nm "tabu" radius keeps later seeds off traced
   filaments. The relative stop adapts to local contrast, whereas our
   `min_continuation_quality` is one absolute value for the whole tomogram
   (default 70 % of the field maximum). Try an optional per-line stop
   (continue while S ≥ fraction × the seed's C), alone or with the absolute
   one, and compare line counts/lengths and FPR/FNR on the reference data and
   on a tomogram with uneven contrast. On Rigort's expert-annotated actin
   sub-volume VolTrac reached 70 % / 59 % (predictions matching experts /
   experts found) vs 79 % / 60 % for Rigort's algorithm.
8. ~~Template caching~~ — dropped. On an RTX 2080 Ti building templates is
   4.9 % of the correlation time for microtubules at 25 Å and 2.3 % for actin
   at 10 Å, below the ~10 % that would justify a cache.
9. ~~Add downsampling to cyltrace~~ — done 2026-12-23 (`downsample.py`,
   `--downsample-to`; see [algorithm_notes.md](algorithm_notes.md)); GPU
   timing below.
10. **Set default thresholds.** The current 80 % / 70 % of the field's maximum
    is too strict for microtubules and segmentations. Not decided (SJR,
    2026-12-23); evidence and suggestion in "Default thresholds" below.
11. ~~Pass plain values instead of lattices~~ — done 2026-12-31: `read_mrc`,
    `write_mrc` and the commands use `data, pixel_size, origin` (nm), as
    ttmask, torch-fourier-rescale and pytom-match-pick do for data and pixel
    size. `AmiraLattice` is used only for `.am` files.
12. ~~Move orientation decoding to `correlate.py`~~ — done 2026-12-31.
13. ~~Record the input's grid in downsampled `.am` fields~~ — done 2026-12-31
    (header parameter `CyltraceLabel`). Amira check: #15.
14. **Rerun the GPU and Amira tests (GPU server)** after 11-13 and the
    `io/amira.py` edits; only the CPU tests were run.
15. **Open a downsampled `.am` field in Amira (SJR, when Amira is available).**
    `cyltrace correlate ... --amira --downsample-to 25` now adds a
    `CyltraceLabel` parameter to the header of both fields. Check that they
    open without errors and overlay the tomogram.

## GPU validation (2026-12-23, RTX 2080 Ti, branch at a5cc738)

- All 8 GPU tests pass, including the 5 Amira comparisons; 164 non-GPU tests
  pass.
- P74 and P58 easymode maps, all 843 orientations: max CC 0.893 and 0.896 (no
  CC > 1); 37 and 28 lines, the same as the 2026-11-30 trial with its
  hand-set `--threshold 0.1` (0 % extra, 0 % missed).
- Full synapse tomogram (1023 x 1440 x 343, 13.2 Å), `run --species
  microtubule`: 1 min 48 s on one GPU, 1 min 5 s on two, identical output.
- Downsampling, `correlate` with 97 orientations: 23 s with, 183 s without.
- No halo on unsplit axes (a93720c vs 5f54f9f), 264 x 884 x 884 voxels: 4 tiles
  and 15.8 s vs 8 tiles and 31.3 s; largest CC difference 1.5e-8.
- Accuracy of that full run (70 / 55, estimated wedge) against Amira's 7 lines
  on the synapse crop, within 7.5 nm: each Amira line is found, at most 2 %
  of any one missed. It also traces more in that region: of our lines clipped
  to the crop, 32 % of the length is extra counting those with >= 360 nm inside
  it (46 % counting all; Amira saw only the crop).
- Where extra lines come from, same crop and thresholds, 0-0.1 % missed in all:

  | Input | Wedge | Lines | Extra |
  | --- | --- | --- | --- |
  | Amira's input | Amira's (solid +/-60 deg) | 7 | 1 % |
  | Amira's input | tilt slices | 8 | 10 % |
  | our downsampled crop | Amira's | 8 | 10 % |
  | our downsampled crop | tilt slices | 9 | 18 % |

  The slice-wise wedge and our downsampled input each raise the maximum CC a
  little (byte 126 to 131-140), so more passes fixed thresholds: part of #10.

## Default thresholds (notes of 2026-12-23, undecided)

`--min-seed` / `--min-continuation` as a percentage of the field's maximum
byte. Tested by tracing the reference fields with Amira's other parameters and
matching to Amira's lines ("missed" = FNR, "extra" = FPR; within 2 voxels, or
7.5 nm for the deconvolved crop).

**Suggestion:** stay relative to the maximum, but by filament and input
(`--species`, and `--contrast` bright = segmentation, dark = tomogram):

| Input | Seed / continuation | Basis |
| --- | --- | --- |
| microtubule, tomogram | 55 / 40 | table below |
| actin, segmentation | 50 / 40 | SJR's Amira script; p26 used 106 / 90 = 50 / 42 % |
| actin, tomogram | 80 / 70 (as now) | SJR's Amira script; no reference lines |
| no `--species` | 80 / 70 (as now) | - |

| Dataset | max | 80 / 70: missed / extra | suggested: missed / extra |
| --- | --- | --- | --- |
| tutorial | 124 | 77 / 0 % | 5 / 1 % |
| tutorial, wedge | 124 | 53 / 0 % | 3 / 0 % |
| synapse p12 | 126 | 32 / 0 % | 0 / 1 % |
| synapse p12, deconvolved, at 25 Å | 158 | 27 / 0 % | 0 / 1 % |
| easymode actin p26 | 212 | 88 / 17 % | 1 / 44 % (extra not meaningful: Amira traced a masked field) |

**Alternatives considered**
- Absolute values (70 / 55): 12 lines instead of 7 on the deconvolved crop.
- A high percentile: depends on how much of the volume is filament, so it
  changes with cropping.
- Background-based (median + ~8 MAD of the nonzero field): 68-70 on the three
  Amira microtubule fields, but no use on the mostly empty p26 (its 106 is only
  3 MAD up).

**Low-CC warning.** A relative threshold always finds something. Searching the
dark-filament references for bright microtubules (none exist) gave a maximum CC
of 0.28 (tutorial, wedge) and 0.39 (synapse) vs 0.49 for the real ones, and
2-3 false lines at 55 / 40 % of the real maximum. Suggestion: warn when the
maximum CC is below ~0.4.

**Limits.** The four microtubule rows are two tomograms. The reference lines
came from SJR's thresholds (about 55 / 36-44 %), so this is partly circular.
The maximum is a single voxel, which a gold bead or wedge streak can inflate.

**Before deciding**
- Repeat on 2-3 other microtubule tomograms already traced by hand.
- Repeat on the original synapse reconstruction (IMOD, binned by 2):
  `/data/Rong_Sun/processed/Isonet_correction/Synapse_tomo2/Tomograms/0615D166YP12_bin2.rec`.
  The deconvolved copy was used so far. The reference crop starts at voxel
  (x, y, z) = (638, 0, 36) of that copy. This also re-checks the ~8 % threshold
  shift from downsampling (algorithm_notes.md).
- Find reference lines for actin traced directly in a tomogram.

## Output-format plan (discussed 2026-11-19)

Amira formats were needed to show we reproduce Weber/Rigort (Amira). Going
forward, cyltrace uses formats that are faster to work with or that cryo-ET
users expect. `io/amira.py` and the Amira reference tests stay, as
validation code.

### Decided

- **Intermediate files are MRC.** Correlation as float32, or float16 (mode 12):
  Warp's MRC header (`WarpLib/Headers/MRC.cs`, warpem/warp) maps modes 0, 1,
  2, 3, 4, 6, 12 and 16, so mode 12 is acceptable. Orientation as an int16 or
  uint16 index (encoding open, below).
- **One threshold scale:** correlation in [-1, 1] everywhere. An Amira byte
  field (0–255) is divided by 255 on reading; continuation quality scales with
  it. Explicit thresholds (`--min-seed`, `--min-continuation`) change scale
  accordingly; their defaults (80 % / 70 % of the field's maximum) are
  relative and need no change.
- **`--amira` flag** (not `--debug`) writes Amira `.am` outputs as well, for
  side-by-side comparison with Amira. `trace` reads `.am` or `.mrc`, chosen by
  file extension (step-2 validation feeds Amira's own fields to our tracer).
- **Tracer output is a vertices STAR** written with `starfile`: the traced
  points as they are, nothing resampled or invented.
- **`create-motl` is a separate command:** reads a cyltrace vertices STAR,
  resamples evenly spaced points along each filament, and writes a motive
  list. Its arguments set spacing, angle convention and output format.
- **No cryoCAT dependency**, optional or otherwise (it pulls in dash, plotly,
  numba, scikit-learn, seaborn, …).
- The run parameters go in the STAR. Amira keeps them in the spatial graph's
  history (`Parameter:...`); our `.am` writer currently does not write them.
- **`trace` also writes a centerline volume** (discussed and implemented
  2026-11-24: `lines_to_label_volume`, `trace --label-volume`), like
  Amira's *Convert Geometry to Label* (`HxDiscretizeData`), which SJR has used
  for masking (MTs out of the actin correlation field), as input to
  `ais pick` / DG's oversampling code, and for viewing.
  - Same shape, voxel size and origin as the correlation field; one-voxel,
    26-connected lines drawn between consecutive vertices.
  - **Instance labels by default** (uint16, mode 6): label n = the filament
    with `rlnHelicalTubeID` n in the STAR.
  - More than 65 535 filaments: error "too many filaments".
  - MRC voxel size and origin in Å (converted from the input's units; unknown
    units are written unconverted with a warning). Origin = centre of voxel
    0, matching how cyltrace reads MRC origins.
  - Until the vertices STAR exists, label n = edge n − 1 of the `.am`
    spatial graph.
  - **No dilation option.**
  - Not matched to Amira voxel-for-voxel; it only has to be usable.
  - Rasterizing onto another grid (e.g. `--reference tomo.mrc` when tracing
    on a resampled tomogram) is left out for now.
  - Crossings: where two filaments' drawn segments share a voxel, the first
    traced (stronger seed) keeps it. Exclusion does not prevent this: only
    vertices are checked against it, a step can jump an exclusion capsule
    narrower than the cone length, and `min_distance = 0` excludes nothing.

### Open

1. **Orientation encoding.** The index → axis table depends only on
   `angular_sampling`, `min_angle_to_z` and the sampling code
   (`half_sphere_orientations`), not on the image. Options:
   - *Header label (Claude's preference):* write e.g.
     `cyltrace orientations v1: half-sphere step=5 min_angle_to_z=0` into an
     MRC text label; the tracer rebuilds the table, refuses unknown versions,
     and errors if the label is missing (e.g. another tool rewrote the file).
     A test pins the v1 table. Two files, no table file.
   - *Sidecar table:* index → unit vector file next to the MRC. Exact and
     explicit, but three files to keep together (SJR: could get confusing).
   - *Fixed universal code* (like Amira's ushort code, but finer): 65 536
     cells ≈ 0.5° apart over the half sphere; no metadata, but axes are rounded
     to the nearest cell.
2. **Coordinate convention** for STAR positions: RELION 5
   (`rlnCenteredCoordinate{X,Y,Z}Angst`, Å from the tomogram centre) or pixels
   from the corner (`rlnCoordinate{X,Y,Z}`). Leaning RELION 5 (Warp 2 uses
   RELION-5-style files) — confirm against Warp's code or example files.
3. **Motive-list format:** `.em` (teamtomo's `emfile`, small), RELION 5 STAR,
   or both.
4. **Vertices STAR columns** — proposal below; confirm.
5. **`create-motl` details:** spacing (e.g. multiple of the helical rise, nm);
   orientation from interpolated axes or the resampled curve's tangent; Euler
   convention (which reference axis is the filament axis).
6. Whether `starfile` can write a header comment.

### Proposed vertices STAR

It must not look like a RELION particle file:

- Blocks are `data_cyltrace_vertices` and `data_cyltrace_parameters` (RELION
  expects `data_particles` + `data_optics`).
- A header comment says it is a cyltrace trace, not a particle list, and
  points to `create-motl`.
- No Euler angles: a filament direction has two angles and the spin around it
  is arbitrary; choosing a convention is a subtomogram-averaging decision for
  `create-motl`.

| Column | Source | Meaning |
| --- | --- | --- |
| `rlnTomoName` | RELION | tomogram name |
| `rlnHelicalTubeID` | RELION | filament ID (1-based, as in RELION) |
| `rlnCenteredCoordinate{X,Y,Z}Angst` or `rlnCoordinate{X,Y,Z}` | RELION | physical position (Open 2) |
| `rlnHelicalTrackLengthAngst` | RELION | distance along the filament from its first vertex |
| `cyltraceVoxel{X,Y,Z}` | ours | integer voxel the tracer stepped to (exact, no origin convention) |
| `cyltraceVertexIndex` | ours | order along the filament (0-based) |
| `cyltraceIsSeed` | ours | 1 for the seed vertex, else 0 |
| `cyltraceCorrelation` | ours | correlation at the vertex, in [-1, 1] |
| `cyltraceContinuationQuality` | ours | step score S that reached the vertex (seed: mean of its neighbours) |
| `cyltraceAxis{X,Y,Z}` | ours | template-axis unit vector at the vertex, from the orientation field |

`data_cyltrace_parameters`: one row of key/value pairs — cyltrace version,
input file names, voxel size and units, every `TraceParameters` value, and the
orientation scheme (version, step, `min_angle_to_z`).

## Resuming

Ask Claude to read this file and continue with `evaluate.py`. Update this file at the end
of each part.
