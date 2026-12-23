# Algorithm notes

Sources (local copies in `reference/`):
- **[Weber]** Weber et al. 2012, JSB 178:129 — Amira's help pages cite this as
  *the* description of both modules. Primary source for what Amira does.
- **[Rigort]** Rigort et al. 2012, JSB 177:135 — original actin method.
- **[Help]** Amira 2025.1 help pages `hxcylindercorrelation.html`,
  `hxtracecorrelationlines.html`.
- **[Manual]** Amira User's Guide §3.8; SJR's Notion pages *Segmenting
  Filaments in Amira* and *Running Amira Filament Tracing*.

Anything marked **OPEN** is not specified by the sources and must not be
guessed in code — resolve it against Amira reference outputs or flag it as a
documented choice.

---

## Step 1 — Cylinder correlation (template matching)

### Sources

- Template: solid (actin, IF) or hollow (MT) cylinder of given length and
  radii, embedded in a cylindrical background mask of `mask radius` [Help, Weber Fig. 1].
- Orientations uniformly sample the **half sphere**; 5° gives ~850 [Weber §2.3, Help].
- Templates rasterized at 2× sampling, then binned by 2 [Weber §2.3].
- Missing wedge: template → Fourier space, zero the missing wedge (single
  axis) or pyramid (dual axis) → real space; then normalized. To limit
  boundary artifacts the template is computed longer ("100 nm" in Weber) and
  the border cut before normalization [Weber §2.3].
- Score: Roseman (2003) fast local CC, normalized per voxel; CC = 0 where the
  local std < `Threshold` (default 1e-5) [Help].
- Outputs: max CC per voxel (float or byte) and argmax orientation [Help].

### Verified behaviour (implemented in `cyltrace.correlate`, `cyltrace.wedge`)

Checked per orientation against Amira's fields: at voxels where Amira's argmax
is orientation *k*, our CC for *k* must equal Amira's stored value
(2026-10-27/28). Away from the border (half a template), our full run gives:

| | tutorial (no MW) | tutorial (dual ±60°) | synapse (y ±60°) | actin p74 (y −52/+50) | easymode actin p26 (no MW) |
|---|---|---|---|---|---|
| per-orientation rms (bytes) | ~0.5 | 0.38 | 0.46 | 1.7 | 2.3 |
| byte CC within ±1 | 99.7 % | 99.99 % | 96 % | 91 % | 84 % (93 % within ±3) |
| same orientation code (C > 45) | 97.7 % | 98.2 % | 95 % | 87 % | 93 % |
| lines on our fields vs Amira's | 14 vs 15, FPR/FNR 2.2/2.5 % | 16 vs 16, 5.2/2.0 % | 7 vs 7, 0.9/0.3 % | — (no lines) | FNR 7.6 % (Amira traced a masked field) |

The thin actin templates (radius 3 voxels, solid) fit less tightly than the
microtubule ones, with an orientation-dependent bias (Amira higher by up to
~2 bytes); float64 does not change it and the template dimensions are pinned
(±⅓ voxel is worse). The inputs (NLM-smoothed p74, sparse easymode p26) make
the CC sensitive to tiny template differences. Tracing is chaotic at this
level: ±1-byte jitter of Amira's own field changes 4–12 % (p26) and 34–38 %
(p74, ad-hoc thresholds) of the traced points, so the line differences above
are at that floor (p26) or near it (p74).

- **Template**: wall = fraction of 2×2×2 sub-samples (offsets ±¼ voxel) with
  `inner ≤ ρ ≤ outer` and `|s| ≤ L/2`; value 1 (bright) or −1 (dark); 0
  elsewhere. Binary mask sampled at **voxel centres** (`ρ ≤ mask radius`,
  `|s| ≤ L/2`). Alternatives fit worse (rms bytes): mask binned and
  thresholded at ½ 0.79 or at ⅝ 0.78, fractional mask weights 0.98, vs 0.49.
  Radii are pinned to well under ½ voxel (±½ voxel → rms 2–5).
- **Score**: `CC(x) = Σ T'(y) I(x+y) / (N σ_I(x))`, `T'` standardized under
  the mask; byte = `clip(round(255·CC), 0, 255)` (round fits better than floor
  or ×256). Residual vs Amira ~0.3 byte rms beyond quantization.
- **Orientations**: rings at latitude `lo = 0, 5, …, 175` (code low byte; 90
  = pole; `lo > 90` mirrors `180 − lo` to the other hemisphere), azimuths
  `k · 5°/cos(lat)` in `[0°, 180°)`, stored rounded to whole degrees (high
  byte). This reproduces Amira's 844 codes exactly except one: Amira's
  (lo 120, hi 180) is the same axis as (lo 60, hi 0) — a float-rounding
  duplicate — so we have 843. The CC uses the exact (unrounded) azimuth,
  which fits slightly better (0.79 vs 0.83 rms).
- **Missing wedge (Amira, solid)**: template rasterized with length
  `wedge_extension × L` (5/3) in its own tight box, Fourier components outside
  the tilt range removed, cropped to the mask box, then standardized. On
  synapse: rms 12.9 bytes without wedge → 0.46 with it (the no-wedge floor).
  The 5/3 rule holds at L = 600 file units (51 voxels, tutorial), 150 nm (60
  voxels, synapse) and 42 nm (32 voxels, p74): per-orientation optima
  1.5–1.7 everywhere; L + 100 units would be 1.17 × on the tutorial (rms 1.44
  vs 0.38). Padding the long template's box makes the fit worse.
- **Dual-axis (Amira "dual-tilt", `tiltAxis 2`)**: union of the x- and y-tilt
  sampled sets with the same angles (rms 0.38 vs 3.6 / 8.3 for x / y only).
  Amira's `tiltAxis` codes: 1 = y, 2 = dual (0 presumably x).
- **Boundary**: periodic wrap fits Amira best but not exactly (rms ~4.4 bytes
  within 12 voxels of a face vs 0.5 inside; mean-, zero-, mirror- and
  end-padding are worse). We use periodic; values within half a template of
  the border are unreliable in both (Amira manual §3.8.1.5).
- **Threshold**: applied to the local std in input intensity units (Amira's
  default 1e-5). It doesn't remove all round-off in Amira either: on easymode
  p26, 27,427 of 36.4 M voxels with an empty neighbourhood hold bytes > 0 (max
  18). **Deviation (2026-12-23):** our default is 1 % of the volume's std
  (`DEFAULT_RELATIVE_STD_THRESHOLD`), because at 1e-5 float32 round-off gave
  CC up to 23 on other easymode maps (ISSUES.md #1). The Amira comparison tests
  pass Amira's own thresholds.

### Missing-wedge convention (verified on synapse_mts_p12)

The tilt axis of IMOD-reconstructed, Z-thin volumes is y (power spectrum shows
the wedge in the k_x–k_z plane only). Tilt angle α samples the Fourier plane
containing the tilt axis and the direction `(cos α, sin α)` in `(k_x, k_z)`:
the measured sampled range, −57.5° to +52.5°, matches the aligned `.tlt`
(−53.8° to +50.5°) and not its mirror. Confirmed on p74 (Amira's −52/+50
fits at rms 1.7, the mirror +52/−50 at 4.9). For tilt axis x the analogous
sign is unverified.

**Axis elevation.** IMOD's `XAXISTILT` tips the tilt axis out of the xy plane;
in volumes rotated to Z = thickness the whole sampling geometry is rotated
about x by θ = `XAXISTILT` (power spectra of p12/p74/p26: −4.12/+0.58/+5.18°
vs `XAXISTILT` −4.21/+0.62/+5.09). `MissingWedge.axis_elevation` models it;
Amira does not. On the synapse crop it barely changes the CC of a 28 nm
microtubule template (mean CC on Amira's lines 0.395 with and without).

**Slice-wise wedge** (project goal): one central plane per tilt, inserted with
`torch_fourier_slice.insert_central_slices_rfft_3d` (1 Fourier voxel thick,
weights clipped to 1). Planes overlap at low frequency and leave gaps at high
frequency; for 2° steps in a ~100-voxel box the gaps start near 0.3
cycles/voxel, where cylinder templates have little power. The larger effect on
real data is using the true, asymmetric tilt range: on synapse, our fields with
the `.tlt` wedge trace 8 lines (slices) / 9 (solid) vs 7 with Amira's ±60°,
recovering all of Amira's lines (FNR 0.1 %). Whether the extra lines are real
is for visual inspection.

## Step 2 — Tracing

### Verified behaviour (implemented in `cyltrace.trace`)

Reverse-engineered from the two Amira reference datasets (2026-10-27): our
tracer reproduces the same number of lines (15, 7), 19/22 lines point for point
(and 15/16, 14/15 for the tutorial retraced at w = 0.1, 0.5),
and Amira's per-point `ContinuationQuality` to < 2e-4. FPR/FNR < 3 % at a
2-voxel matching radius. Remaining differences are 1–3 voxel local detours
(near-ties), which matter only for exact reproduction.

**Score.** For current point `p` and candidate voxel `x`:

    S(p, x) = C(x) · exp(-(β + γ)² / (π·w)²)

- `C(x)`: correlation field value as stored (byte scale in Amira output).
- `β`, `γ`: angles **in radians** between the unit step `x − p` and the
  orientation axes at `p` and `x`, sign-free (`arccos |u·a|`).
- `w`: Direction coefficient. Fit of `−ln(S/C) = k (β+γ)²` to Amira's stored
  qualities gives k = 1/(π·w)² at w = 0.1, 0.3 and 0.5 (k = 10.131, 1.1258,
  0.4053; max residual 5e-4, tutorial fields retraced by SJR). So Amira's
  `w` = Rigort's σ_L / π, the term is **squared** (Weber's printed formula
  omits the square), and there are no co-circularity or distance terms.

**Steps.**
1. Seeds: voxels with `C > min seed correlation`, descending `C`.
2. From the seed, trace both ways along ± the seed's axis. Points are stored end
   to end; the seed's stored quality is the mean of its two neighbours'.
3. Candidates: voxel centres `x` with `min_step ≤ |x − p| ≤ cone length`
   (min step = fraction × length, inclusive) and angle to the axis at `p` ≤
   half the **full** cone angle. The axis at `p` is signed to agree with the
   previous step (the seed axis for the first step).
4. Move to the candidate with the **maximum S** (380/382 steps). Stop when the
   maximum `S ≤ min continuation quality`, or when the cone leaves the volume.
5. **Minimum distance**: after a line ends, voxels within this distance of it
   cannot seed. Verified: in the tutorial (min length 0) every voxel with
   `C > C_min` lies within min distance of a traced line. We also block
   continuation into such voxels (help: lines are not traced inside other
   lines' cylinders); not separately verified.
6. **Minimum length**: shorter lines are dropped from the output but **still
   exclude** their neighbourhood — needed to reproduce the synapse line count.

**Minor discrepancies (not modelled).**
- Ties in S: Amira doesn't consistently pick the nearest (1/3 and 3/5 cases);
  we take the nearest.
- One synapse first step skipped a candidate at exactly the minimum step distance.

### Orientation encoding (verified)

`ushort` code: low byte `lo` (0–179, latitude; 90 = pole), high byte `hi`
(0–180, azimuth stepping ≈ 5°/cos lo, rounded to whole degrees):

    axis = (cos lo · cos hi,  cos lo · sin hi,  −sin lo)    in (x, y, z)

Median angle to the traced line direction: 2.35° (tutorial), 1.72° (synapse);
p90 ≈ 5°. The same formula with +sin lo is clearly worse (median 5°, p90 35°).
Implemented as `cyltrace.io.amira.decode_orientation_codes`.

### Rigort's fuller formulation (for reference)

    S = CC(x) · C · L · D
    C = exp(-(β - γ)² / σ_C²),  L = exp(-(β + γ)² / σ_L²),  D = exp(-‖x - x0‖² / σ_D²)

with cone height `h² ≤ -σ_D² log t1` and opening angle `α² ≤ -4σ_L² log t1`.
Rigort's actin values: σ_C = 0.05π, σ_L = 0.3π, σ_D = 40 nm.

### Parameter mapping

| Amira port | `TraceParameters` field | Weber (MT) | Tutorial | SJR actin |
|---|---|---|---|---|
| Minimum seed correlation | `min_seed_correlation` | 0.27–0.33 | 68 | 0.8 × field max |
| Minimum continuation quality | `min_continuation_quality` | 0.18 | 45 | 0.7 × field max |
| Direction coefficient | `direction_coefficient` | 0.3 | 0.3 | 0.3 |
| Search cone Length | `search_cone_length` | 50 nm | 50 nm | 100 nm |
| Search cone Angle (full) | `search_cone_angle` | — | 37° | 37° |
| Minimum step size (%) | `min_step_fraction` | 10 % | 10 | 10 |
| Minimum distance | `min_distance` | — | 14 nm | 10 nm |
| Minimum length | `min_length` | — | 0 | 70 nm |

## OPEN questions

1. ~~Byte scale of CC~~ — resolved: byte = clip(round(255·CC), 0, 255).
2. ~~Direction coefficient scaling~~ — resolved: k = 1/(π·w)², verified at
   w = 0.1, 0.3, 0.5.
3. **Minimum distance during continuation** — implemented as blocking; unverified.
4. **Minimum length**: curved or chord? All reference lines are far above the
   threshold; we use curved length.
5. **φ/θ definitions** in Amira's output statistics: Rigort p.138 has φ from the
   Y (tilt) axis in XY [0, 180] and θ from the XY plane; Notion notes have θ
   from the Z axis. Check against Amira's statistics XML before exporting them.
6. ~~Wedge template extension~~ — resolved: 5/3 × L at three cylinder lengths.
7. **Amira's border handling** (see above) — not reproduced.
8. **Tilt axis x sign** — by analogy with y, unverified (all data are y-tilt).
9. **Actin template residual** — 1.7–2.3 bytes rms per orientation on the
   actin datasets vs ≤ 0.5 for microtubules; cause not found (see above).

Resolved 2026-10-28: item 6 (wedge template extension = 5/3 × L, see
"Missing wedge" above).

### Evidence from reference data (2026-10-27)

Observations only — these narrow the OPEN items but do not close them.

- **Units (confirmed by SJR):** the tutorial tomogram's pixel size is wrong by
  10×: files say 11.78 nm/voxel, truth is 1.178 nm (11.78 Å). Amira computed in
  file units, so scale all tutorial `.am` coordinates/lengths by 0.1 for nm;
  `params.md` there is already converted. Grid: 200 × 200 × 160, isotropic.
  `synapse_mts_p12` units are correct (2.5 nm/voxel, 204 × 405 × 117).
- **Correlation field:** `byte`; range 0–124 (tutorial), 0–126
  (synapse).
- **Orientation field:** `ushort`. Low byte ∈ {0, 5, …, 175} (5°
  steps, matching angular sampling 5); high byte ∈ 0–180 with irregular steps.
  844 distinct codes in the tutorial, matching Weber's "~850 orientations".
  Voxels with CC = 0 hold 20480 (hi 80, lo 0).
- **Spatial graph:** tutorial has 15 edges, 30 vertices, 270 points; each
  point stores `ContinuationQuality` (e.g. 45.8, 55.7 — not integers, so S is
  computed in float). Points in the first edge sit exactly on voxel centres
  (origin 395 + k·11.78) with steps of (4, 3, 3) voxels ≈ 6.9 nm, within the
  5–50 nm step range. Edge attributes include `OrientationTheta`,
  `OrientationPhi`, `CurvedLength`, `ChordLength`.
- **Input:** `input.am` = `input.mrc` reinterpreted as uint8, for both datasets.

### Reference data added 2026-10-28

- `microtubules_tutorial_mw`: tutorial input, dual-tilt ±60° wedge. Its
  `params.md` lists the tracing parameters of the original run; the lines
  file's history has the real ones: cone length 600, min distance 200, min
  length 600 (file units). Read parameters from the `.am` history
  (`Parameter:...`), not `params.md`.
- `synapse_mts_p12`: the fields' history has `threshold 1e-4` (not the
  default 1e-5); `params.md` does not list it.
- `actin_p74`: NLM-filtered crop (441 × 401 × 291, 1.32 nm), y-tilt −52/+50
  (the acquisition range; IMOD's aligned range is −46.2/+47.9 after cutting
  views 1–3 and 52). Fields only.
- `easymode_actin_ltp_p26`: input is an easymode actin prediction (`sbyte`,
  mostly 0) from an IsoNet-corrected tomogram; no wedge. Lines were traced on
  a masked field (not provided), so only their false-negative rate is
  meaningful. The raw tomogram is
  `20210726_Neurons_cLTP&control@Vandy/0728021_..._1-3_control_LTP/p26_rec_synapse_receptor?/`.

---

## Output formats

- Validation: write Amira spatial graph `.am` (ASCII) for side-by-side
  inspection in Amira.
- Final: cryoCAT motive list (`cryocat.core.cryomotl.Motl`) and/or a point
  cloud (cryoCAT reads plain-text xyz via `np.loadtxt`, e.g.
  `surfsamp.load_shapes_as_point_cloud`).
- `.am` I/O is in-house. Not in teamtomo/cryoCAT; `ahds` won't build on
  Python 3.12; `strawlab/py_amira_file_reader` (2016, no license) can't read
  AmiraMesh 3.0, non-byte binary data, or spatial graphs.

## Missing wedge from the power spectrum (`cyltrace.wedge_estimate`)

Each tilt contributes one central plane to the tomogram's Fourier transform.
Averaging |F|² over full-depth tiles and binning log power by the direction
angle in the plane perpendicular to the tilt axis gives a profile with a
plateau (sampled), a floor (missing wedge) and, where the planes are resolved,
one peak per tilt. Steps and thresholds are in the module docstring.

Validated against IMOD's aligned `.tlt` on three raw tomograms (bin2, 1.32 nm;
and their full-resolution 0.66 nm reconstructions):

| | axis | elevation (XAXISTILT) | range (.tlt range) | tilts found | rms error | spurious |
|---|---|---|---|---|---|---|
| p12 bin2 | y | −4.12 (−4.21) | −54.4/+51.1 (−53.8/+50.5) | 51/53 | 0.048° | 0 |
| p74 bin2 | y | +0.58 (+0.62) | −46.9/+48.6 (−46.2/+47.9) | 48/48 | 0.023° | 0 |
| p26 bin2 | y | +5.18 (+5.09) | −53.9/+48.1 (−53.3/+47.2) | 51/51 | 0.019° | 0 |
| full-resolution (all three) | y | same | same ± 0.5° | 51/53, 48/48, 51/51 | ≤ 0.045° | 0 |

p12's missed views are +50.27/+50.45 (0.18° apart, unresolvable). Range edges
lie 0–1.2° outside the outermost views. Elevation matters: without it the
p26 planes smear out near 0° (the smear ∝ cos α).

Limits: NLM-denoised crops lose the resolved planes (p12 crop: range
−54.9/+51.4 and elevation −4.5°, no angles; p74 crop: no sharp edge →
error), so estimate on the raw reconstruction and pass the `.tlt` to
`correlate`. The easymode prediction (IsoNet-corrected source) correctly has
no wedge. Single-axis tilt series are assumed (x or y, whichever shows the
sharper edge); dual-axis detection was removed 2026-11-11 as out of scope (the
`xy` wedge *model* remains for Amira's dual-tilt runs, set by hand). Peaks closer
than 1.5 lattice steps at the band centre are merged (lattice artifacts near
0° otherwise appear in small boxes).

With the estimated slice-wise wedge, the mean CC on Amira's synapse lines
rises from 0.372 (Amira's ±60° solid) to 0.395 (`.tlt` slices: 0.391).

`cyltrace correlate --wedge estimate` runs the estimate first (on the input,
or on `--estimate-from` for denoised/cropped inputs) and uses slices, or solid
when no angles are resolved; it excludes the explicit wedge options. It is the
default (since 2026-11-24) unless `--tilt-angles` (→ slices) or `--tilt-range`
(→ solid) is given; inputs without a missing wedge need `--wedge none`.

## To do

- **Glacios tomogram (SJR to provide):** practice estimating the wedge on
  Glacios data. All validation so far is on the same three IMOD
  reconstructions; check whether a different microscope / detector / tilt
  scheme still resolves individual tilts, and how long the estimate takes.
- **Should lines shorter than min length exclude their neighbourhood?**
  (`trace.py`; Steps item 6 above). They currently do because that
  reproduces Amira's synapse line count, but they are not filaments. Still to
  decide which single behaviour to keep: no user option (SJR, 2026-11-11 — too
  much complexity). Alternatives: no exclusion, or seed-only exclusion (short
  lines' voxels cannot seed but can be continued through), which avoids
  re-tracing the same fragment from its other bright voxels.

---

## Planned deviations from Amira (project goals)

- **Speed:** multi-GPU correlation — *done* (orientations or tiles split
  across devices; tiles sized automatically to free GPU memory).
- **Speed:** cache cylinder templates — *probably dropped; pending a GPU check*
  (to-do 8 in [code_review.md](code_review.md)). Each template is built, used
  once and discarded, so every tile rebuilds them. A cache helps only when
  templates repeat (across tiles, or tomograms with the same template, voxel
  size and wedge) and can save at most the templates' share of the time.
  Slice-wise wedge, **CPU** (2026-12-23; GPU ratios may differ), for a block
  of ~90 M voxels:

  | Preset, voxel size | Template | Share of time |
  | --- | --- | --- |
  | microtubule, 2.5 nm (normal use) | 62 ms (16 threads) | 6 % |
  | actin, 1.0 nm (normal use) | 23 ms (4 threads) | ~1-2 % (estimate) |
  | actin, 1.32 nm | 12 ms (4 threads) | ~1 % |
  | microtubule, 1.32 nm (avoid: downsample) | 1.0-1.1 s (4 threads) | ~35 % (extrapolated) |

  Tiling doesn't change the share much: each tile is itself a large block.
  Downsampling saves far more for microtubules (to-do 9).
- **Speed:** downsampling before correlation — *done* (2026-12-23,
  `cyltrace.downsample`; 25 Å by default for `--species microtubule`, as in
  SJR's Amira workflow). Coarse voxels are overlap-weighted means of the input,
  which allows any factor with cubic voxels. TeamTomo's `torch-fourier-rescale`
  was compared and not used: it rounds the shape per axis (slightly
  anisotropic voxels; 2.4995-2.5043 nm on the synapse crop) and needs the whole
  volume's FFT. On that crop (deconvolved full-resolution tomogram, 1.32 ->
  2.5 nm, solid ±60° wedge) with Amira's thresholds (70 / 55), matching within
  7.5 nm:

  | | lines | vs full resolution: extra / missed | vs Amira's 7 lines: extra / missed |
  | --- | --- | --- | --- |
  | full resolution, 70 / 55 | 9 | - | 18 / 0 % |
  | averaged, 70 / 55 | 12 | 22 / 3 % | 34 / 0 % |
  | Fourier, 70 / 55 | 11 | 18 / 3 % | 30 / 0 % |
  | averaged, 76 / 60 | 9 | 5 / 3 % | 19 / 0 % |
  | averaged, 85 / 67 | 7 | 0 / 18 % | 0 / 1 % |
  | averaged, defaults (80 / 70 % of max) | 6 | 0 / 40 % | 0 / 27 % |

  Downsampling averages out noise and raises the CC slightly, so absolute
  thresholds chosen at full resolution need to go up by ~8 %. One crop only.
  A full 1023 x 1440 x 343 tomogram takes 2.3 s on 16 CPU threads
  and shrinks 6.8-fold.
- **Speed/quality:** restricted angular search — *done* (`min_angle_to_z`).
- **Quality:** missing wedge from the actual tilt angles (`.tlt`/`.mdoc`) as a
  **slice-wise wedge** — *done* (`--wedge slices`).
- **Quality/versatility:** missing wedge **estimated from the tomogram's power
  spectrum** — *done* (`cyltrace wedge`, `cyltrace.wedge_estimate`); see
  below.
- **Quality (candidate):** valid-region normalization at the volume border
  instead of periodic wrap.
- **Quality (candidate):** Multiple Hypothesis Tracing.
- **Versatility:** headless CLI — *done* (`cyltrace correlate`, `cyltrace trace`,
  both in one go with `cyltrace run`; `--species` presets in `cyltrace.presets`).

Step 2 is a greedy sequential algorithm, so its GPU speed-up will come from
batching the similarity evaluation inside each cone, not from multi-GPU.
Multi-GPU matters mainly for step 1.
