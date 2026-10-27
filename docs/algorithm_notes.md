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

- Template: solid (actin, IF) or hollow (MT) cylinder of given length and
  radii, embedded in a cylindrical background mask of `mask radius` [Help, Weber Fig. 1].
- Orientations uniformly sample the **half sphere**; angular sampling 5° gives
  ~850 orientations [Weber §2.3, Help].
- Templates are rasterized at 2× sampling, then binned by 2 to avoid aliasing
  [Weber §2.3].
- Missing wedge: template → Fourier space, zero the missing wedge (single-axis)
  or pyramid (dual-axis), → real space; then normalized [Weber §2.3, Help].
  Amira asks only for min/max tilt and the tilt axis (a solid wedge).
- To limit boundary artifacts, the template is computed longer (100 nm in
  Weber) and the border cut before normalization [Weber §2.3]. **OPEN**: how
  much longer than `Cylinder Length`.
- Score: fast local normalized CC (Roseman 2003), normalized per voxel; CC = 0
  where the local std < `Threshold` (default 1e-5) [Help].
- Outputs: max CC per voxel (float, or **byte**) and argmax orientation
  (uint32 if float, **ushort** if byte) [Help].
- Fourier-space computation with periodic boundaries → artifacts within half a
  template of the edge [Manual §3.8.1.5].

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

1. **Byte scale of CC.** Weber's 0.27 / 0.18 × 255 = 68.9 / 45.9 matches the
   tutorial's 68 / 45 → byte ≈ CC × 255 (rounding, clipping unverified).
   Matters for step 1, not for tracing Amira fields.
2. ~~Direction coefficient scaling~~ — resolved: k = 1/(π·w)², verified at
   w = 0.1, 0.3, 0.5.
3. **Minimum distance during continuation** — implemented as blocking; unverified.
4. **Minimum length**: curved or chord? All reference lines are far above the
   threshold; we use curved length.
5. **φ/θ definitions** in Amira's output statistics: Rigort p.138 has φ from the
   Y (tilt) axis in XY [0, 180] and θ from the XY plane; Notion notes have θ
   from the Z axis. Check against Amira's statistics XML before exporting them.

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

## Planned deviations from Amira (project goals)

- **Speed:** multi-GPU correlation; cache rotated cylinder templates.
- **Speed/quality:** optional restriction of the angular search (e.g. skip
  orientations near the Z axis).
- **Quality:** missing-wedge model from the actual tilt angles (`.mdoc`, or
  estimated from the power spectrum), using a **slice-wise wedge** (one plane
  per tilt) rather than a solid wedge.
- **Quality (candidate):** Multiple Hypothesis Tracing.
- **Versatility:** headless CLI; no GUI dependency.

Step 2 is a greedy sequential algorithm, so its GPU speed-up will come from
batching the similarity evaluation inside each cone, not from multi-GPU.
Multi-GPU matters mainly for step 1.
