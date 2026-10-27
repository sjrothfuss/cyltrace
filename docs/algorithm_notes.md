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

### What Amira implements [Weber §2.3, Help]

Weber's version drops Rigort's co-circularity and distance terms:

    S(p, p_c) = C(p_c) · L(p, p_c)
    L(p, p_c) = exp(-(β + γ) / w_o²)        ← as printed in Weber

- `p`: current last point on the line; `p_c`: candidate voxel in the search cone.
- `C(p_c)`: correlation at the candidate.
- `β`, `γ`: angles between `p - p_c` and the template orientation at `p` and `p_c`.
- `w_o`: **Direction coefficient** (larger → follows curves more easily).

Procedure:
1. Seeds: every voxel with correlation > `C_min` (**Minimum seed correlation**).
   Rigort processes seeds in descending correlation order.
2. From a seed, trace in both directions along the seed's orientation.
3. Each step: candidates are voxels in a cone with apex `p`, axis along the
   current direction, length `d` (**Search cone Length** = *maximum step*), and
   **full** aperture **Angle**. Candidates closer than **Minimum step size** %
   × `d` are skipped (Weber: "at least 5 nm" with d = 50 nm → 10 %).
4. Move to the candidate with max `S`. Stop when no candidate has
   `S > S_min` (**Minimum continuation quality**). For a straight continuation
   (β = γ = 0, L = 1) that reduces to `C > S_min` [Help].
5. **Minimum distance**: new lines are not traced inside cylinders of this
   radius around existing lines [Help].
6. **Minimum length**: shorter lines are dropped [Help].
7. Per-point `S` is stored as `ContinuationQuality` in the spatial graph [Help].

Help notes that Linux and Windows give slightly different results.
Help also lists a **Multiple Hypothesis Tracing** option (Friman et al. 2010):
look ahead over a search tree and pick the step with the best average
continuation quality. Not used in our reference data, but a candidate
improvement later.

### Rigort's fuller formulation (for reference)

    S = CC(x) · C · L · D
    C = exp(-(β - γ)² / σ_C²),  L = exp(-(β + γ)² / σ_L²),  D = exp(-‖x - x0‖² / σ_D²)

with cone height `h² ≤ -σ_D² log t1` and opening angle `α² ≤ -4σ_L² log t1`.
Rigort's actin values: σ_C = 0.05π, σ_L = 0.3π, σ_D = 40 nm. After each line,
its volume is added to a mask; tracing ends when the next seed's CC < `t2`.

### Parameter mapping

| Amira port | Weber symbol | Weber value (MT) | Tutorial | SJR actin |
|---|---|---|---|---|
| Minimum seed correlation | C_min | 0.27–0.33 | 68 | 0.8 × field max |
| Minimum continuation quality | S_min | 0.18 | 45 | 0.7 × field max |
| Direction coefficient | w_o | 0.3 | 0.3 | 0.3 |
| Search cone Length | d (max step) | 50 nm | 50 nm | 100 nm |
| Search cone Angle (full) | — | — | 37° | 37° |
| Minimum step size (%) | — | 10 % (5 nm) | 10 | 10 |
| Minimum distance | — | — | 14 nm | 10 nm |
| Minimum length | — | — | 0 | 70 nm |

## OPEN questions for step 2

1. **Byte scale of CC.** Weber's 0.27 / 0.18 × 255 = 68.9 / 45.9, matching
   the tutorial's 68 / 45 — strong evidence that byte ≈ CC × 255. Verify
   (rounding? negative CC clipped to 0?).
2. **Orientation encoding.** Packed `ushort`; decode the two angles and their
   axis convention.
3. **Form of L.** Weber prints `exp(-(β+γ)/w_o²)`; Rigort uses `(β+γ)²`. Also,
   are the angles in radians? And how is the undirected orientation axis signed
   (|cos| folding, or flipped to agree with the trace direction)?
   Testable: recompute `S` at Amira's traced points and compare with the stored
   `ContinuationQuality`.
4. **Candidate set.** Voxel centres only (supported by evidence below)? Cone
   membership measured from `p` to voxel centres?
5. **Minimum distance semantics.** Does it block seeds only, continuation too,
   or both? Is the exclusion volume built from line segments or from points?
6. **Seed order and both-direction joining.** Descending CC [Rigort]? How are
   the forward and backward halves joined?
7. **Minimum length**: curved or chord length?
8. **φ/θ definitions** in the output statistics: Rigort p.138 has φ from the Y
   (tilt) axis in XY [0, 180] and θ from the XY plane; Notion notes have θ from
   the Z axis. Check against Amira's statistics XML.

### Evidence from reference data (2026-10-27)

Observations only — these narrow the OPEN items but do not close them.

- **Units (confirmed by SJR):** the tutorial tomogram's pixel size is wrong by
  10×: files say 11.78 nm/voxel, truth is 1.178 nm (11.78 Å). Amira computed in
  file units, so scale all tutorial `.am` coordinates/lengths by 0.1 for nm;
  `params.md` there is already converted. Grid: 200 × 200 × 160, isotropic.
  `synapse_mts_p12` units are correct (2.5 nm/voxel, 204 × 405 × 117).
- **Correlation field (OPEN 1):** `byte`; range 0–124 (tutorial), 0–126
  (synapse).
- **Orientation field (OPEN 2):** `ushort`. Low byte ∈ {0, 5, …, 175} (5°
  steps, matching angular sampling 5); high byte ∈ 0–180 with irregular steps.
  844 distinct codes in the tutorial, matching Weber's "~850 orientations".
  Voxels with CC = 0 hold 20480 (hi 80, lo 0).
- **Spatial graph:** tutorial has 15 edges, 30 vertices, 270 points; each
  point stores `ContinuationQuality` (e.g. 45.8, 55.7 — not integers, so S is
  computed in float). Points in the first edge sit exactly on voxel centres
  (origin 395 + k·11.78) with steps of (4, 3, 3) voxels ≈ 6.9 nm, within the
  5–50 nm step range (OPEN 4). Edge attributes include `OrientationTheta`,
  `OrientationPhi`, `CurvedLength`, `ChordLength` (OPEN 7, 8).
- **Input:** `input.am` = `input.mrc` reinterpreted as uint8, for both datasets.

---

## Output formats

- Validation: write Amira spatial graph `.am` (ASCII) for side-by-side
  inspection in Amira.
- Final: cryoCAT motive list (`cryocat.core.cryomotl.Motl`) and/or a point
  cloud (cryoCAT reads plain-text xyz via `np.loadtxt`, e.g.
  `surfsamp.load_shapes_as_point_cloud`).
- `.am` I/O is in-house: no reader exists in teamtomo/cryoCAT; `ahds` (PyPI)
  fails to build on Python 3.12 and doesn't cover spatial graphs;
  `strawlab/py_amira_file_reader` (last commit 2016) only recognizes AmiraMesh
  2.0/2.1 headers (ours are 3.0), reads binary data as uint8 only (our
  orientation field is ushort), assumes a single 3-D `define` (spatial graphs
  have VERTEX/EDGE/POINT), uses `np.fromstring` (removed in NumPy 2), has no
  writer, and states no license for its code.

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
