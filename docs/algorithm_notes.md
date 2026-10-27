# Algorithm notes

Sources: Rigort et al. 2012 (JSB 177:135, "the paper"), Amira User's Guide §3.8
("the manual"), and SJR's Notion pages *Segmenting Filaments in Amira* and
*Running Amira Filament Tracing*. Page numbers refer to the paper.

Anything marked **OPEN** is not specified by the sources and must not be
guessed in code — resolve it against Amira reference outputs or flag it as a
documented choice.

---

## Step 1 — Cylinder correlation (template matching)

- Template: solid (actin, IF) or hollow (MT) cylinder of given length and
  radius, inside a cylindrical mask of `mask radius` (p.137; manual §3.8.1.2).
- Score: local cross-correlation normalized to [-1, 1] (Roseman 2003 fast local
  CC), with missing-wedge correction of the template (Böhm et al. 2000) (p.137).
- Outputs per voxel: max CC over orientations (**correlation field**) and the
  argmax template axis (**orientation field**) (p.137; manual §3.8.1).
- Negative CC is set to 0 before tracing (p.137).
- Amira computes in Fourier space with periodic boundaries → artifacts within
  half a template length of the volume edge (manual §3.8.1.5).

## Step 2 — Tracing (the paper's §3.2)

Similarity of candidate voxel `x` to current base point `x0`:

    S(x, x0) = CC(x) · C(x, x0) · L(x, x0) · D(x, x0)                 (1)

    C = exp(-(β(x0) - γ(x))² / σ_C²)     co-circularity
    L = exp(-(β(x0) + γ(x))² / σ_L²)     linearity
    D = exp(-‖x - x0‖²     / σ_D²)       distance                     (2)

`β(x0)`, `γ(x)`: angles between the vector `x - x0` and the orientation-field
axis at `x0` and at `x` respectively (Fig. 2B).
(The PDF text extraction drops the minus signs; they are restored above.)

Search cone (base `x0`, direction `d`, height `h`, opening angle `α`), derived
from requiring `D > t1` and `L > t1` with β = α/2, γ = 0:

    h² ≤ -σ_D² log(t1)                                                (4)
    α² ≤ -4 σ_L² log(t1)                                              (5)

Procedure (p.138):
1. Sort voxels by CC descending. Seed = highest-CC voxel not yet masked.
2. Trace forward and backward from the seed along ± orientation at the seed.
3. Each step: move to the voxel in the cone with max `S(x, x0)`; stop when no
   voxel has `S > t1`.
4. After a line ends, add its volume to a binary mask; next seed is the next
   highest CC.
5. Stop when the next seed's CC < `t2`.

Output: per line, an ordered point sequence (polyline centerline).

Paper's actin values (p.142): σ_C = 0.05π, σ_L = 0.3π, σ_D = 40 nm.
σ_L is the most sensitive parameter. `t1` controls line length; `t2` controls
line count.

### Amira's exposed parameters (manual §3.8.2; SJR standard actin settings)

| Amira port | Manual (MT) | SJR actin | Likely paper equivalent |
|---|---|---|---|
| Minimum Seed Correlation | 68 | 0.8 × field max | `t2` (**OPEN**: scale) |
| Minimum Continuation Quality | 45 | 0.7 × field max | `t1` (**OPEN**: scale) |
| Direction Coefficient | 0.3 | 0.3 | σ_L / π? (**OPEN**) |
| Search Cone Length | 500 Å | 100 nm | `h` (**OPEN**: σ_D derived?) |
| Search Cone Angle | 37° | 37° | `α` (**OPEN**: full or half angle?) |
| Minimum Step Size (%) | 10 | 10 | **OPEN**: not in paper |
| Minimum Distance | 140 Å | 10 nm | mask radius in step 4? (**OPEN**) |
| Minimum Length | 0 | 70 nm | post-filter on line length (**OPEN**: curved or chord) |

## OPEN questions for step 2

1. **CC scale.** The paper says [-1, 1]; Amira thresholds such as 68/45 suggest
   a ×100 scale. Check the exported correlation field's range.
2. **Orientation field encoding.** Unit 3-vector? Angles? Sign convention? It is
   an undirected axis, so β/γ must be computed sign-invariantly or with the
   vector flipped to agree with the trace direction — the paper doesn't say which.
3. **Parameter mapping** from Amira ports to σ_C, σ_L, σ_D, t1, t2 (table above).
   Nothing exposes σ_C in Amira.
4. **Candidate set.** Voxel centres only, or sub-voxel? What does "Minimum Step
   Size (%)" exclude — candidates closer than 10 % of cone length?
5. **Mask geometry** after a line is traced (radius; does it block seeds only,
   or also continuation?).
6. **Coordinate convention** of the Spatial Graph points (physical units,
   origin, voxel centre vs corner).
7. **φ/θ definitions** for output statistics: the paper (p.138) uses φ from the
   Y (tilt) axis in the XY plane [0, 180] and θ from the XY plane; the Notion
   notes describe θ relative to the Z axis. Confirm against Amira's statistics
   spreadsheet.

### Evidence from `data/amira_reference/microtubules_tutorial` (2026-10-27)

Observations only — these narrow the OPEN items but do not close them.

- **Units (confirmed by SJR):** the tutorial tomogram's pixel size is wrong by
  10×: files say 11.78 nm/voxel, truth is 1.178 nm (11.78 Å). Amira computed in
  file units, so scale all tutorial `.am` coordinates/lengths by 0.1 for nm;
  `params.md` there is already converted. Grid: 200 × 200 × 160, isotropic.
  `synapse_mts_p12` units are correct (2.5 nm/voxel, 204 × 405 × 117).
- **Correlation field (OPEN 1):** stored as `byte`; range 0–124 here, one voxel
  = 0. Seed 68 / continuation 45 are on this byte scale. Mapping from CC in
  [-1, 1] to byte is unknown.
- **Orientation field (OPEN 2):** stored as `ushort`. Splitting into bytes:
  low byte ∈ {0, 5, …, 175} (5° steps, matching angular sampling 5); high byte
  ∈ 0–180 with irregular steps. Looks like two packed angles in degrees, but
  which is θ/φ and the axis convention are unverified. Voxels with CC = 0 hold
  20480 (hi 80, lo 0).
- **Spatial graph:** 15 edges, 30 vertices, 270 points; each point also stores
  `ContinuationQuality` (byte-scale values like 45.8, 55.7). Points in the
  first edge sit exactly on voxel centres (origin 395 + k·11.78), with
  consecutive steps of (4, 3, 3) voxels ≈ 69 Å — relevant to OPEN 4.
  Edge attributes include `OrientationTheta`, `OrientationPhi`,
  `CurvedLength`, `ChordLength` (relevant to OPEN 7).

---

## Planned deviations from Amira (project goals)

- **Speed:** multi-GPU correlation; cache rotated cylinder templates.
- **Speed/quality:** optional restriction of the angular search (e.g. skip
  orientations near the Z axis).
- **Quality:** missing-wedge model from the actual tilt angles (`.mdoc`, or
  estimated from the power spectrum), using a **slice-wise wedge** (one plane
  per tilt) rather than a solid wedge.
- **Versatility:** headless CLI; no GUI dependency.

Step 2 is a greedy sequential algorithm, so its GPU speed-up will come from
batching the similarity evaluation inside each cone, not from multi-GPU.
Multi-GPU matters mainly for step 1.
