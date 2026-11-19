# Code review walkthrough — progress

SJR is reading the Claude-written code one file or function at a time, to
understand and trust every line. Format: Claude explains a chunk line by line
(with line links), flags anything questionable, and SJR asks questions or
edits comments and docstrings as we go. Claude does not change code unless
asked.

## Order

1. `trace.py` — part 1 (setup, cone) ✅ · part 2 (tracing loop) ✅ · part 3 (`lines_to_spatial_graph`) ✅
2. `io/amira.py` ⏭ **next** — `.am` lattices, spatial graphs, orientation-code decoding
3. `evaluate.py` — FPR/FNR point matching (what "validated" means)
4. `cli.py` — `trace` command (wires 1–3 together)
5. `correlate.py` → `wedge.py` → `wedge_estimate.py` (step 1)
6. Rest of `cli.py`; each module's tests after the module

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

1. **Decide how much Amira compatibility to protect.** We needed Amira-like
   structures to read and write test files and to show we had reproduced
   Amira's behaviour. Now that both steps are validated, the library can
   probably use whatever internal representation is fast, elegant and
   convenient (e.g. instead of `SpatialGraph` as the tracer's output), with
   conversion to and from Amira formats kept for validation, tests and users
   who want `.am` files. Decide what stays Amira-shaped (file I/O, the CLI's
   output formats?) and what can change. **Next to discuss.**
2. **Amira load check (SJR, low priority — Amira compatibility is not
   critical):** open a cyltrace empty graph (`define VERTEX 0`) and a one-line
   graph in Amira. Confirms the writer and whether Amira accepts empty graphs.

## Resuming

Ask Claude to read this file and continue with `io/amira.py`
(lattice I/O, spatial graphs, orientation decoding). Update this file at the end
of each part.
