# Code review walkthrough — progress

SJR is reading the Claude-written code one file or function at a time, to
understand and trust every line. Format: Claude explains a chunk line by line
(with line links), flags anything questionable, and SJR asks questions or
edits comments and docstrings as we go. Claude does not change code unless
asked.

## Order

1. `trace.py` — part 1 (setup, cone) ✅ · part 2 (tracing loop) ✅ · part 3 (`lines_to_spatial_graph`) ⏭ **next**
2. `io/amira.py` — `.am` lattices, spatial graphs, orientation-code decoding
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

## Open flags from the review (not yet acted on)

1. **`min_distance = 0` → duplicate lines.** Nothing is excluded, so every
   above-threshold voxel re-traces the same filament (synthetic test: 31 lines
   vs 1 at min distance 2). Reference runs all use min distance > 0. Question
   for SJR/Amira: does Amira produce duplicates at min distance 0?
2. **Border:** a line stops only when the *whole* cone is outside the volume;
   a partly-outside cone continues with the inside candidates. Notes say "when
   the cone leaves the volume" — interpretation not separately tested.
3. ~~`trace_lines` fails on CUDA tensors~~ — fixed by SJR (`torch.as_tensor`
   instead of `np.asarray`). SJR also made `validate()` report every invalid
   parameter at once.
4. Minor: redundant list comprehension at `_trace_from` (`neighbour_q`);
   per-step GPU syncs cost speed only.

## Resuming

Ask Claude to read this file and continue with `trace.py` part 3
(`lines_to_spatial_graph`), then `io/amira.py`. Update this file at the end
of each part.
