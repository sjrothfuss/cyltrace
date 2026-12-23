# ISSUES

Problems found while running cyltrace on real data. Each entry has the evidence, the cause as far as it is known, and a workaround. Fix one, then mark it **Fixed** with the commit; don't delete it.

---

## 1. CC far above 1 on sparse inputs such as easymode segmentations (float32 round-off in the local variance)

**Status:** **Fixed** 2026-12-23 in the commit "correlate: automatic local-std cutoff" (possible fix 2 below): CC is 0 where the local std is below 1 % of the volume's std, `--min-std` is gone, and CC > 1 gives a warning. Checked against float64 on the CPU for 8 of 843 orientations (P74, P58): max CC 0.70 and 0.63 as in float64, CC error at most 0.02, no voxel with true CC > 0.3 zeroed. Full GPU runs (843 orientations, 2026-12-23): max CC 0.893 (P74) and 0.896 (P58), same lines as with the manual threshold. Found 2026-11-30 in the first field trial (IsoNet2 Super Crops of Great Fourteen P74, P58 and Position_8). Run dir: `/data4gpu/spencer_4/synaptic_actin/isonet2_segmentation_trial/`.

**Symptom.** `cyltrace correlate` on easymode actin predictions (uint16, values 0–254, 99.4% zeros) reports `max CC 9.973` (P74) and `max CC 23.347` (P58). A normalised correlation coefficient must lie in [−1, 1]. In the byte field, every such voxel saturates at 255, so it passes any seed threshold and seeds spurious lines.

**Evidence (P74, `--float`, 50 nm × r 4 nm cylinder, mask r 7 nm, no wedge):**
- 796 voxels have CC > 1 and 170 have CC > 2.
- Most sit where the segmentation is empty: the local std over an 11³ box is 0 at the median and 0.04 at the 90th percentile.
- Dense tomogram inputs are not affected: the same crops correlated directly give a max CC of 0.74–0.92.

**Cause.** In `_correlate_block` (`src/cyltrace/correlate.py`, ~L440–472), the local variance under the mask is computed in float32 as `E[x²] − E[x]²`, with both terms from FFT convolutions (`f_img2 * f_mask`, `f_img * f_mask`).
- **Cancellation.** In an all-zero region the true variance is 0. The two FFT results carry round-off proportional to the total energy of the block, which is large because nearby voxels are up to 254. The difference is therefore round-off of order 1e-4 in standardised units.
- **Threshold too small.** The default `std_threshold` is 1e-5 in input units, so `var_threshold = (1e-5 / std)²` is ~1e-12 after standardisation (global std ≈ 10). It cannot catch this. The `max(var_threshold, 1e-12)` floor doesn't either.
- **Result.** `cc = numerator / (n_mask · sqrt(local_var))` divides one round-off term by the square root of another and can come out at any size.

**Workaround (used in the trial).** Pass `--min-std 0.1` (named `--threshold` at the time), which is in input units. On P74 this removes every CC > 1 (max CC 0.893). It zeroes only voxels whose mask neighbourhood is essentially empty: 2,097 of 95,533 voxels above the seed level (CC > 0.416) were lost, and those were the artefacts.

**Possible fixes, for whoever picks this up:**
1. Compute the local mean and variance FFTs (or the whole block) in float64. This costs memory; check the ~62 B/voxel budget in `_estimate_block_bytes`/tiling.
2. Make the threshold relative, e.g. zero CC where `local_var < eps · mean(local_var)` or `< eps` times the global variance, rather than an absolute input-unit std.
3. Subtract a smoothed local mean before squaring, or reduce the dynamic range some other way, so `E[x²]` and `E[x]²` are not large and nearly equal.
4. As a guard, warn (or fail) when `max CC > 1 + 1e-3`, and clamp to [−1, 1] before the byte conversion. Clamping alone would hide the bug, so pair it with a warning.

**Tests to add:**
- A sparse synthetic volume, e.g. a few bright cylinders in zeros with values up to 255. Assert `|CC| ≤ 1` everywhere and that the cylinders still score highest.
- Check whether Amira itself shows this on `data/amira_reference/easymode_actin_ltp_p26`. Its input is sparse too, but it is sbyte 0–127 with a mask applied before tracing.

---

## 2. Notes from the same trial (not bugs; possibly worth documenting)

- **Header origin is used.** `correlate` takes the MRC header origin into the `.am` BoundingBox, so traced coordinates are in full-volume Ångström when the input is an IMOD-style subvolume (origin = start × pixel). easymode output has origin 0, so traces of a crop and of its easymode map end up in different coordinate systems. The README doesn't say which convention is used; document it.
- **Seed thresholds relative to the field max are fragile.** "0.8 × field max" (SJR actin) depends on one voxel. On IsoNet2 maps with `--wedge none`, the max comes from residual missing-wedge streaks along Z, so P74 traced 12 lines, all near-vertical. With `--wedge slices` it traced 146 lines, almost all in-plane. A percentile-based or masked-field seed threshold might be more robust; this is a workflow question, not a code bug.

---

## 3. Amira asks for units on every `.am` written from an MRC input (`Coordinates "Angstrom"` is not an Amira unit)

**Status:** **Fixed** in cb9eae5 (closed 2026-12-16). Since that commit the CLI works in nm and writes every `.am` with `Coordinates "nm"`, the unit Amira's own files use. Amira accepts `"nm"` and `"Ångstrom"` but not `"Angstrom"` (SJR, 2026-12-16). The latin-1 `"Å"` label proposed below was therefore not needed. Found 2026-12-01 when loading the trial's traces in Amira (screenshot: `/data4gpu/spencer_4/synaptic_actin/reference_material/Pasted 2026-12-01 at 09.57.46.tiff`).

**Symptom.** When a cyltrace graph is opened (e.g. `isonet2_segmentation_trial/traces/Position_8_easymode.CorrelationLines.am`), Amira shows a "Units Editor" box: *"No units found in <file>. Use: nanometer [nm]"*. It appears for every file, so the user has to pick a unit by hand each time.

**Cause.** `cli.py` `_read_volume` (line ~275) labels MRC-derived lattices `AmiraLattice(data, bbox, "Angstrom")`. `write_lattice` and `write_spatial_graph` then emit `Units { Coordinates "Angstrom" }`. Amira doesn't recognise that string and treats the file as unit-less.
- Amira's own files in `data/amira_reference/` use `Coordinates "nm"` (`MicrotubuleExample.CorrelationLines.am`, `actin_p74/P74_psd_crop.CorrelationField.am`, `easymode_actin_ltp_p26/...CorrelationLines.am`).
- Every unit in the tests is `"nm"`, so this path was never checked against Amira.
- Files read from `.am` keep their own units and are not affected.

**Fix (verified in Amira, 2026-12-01).** Write `Coordinates "Å"`, latin-1 encoded (byte 0xC5). Coordinates stay in Å, unchanged.
- Test files differing only in that byte (`isonet2_segmentation_trial/for_amira_20261201/unitstest_*`):
  - The latin-1 file opens with no dialog.
  - The UTF-8 file (0xC3 0x85) still brings up the dialog.
  - Once loaded, both graphs look identical and overlay the tomogram.
- `write_spatial_graph` and `write_lattice` already encode as latin-1, so the fix is only the label. Use `"Å"` in `cli.py` `_read_volume` instead of `"Angstrom"`.
- Keep the encoding latin-1. Check that the reader decodes 0xC5 back to `"Å"`.
- Accept `"Angstrom"` as an alias on read, so existing files still round-trip.
- Add a test that pins the emitted bytes (`Coordinates "\xc5"`). Update the README line "Angstrom for .mrc" if needed.
- Not needed: converting to nm.

**Workaround.** In the dialog, choose "ångström [Å]" (at the bottom of the list).
Or replace the label in existing files: `sed -i 's/Coordinates "Angstrom"/Coordinates "\xc5"/' file.am` (GNU sed). The traces then line up with the tomogram (confirmed by the user, 2026-12-01). The dialog only relabels the numbers: Position_8 shows 2786…8947 either way.

Downstream files built with the same convention (`isonet2_segmentation_trial/sta/20261130-analyze_scores.py`, `units="Angstrom"`) have the same problem. They should follow whatever unit string is adopted here.

---

## 4. Help text needs an edit for grammar and word choice (task, not a bug)

**Status:** open. Added 2026-12-16 for SJR to do by hand.

**What.** Reword the `--help` text of `wedge`, `correlate`, `trace` and `run` for grammar and word choice. The behaviour is settled: options are grouped as top-level options, *template*, *missing wedge*, *tracing* and *advanced* (commit 0acbdc7).

**Where.** `src/cyltrace/cli.py`: each command's `description=` and the `help=` strings in the `_add_*` helpers, which `run` shares with `correlate` and `trace`. `tests/test_cli.py::test_help_groups_options` checks only group titles and which options sit in which group, so rewording won't break it. Check the result with `cyltrace <command> --help`.
