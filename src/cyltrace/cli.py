"""Command-line interface: ``cyltrace <command> ...``.

Commands: ``wedge`` (estimate the missing wedge), ``correlate`` (step 1),
``trace`` (step 2) and ``run`` (correlate, then trace its output).
"""

from __future__ import annotations

import argparse
import contextlib
import sys
import time
from pathlib import Path

import numpy as np

from cyltrace.correlate import (
    CylinderTemplate,
    cylinder_correlation,
    orientation_code_table,
    template_half_width,
)
from cyltrace.downsample import InputGrid, downsample, downsample_mask
from cyltrace.io.amira import (
    ANGSTROM_PER_UNIT,
    AmiraLattice,
    read_label,
    read_lattice,
    write_lattice,
    write_spatial_graph,
)
from cyltrace.io.mrc import detect_byte_sign, read_mrc, write_mrc
from cyltrace.io.star import write_lines_star
from cyltrace.presets import SPECIES_PRESETS
from cyltrace.trace import (
    TraceParameters,
    lines_to_label_volume,
    lines_to_spatial_graph,
    trace_lines,
)
from cyltrace.wedge import MissingWedge, read_tilt_angles


HAROLD_PURPLE = "#6B3FA0"  # PURPLE in docs/logo/make_logo.py


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cyltrace", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    _add_wedge_parser(sub)
    _add_correlate_parser(sub)
    _add_trace_parser(sub)
    _add_run_parser(sub)
    args = parser.parse_args(argv)
    return args.func(args)


def _add_correlate_parser(sub) -> None:
    p = sub.add_parser(
        "correlate",
        help="Cylinder correlation of a tomogram (Amira Cylinder Correlation).",
        description=(
            "Correlate a tomogram with a solid or hollow cylinder at all "
            "half-sphere orientations and write <prefix>_CorrelationField.mrc "
            "(255 x CC) and <prefix>_OrientationField.mrc (Amira's orientation "
            "codes). Lengths are in nm, converted to voxels with the input's "
            "pixel size (from its header, or --angpix)."
        ),
    )
    p.add_argument("input", help="Tomogram, .am or .mrc")
    _add_prefix_arg(p)
    _add_species_arg(p)
    _add_angpix_arg(p, "the input's")
    _add_correlate_options(p)
    _add_device_arg(p)
    _add_template_args(p)
    _add_wedge_args(p)
    advanced = _add_advanced_group(p)
    _add_amira_arg(advanced, "the correlation and orientation fields")
    _add_correlate_advanced(advanced)
    p.set_defaults(func=_run_correlate)


def _add_prefix_arg(p, default: str = "the input's path without its extension") -> None:
    p.add_argument(
        "-o",
        "--output-prefix",
        help=f"Output prefix (default: {default})",
    )


def _add_species_arg(p) -> None:
    p.add_argument(
        "--species",
        choices=sorted(SPECIES_PRESETS),
        help="Use this species' preset template and tracing parameters (see "
        "cyltrace.presets); any of them given explicitly overrides the preset",
    )


def _add_angpix_arg(p, whose: str) -> None:
    p.add_argument(
        "--angpix",
        type=float,
        metavar="ANGSTROM",
        help=f"Pixel size in Angstrom, replacing {whose} header value (for a "
        "missing or wrong one); the outputs' headers get it",
    )


def _add_amira_arg(p, what: str) -> None:
    p.add_argument(
        "--amira",
        action="store_true",
        help=f"Also write {what} (Amira .am)",
    )


def _add_device_arg(p) -> None:
    p.add_argument(
        "--device",
        help="Comma-separated GPU indices, e.g. 0,1; -1 for CPU (default: all "
        "GPUs, or the CPU if there are none)",
    )


def _add_advanced_group(p):
    return p.add_argument_group("advanced", "Rarely needed.")


_PRESET_NOTE = (
    "All optional with --species, which sets them; any given overrides the preset."
)


def _add_correlate_options(p) -> None:
    """Top-level correlate options (shared by correlate and run)."""
    p.add_argument(
        "--contrast",
        choices=["bright", "dark"],
        default="bright",
        help="bright on dark (default; use for segmentations) or dark on bright "
        "(e.g. raw tomograms)",
    )
    p.add_argument(
        "--mask",
        metavar="MRC",
        help="Binary exclusion mask (e.g. 0/1), same shape as the input: CC "
        "is 0 where the mask is set, i.e. above the middle of its value range "
        "(nonzero for byte masks). "
        "Label maps with several values are not supported: binarize them "
        "first. Entirely masked tiles are skipped, and the computation is "
        "cropped to the unmasked region where that is cheaper",
    )


def _add_template_args(p) -> None:
    """Template option group (shared by correlate and run)."""
    g = p.add_argument_group("template", f"Cylinder geometry, nm. {_PRESET_NOTE}")
    preset = " (required without --species)"
    g.add_argument("--length", type=float, help="Cylinder length" + preset)
    g.add_argument("--outer-radius", type=float, help="Outer cylinder radius" + preset)
    g.add_argument(
        "--inner-radius",
        type=float,
        help="Inner radius (hollow cylinder); default 0 (solid) or the preset",
    )
    g.add_argument("--mask-radius", type=float, help="Mask cylinder radius" + preset)


def _add_wedge_args(p) -> None:
    """Missing-wedge option group (shared by correlate and run)."""
    g = p.add_argument_group("missing wedge")
    g.add_argument(
        "--wedge",
        choices=["none", "solid", "slices", "estimate"],
        help="Missing-wedge correction: none, solid (Amira), slices (one "
        "Fourier plane per tilt; needs --tilt-angles) or estimate (measure "
        "axis, elevation and angles from the power spectrum as in 'cyltrace "
        "wedge', then slices, or solid if no angles are resolved; excludes the "
        "other wedge options). Default: slices with --tilt-angles, solid with "
        "--tilt-range, else estimate. Use none for segmentations and other "
        "inputs without a missing wedge",
    )
    g.add_argument(
        "--estimate-from",
        metavar="TOMOGRAM",
        help="With --wedge estimate: measure the wedge on this tomogram "
        "instead of the input, e.g. the raw reconstruction of a denoised or "
        "cropped input (denoising hides the individual tilts)",
    )
    g.add_argument(
        "--tilt-angles",
        help="Tilt angles: IMOD .tlt (preferred) or SerialEM .mdoc",
    )
    g.add_argument(
        "--tilt-range",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        help="Tilt range in degrees for --wedge solid without --tilt-angles",
    )
    g.add_argument(
        "--tilt-axis",
        choices=["y", "x", "xy"],
        help="Tilt axis; xy = dual-axis series, same angles about both (default y)",
    )
    g.add_argument(
        "--axis-elevation",
        type=float,
        help="Tilt-axis elevation towards +z, degrees (IMOD XAXISTILT; "
        "cyltrace wedge measures it; default 0)",
    )


def _add_correlate_advanced(g) -> None:
    """Advanced correlate options (shared by correlate and run)."""
    g.add_argument(
        "--angular-sampling",
        type=float,
        default=5.0,
        help="Orientation step, degrees (default 5)",
    )
    g.add_argument(
        "--min-angle-to-z",
        type=float,
        default=0.0,
        help="Skip orientations within this angle of z, degrees (default 0)",
    )
    g.add_argument(
        "--tile-size",
        type=int,
        help="Process in cubic tiles of this many voxels to bound GPU memory "
        "(default: from free GPU memory; untiled on the CPU)",
    )
    g.add_argument(
        "--downsample-to",
        type=float,
        metavar="ANGSTROM",
        help="Pixel size to correlate at, for speed; the traced lines are still "
        "written on the input's grid. 0 turns it off. Default: 25 with --species "
        "microtubule, else off",
    )


def _add_wedge_parser(sub) -> None:
    p = sub.add_parser(
        "wedge",
        help="Estimate the missing wedge (tilt axis, angles) from a tomogram.",
        description=(
            "Measure the tilt axis, its elevation, the tilt range and (when "
            "resolved) every tilt angle from the tomogram's power spectrum. "
            "Run it on the full, unfiltered reconstruction; pass the result "
            "to 'cyltrace correlate' for cropped or denoised versions of it."
        ),
    )
    p.add_argument("input", help="Tomogram (.mrc/.rec or .am)")
    p.add_argument(
        "-o", "--output", help="Write the tilt angles (or the range) as a .tlt"
    )
    _add_device_arg(p)
    g = _add_advanced_group(p)
    g.add_argument(
        "--band",
        type=float,
        nargs=2,
        metavar=("LOW", "HIGH"),
        help="Frequency band, cycles/voxel (default: chosen from the data)",
    )
    g.add_argument(
        "--tile-size",
        type=int,
        default=512,
        help="Tile edge in y, x (tiles span the full depth; default 512)",
    )
    p.set_defaults(func=_run_wedge)


def _run_wedge(args) -> int:
    start = time.time()
    with _mapped_volume(args.input) as volume:
        est = _estimate(volume, args.tile_size, args.band, _devices(args.device)[0])

    lo, hi = est.tilt_range
    print(f"tilt axis:       {est.tilt_axis}")
    print(f"axis elevation:  {est.axis_elevation:+.2f} deg")
    print(f"tilt range:      {lo:+.2f} to {hi:+.2f} deg (half-maximum edges)")
    if est.tilt_angles:
        a = est.tilt_angles
        print(f"tilt angles:     {len(a)} resolved, {min(a):+.2f} to {max(a):+.2f} deg")
    else:
        print("tilt angles:     not resolved (use --wedge solid)")
    print(f"band:            {est.band[0]:.3f}-{est.band[1]:.3f} cycles/voxel")
    print(f"time:            {time.time() - start:.1f} s")
    model = "slices" if est.tilt_angles else "solid"
    if args.output:
        values = est.tilt_angles or est.tilt_range
        Path(args.output).write_text("".join(f"{v:8.2f}\n" for v in values))
        tilt = f"--tilt-angles {args.output}"
    else:
        tilt = f"--tilt-range {lo:g} {hi:g}" if model == "solid" else "-o FILE.tlt"
    print(
        f"correlate with:  --wedge {model} {tilt} --tilt-axis {est.tilt_axis} "
        f"--axis-elevation {est.axis_elevation:g}"
    )
    return 0


@contextlib.contextmanager
def _mapped_volume(path: str):
    """Tomogram as an array-like; MRCs are memory-mapped, not read whole."""
    if Path(path).suffix.lower() == ".am":
        yield read_lattice(path).data
        return
    import mrcfile

    with mrcfile.mmap(path, permissive=True) as mrc:
        volume = mrc.data
        if volume is None or volume.ndim != 3:
            raise SystemExit(f"error: {path} is not a 3-D volume")
        if volume.dtype.itemsize == 1:
            sign = _byte_sign(path, mrc.header, volume)
            volume = volume.view(np.uint8 if sign == "unsigned" else np.int8)
        yield volume


def _byte_sign(path: str, header, data) -> str:
    """``detect_byte_sign``, logged (as a warning if it had to guess)."""
    sign, reason, guessed = detect_byte_sign(header, data)
    print(
        f"{'warning: ' if guessed else ''}{path}: byte MRC, read as {sign} ({reason})",
        file=sys.stderr,
    )
    return sign


_NO_WEDGE_HINT = (
    ". To skip missing-wedge correction (e.g. for segmentations or inputs "
    "without a missing wedge), pass --wedge none"
)


def _estimate(volume, tile_size=512, band=None, device="cpu", hint=""):
    """Run ``estimate_wedge``; a failure exits with its message plus ``hint``."""
    from cyltrace.wedge_estimate import estimate_wedge

    try:
        return estimate_wedge(
            volume,
            tile_size=tile_size,
            band=tuple(band) if band else None,
            device=device,
        )
    except ValueError as err:
        raise SystemExit(f"error: {err}{hint}") from None


def _read_volume(
    path: str, angpix: float | None
) -> tuple[np.ndarray, float, np.ndarray]:
    """Read a tomogram, ``.am`` or MRC by extension; the sign of byte MRCs is
    detected and logged.

    Returns:
        ``(data, pixel_size, origin)``: the ``(z, y, x)`` array, the pixel size
        in nm and the centre of voxel 0 ``(x, y, z)`` in nm.
    """
    if Path(path).suffix.lower() == ".am":
        return _read_am(path, angpix)
    import mrcfile

    sign = None
    with mrcfile.mmap(path, permissive=True) as mrc:
        if mrc.data is not None and mrc.data.dtype.itemsize == 1:
            sign = _byte_sign(path, mrc.header, mrc.data)
    try:
        data, voxel, origin = read_mrc(path, sign)
    except ValueError as err:
        raise SystemExit(f"error: {err}") from None
    return data, *_pixel_size_and_origin(path, voxel, origin, angpix)


def _read_am(path: str, angpix: float | None) -> tuple[np.ndarray, float, np.ndarray]:
    """``_read_volume`` for ``.am`` files, converting their unit to nm. Without
    ``angpix``, an unknown unit is an error."""
    lattice = read_lattice(path)
    scale = ANGSTROM_PER_UNIT.get((lattice.units or "").lower())
    if scale is None:
        if angpix is None:
            raise SystemExit(
                f"error: {path}: unknown length unit {lattice.units!r}; pass "
                "--angpix (pixel size in Angstrom)"
            )
        scale = 10.0  # any value: with angpix only origin / voxel size matters
    voxel, origin = lattice.voxel_size * scale / 10, lattice.origin * scale / 10
    return lattice.data, *_pixel_size_and_origin(path, voxel, origin, angpix)


def _pixel_size_and_origin(
    path: str, voxel: np.ndarray, origin: np.ndarray, angpix: float | None
) -> tuple[float, np.ndarray]:
    """Pixel size and origin ``(x, y, z)`` to use, in nm, from the header's.

    The pixel size is ``angpix`` (Angstrom) if given, which keeps the origin's
    position in voxels (0 if the header has no pixel size); otherwise it is the
    header's ``voxel`` ``(x, y, z)``. A missing or anisotropic one is an error
    without ``angpix``; a pixel size of exactly 1 A (a common default for an
    unset header) is a warning.
    """
    if angpix is not None:
        if not angpix > 0:
            raise SystemExit(f"error: --angpix must be positive, got {angpix:g}")
        nm = angpix / 10
        return nm, np.divide(origin, voxel, out=np.zeros(3), where=voxel > 0) * nm
    if not np.all(voxel > 0):
        raise SystemExit(
            f"error: {path} has no pixel size in its header; pass --angpix "
            "(pixel size in Angstrom)"
        )
    if abs(voxel.max() - voxel.min()) > 1e-4 * voxel.max():
        raise SystemExit(
            f"error: {path}: voxel size must be isotropic, got {voxel} nm; pass "
            "--angpix to override"
        )
    if abs(voxel[0] * 10 - 1) < 1e-6:
        print(
            f"warning: {path} has a pixel size of exactly 1 A in its header, "
            "a common default for an unset one; if it is wrong, pass "
            "--angpix (pixel size in Angstrom)",
            file=sys.stderr,
        )
    return float(voxel[0]), origin


def _write_am(
    path: str, data: np.ndarray, nm: float, origin: np.ndarray, label: str | None
) -> None:
    """Write ``(z, y, x)`` data as an Amira lattice, with the arguments of
    ``write_mrc``."""
    last = origin + (np.array(data.shape[::-1]) - 1) * nm  # last voxel (x, y, z)
    bbox = tuple(float(v) for pair in zip(origin, last) for v in pair)
    write_lattice(path, AmiraLattice(data, bbox, "nm"), label)


def _pixel_size_note(nm: float, angpix: float | None) -> str:
    """``"pixel size X A (header)"`` or ``(--angpix)``, for the log."""
    source = "--angpix" if angpix is not None else "header"
    return f"pixel size {nm * 10:.4g} A ({source})"


def _warn_if_implausible(
    lengths: dict[str, float], nm_per_voxel: float, shape, angpix: float | None
) -> None:
    """Warn about lengths (nm) under 1 voxel or longer than the volume: the
    usual sign of a wrong pixel size."""
    for flag, value in lengths.items():
        voxels = value / nm_per_voxel
        if value > 0 and not 1 <= voxels <= max(shape):
            source = "--angpix" if angpix is not None else "the header"
            print(
                f"warning: {flag} {value:g} nm is {voxels:.3g} voxels at "
                f"{nm_per_voxel * 10:.4g} A per voxel (from {source}); check "
                "the pixel size and the value",
                file=sys.stderr,
            )


def _check_template_fits(template: CylinderTemplate, nm_per_voxel: float, shape):
    """Error if the template does not fit the volume's smallest axis: first the
    outer and mask cylinder diameters (often a radius in the wrong unit, or a
    volume thin in z), then the cubic box the correlation needs around the
    template and mask in any orientation."""
    axis = int(np.argmin(shape))  # shape is (z, y, x)
    smallest = (
        f"the volume's smallest axis ({'zyx'[axis]}: {shape[axis]} voxels at "
        f"{nm_per_voxel * 10:.4g} A per voxel)"
    )
    for flag, radius in (
        ("--outer-radius", template.outer_radius),
        ("--mask-radius", template.mask_radius),
    ):
        diameter = 2 * radius / nm_per_voxel
        if diameter > shape[axis]:
            raise SystemExit(
                f"error: {flag} {radius:g} nm gives a {diameter:.4g}-voxel "
                f"diameter, wider than {smallest}; check the radius and the "
                "pixel size"
            )
    box = 2 * template_half_width(template, nm_per_voxel) + 1
    if box > shape[axis]:
        raise SystemExit(
            f"error: the template needs a {box}-voxel box (from --length "
            f"{template.length:g} nm and --mask-radius {template.mask_radius:g} "
            f"nm, in any orientation), larger than {smallest}; shorten "
            "--length, or use a larger volume"
        )


# Automatic downsampling is skipped below this factor: it would save at most half
# of the voxels.
_MIN_AUTO_DOWNSAMPLING = 1.25


def _downsampling_factor(args, nm_per_voxel: float) -> float:
    """Coarse / input voxel size from ``--downsample-to`` or the ``--species``
    preset; 1 for none. Never upsamples."""
    if args.downsample_to is not None:
        if args.downsample_to < 0:
            raise SystemExit(
                f"error: --downsample-to must be >= 0, got {args.downsample_to:g}"
            )
        return max(1.0, args.downsample_to / 10 / nm_per_voxel)
    target = SPECIES_PRESETS[args.species].downsample_to if args.species else None
    factor = target / nm_per_voxel if target else 1.0
    return factor if factor >= _MIN_AUTO_DOWNSAMPLING else 1.0


def _read_exclusion_mask(path: str, shape) -> np.ndarray:
    """Boolean exclusion mask: True above the middle of the mask's value range,
    or, for byte masks (whose sign MRC leaves open), True where nonzero."""
    import mrcfile

    with mrcfile.open(path, permissive=True) as mrc:
        data = np.asarray(mrc.data)
    if data.ndim != 3:
        raise SystemExit(f"error: mask {path} is not a 3-D volume")
    if data.shape != tuple(shape):
        raise SystemExit(
            f"error: mask shape {data.shape} differs from the input {tuple(shape)} "
            "(z, y, x)"
        )
    if data.dtype.itemsize == 1:
        # 0/255 read as signed is 0/-1, which the middle-of-range rule would
        # invert; nonzero is the same either way.
        return data != 0
    if not np.isfinite(data).all():
        raise SystemExit(f"error: mask {path} contains non-finite values")
    lo, hi = float(data.min()), float(data.max())
    return data > lo + 0.5 * (hi - lo)  # constant mask: excludes nothing


def _correlate_wedge(args, volume, device: str) -> MissingWedge | None:
    """Missing wedge for ``correlate``: none, from the arguments, or estimated.

    Resolves an unset ``args.wedge`` in place: slices with ``--tilt-angles``,
    solid with ``--tilt-range``, else estimate.
    """
    explicit = {
        "--tilt-angles": args.tilt_angles,
        "--tilt-range": args.tilt_range,
        "--tilt-axis": args.tilt_axis,
        "--axis-elevation": args.axis_elevation,
    }
    given = [name for name, value in explicit.items() if value is not None]
    if args.wedge is None:  # default: from the tilt information given, else estimate
        if args.tilt_angles:
            args.wedge = "slices"
        elif args.tilt_range:
            args.wedge = "solid"
        else:
            args.wedge = "estimate"
            if given:
                raise SystemExit(
                    f"error: {', '.join(given)} needs --tilt-angles or "
                    "--tilt-range (without them the wedge is estimated)"
                )
    if args.estimate_from and args.wedge != "estimate":
        raise SystemExit("error: --estimate-from needs --wedge estimate")
    if args.wedge == "none":
        return None
    if args.wedge == "estimate":
        if given:
            raise SystemExit(
                f"error: --wedge estimate measures the wedge; drop {', '.join(given)}"
            )
        start = time.time()
        if args.estimate_from:
            with _mapped_volume(args.estimate_from) as source:
                est = _estimate(source, device=device, hint=_NO_WEDGE_HINT)
        else:
            est = _estimate(volume, device=device, hint=_NO_WEDGE_HINT)
        wedge = est.to_wedge()
        print(
            f"Estimated wedge from {args.estimate_from or args.input} in "
            f"{time.time() - start:.1f} s: axis {est.tilt_axis}, elevation "
            f"{est.axis_elevation:+.2f} deg, range {est.tilt_range[0]:+.2f} to "
            f"{est.tilt_range[1]:+.2f} deg, "
            + (
                f"{len(est.tilt_angles)} tilts resolved"
                if est.tilt_angles
                else "tilts not resolved (solid wedge)"
            ),
            file=sys.stderr,
        )
        return wedge
    if args.tilt_angles:
        angles = tuple(float(a) for a in read_tilt_angles(args.tilt_angles))
    elif args.wedge == "solid" and args.tilt_range:
        angles = tuple(args.tilt_range)
    else:
        raise SystemExit(
            "error: --wedge slices needs --tilt-angles; --wedge solid needs "
            "--tilt-angles or --tilt-range"
        )
    return MissingWedge(
        angles, args.tilt_axis or "y", args.wedge, args.axis_elevation or 0.0
    )


def _run_correlate(args) -> int:
    """``cyltrace correlate``."""
    _correlate(args)
    return 0


def _correlate(
    args,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, InputGrid | None]:
    """Correlate and write the fields. Fills ``args.output_prefix`` and unset
    template options (``--species`` preset or defaults) in place.

    Returns:
        ``(corr, codes, pixel_size, origin, grid)``, which ``run`` traces
        directly: the correlation and orientation-code fields, their pixel size
        and origin ``(x, y, z)`` in nm, and the input's grid if it was
        downsampled, else None.
    """
    image, nm, origin = _read_volume(args.input, args.angpix)
    if args.output_prefix is None:
        args.output_prefix = str(Path(args.input).with_suffix(""))
    _apply_species(
        args,
        required=("length", "outer_radius", "mask_radius"),
        defaults={"inner_radius": 0.0},
    )
    _warn_if_implausible(
        {
            "--length": args.length,
            "--outer-radius": args.outer_radius,
            "--mask-radius": args.mask_radius,
        },
        nm,
        image.shape,
        args.angpix,
    )
    template = CylinderTemplate(
        length=args.length,
        outer_radius=args.outer_radius,
        mask_radius=args.mask_radius,
        inner_radius=args.inner_radius,
        contrast=args.contrast,
    )
    factor = _downsampling_factor(args, nm)
    grid = InputGrid(image.shape, factor) if factor > 1 else None
    _check_template_fits(
        template, nm * factor, grid.coarse_shape if grid else image.shape
    )
    devices = _devices(args.device)
    exclude = None
    if args.mask:
        exclude = _read_exclusion_mask(args.mask, image.shape)
        print(
            f"Mask {args.mask}: {exclude.mean():.1%} of voxels excluded",
            file=sys.stderr,
        )
    # Before downsampling: the estimate is validated on full reconstructions.
    wedge = _correlate_wedge(args, image, devices[0])
    print(
        f"Volume {image.shape[::-1]} (x, y, z), "
        f"{_pixel_size_note(nm, args.angpix)}; "
        f"wedge: {wedge.model if wedge else 'none'}"
        + (f" ({min(wedge.tilt_angles):.1f} to {max(wedge.tilt_angles):.1f} deg, "
           f"{len(wedge.tilt_angles)} tilts, axis {wedge.tilt_axis}, "
           f"elevation {wedge.axis_elevation:g})" if wedge else ""),
        file=sys.stderr,
    )  # fmt: skip
    start = time.time()
    if grid:
        origin = origin + grid.to_input(np.zeros(3)) * nm  # centre of coarse voxel 0
        nm *= factor
        image = downsample(image, factor, devices[0])
        if exclude is not None:
            exclude = downsample_mask(exclude, factor, devices[0])
        print(f"Correlating at {nm * 10:.4g} A per voxel", file=sys.stderr)
    from tqdm import tqdm

    # disable=None: no bar unless stderr is a terminal (keeps logs clean).
    # A step is one orientation of one tile.
    bar = tqdm(
        desc="Correlating",
        unit="step",
        colour=HAROLD_PURPLE,
        disable=None,
        file=sys.stderr,
    )

    def report(done: int, total: int) -> None:
        bar.total = total
        bar.update(done - bar.n)

    try:
        result = cylinder_correlation(
            image,
            template,
            nm,
            angular_sampling=args.angular_sampling,
            min_angle_to_z=args.min_angle_to_z,
            wedge=wedge,
            devices=devices,
            tile_size=args.tile_size,
            exclude=exclude,
            progress=report,
        )
    finally:
        bar.close()
    codes = result.orientation_codes()
    if len(set(result.orientations.codes.tolist())) != len(result.orientations):
        raise SystemExit(
            "error: orientations are too fine for Amira's whole-degree codes"
        )
    cc = result.correlation_bytes()
    prefix = args.output_prefix
    written = [f"{prefix}_CorrelationField.mrc", f"{prefix}_OrientationField.mrc"]
    label = grid.to_label() if grid else None  # for a later 'cyltrace trace'
    write_mrc(written[0], cc, nm, origin, label)
    write_mrc(written[1], codes, nm, origin, label)
    if args.amira:
        written += [f"{prefix}_CorrelationField.am", f"{prefix}_OrientationField.am"]
        _write_am(written[2], cc, nm, origin, label)
        _write_am(written[3], codes, nm, origin, label)
    print(
        f"{len(result.orientations)} orientations on {devices} in "
        f"{time.time() - start:.1f} s; max CC {result.correlation.max():.3f} -> "
        + ", ".join(written),
        file=sys.stderr,
    )
    return cc, codes, nm, origin, grid


def _add_trace_parser(sub) -> None:
    p = sub.add_parser(
        "trace",
        help="Trace lines from correlation + orientation fields (.mrc or .am).",
        description=(
            "Trace centerlines from the output of 'cyltrace correlate' or "
            "Amira's Cylinder Correlation (MRC or AmiraMesh) and write "
            "<prefix>_CorrelationLines.mrc (one-voxel instance mask, label n = "
            "n-th traced line) and <prefix>_CorrelationLines.star (the line "
            "points; rlnHelicalTubeID = mask label, coordinates in voxels). "
            "Lengths are in nm, converted to voxels with the fields' pixel size "
            "(from their headers, or --angpix)."
        ),
    )
    p.add_argument("--correlation", required=True, help="CorrelationField .mrc or .am")
    p.add_argument("--orientation", required=True, help="OrientationField .mrc or .am")
    _add_prefix_arg(p, "the correlation file's path without _CorrelationField.<ext>")
    _add_species_arg(p)
    _add_angpix_arg(p, "the fields'")
    _add_device_arg(p)
    _add_trace_args(p)
    advanced = _add_advanced_group(p)
    _add_amira_arg(advanced, "the traced lines as a spatial graph")
    _add_trace_advanced(advanced)
    p.set_defaults(func=_run_trace)


def _add_trace_args(p) -> None:
    """Tracing option group (shared by trace and run)."""
    g = p.add_argument_group("tracing", f"Lengths in nm. {_PRESET_NOTE}")
    g.add_argument(
        "--min-seed",
        type=float,
        help="Minimum seed correlation, on the field's 0-255 scale (255 x CC; "
        "default: 80%% of the field's maximum)",
    )
    g.add_argument(
        "--min-continuation",
        type=float,
        help="Minimum continuation quality (default: 70%% of the field's maximum)",
    )
    g.add_argument(
        "--cone-length",
        type=float,
        help="Search cone length = maximum step (required without --species)",
    )
    g.add_argument(
        "--cone-angle",
        type=float,
        help="Full search cone angle, degrees (default 37 or the preset)",
    )
    g.add_argument(
        "--min-distance",
        type=float,
        help="Exclusion radius around traced lines (default 0 or the preset)",
    )
    g.add_argument(
        "--min-length",
        type=float,
        help="Drop lines shorter than this (default 0 or the preset)",
    )


def _add_trace_advanced(g) -> None:
    """Advanced tracing options (shared by trace and run)."""
    g.add_argument(
        "--min-step",
        type=float,
        help="Minimum step as a fraction of cone length (default 0.1 or the preset)",
    )
    g.add_argument(
        "--direction-coefficient",
        type=float,
        default=0.3,
        help="Direction coefficient w (default 0.3)",
    )


def _add_run_parser(sub) -> None:
    p = sub.add_parser(
        "run",
        help="Correlate a tomogram and trace lines in one go (correlate + trace).",
        description=(
            "Run 'cyltrace correlate' and then 'cyltrace trace' on its output, "
            "e.g. 'cyltrace run tomo.mrc --contrast dark --species microtubule'. "
            "Writes <prefix>_CorrelationField.mrc, <prefix>_OrientationField.mrc, "
            "<prefix>_CorrelationLines.mrc and <prefix>_CorrelationLines.star. "
            "Lengths are in nm, converted to voxels with the input's pixel size "
            "(from its header, or --angpix)."
        ),
    )
    p.add_argument("input", help="Tomogram, .am or .mrc")
    _add_prefix_arg(p)
    _add_species_arg(p)
    _add_angpix_arg(p, "the input's")
    _add_correlate_options(p)
    _add_device_arg(p)
    _add_template_args(p)
    _add_wedge_args(p)
    _add_trace_args(p)
    advanced = _add_advanced_group(p)
    _add_amira_arg(advanced, "the fields and the traced lines")
    _add_correlate_advanced(advanced)
    _add_trace_advanced(advanced)
    p.set_defaults(func=_run_run)


def _run_run(args) -> int:
    """``cyltrace run``: correlate, then trace the fields in memory (in nm)."""
    corr, orient, nm, origin, grid = _correlate(args)
    return _trace(
        args, corr, orient, nm, origin, grid
    )  # args.output_prefix set by _correlate


def _read_field(
    path: str, angpix: float | None
) -> tuple[np.ndarray, float, np.ndarray]:
    """Read a correlation or orientation field, ``.am`` or MRC by extension, as
    ``_read_volume`` does."""
    if Path(path).suffix.lower() == ".am":
        return _read_am(path, angpix)
    import mrcfile

    with mrcfile.open(path, permissive=True, header_only=True) as mrc:
        if int(mrc.header.mode) == 0:
            # A guessed sign would wreck a byte-scale field (0-255 is unsigned).
            raise SystemExit(
                f"error: {path} is a byte MRC; cyltrace writes 16-bit fields, "
                "so convert it to 16-bit first"
            )
    try:
        data, voxel, origin = read_mrc(path)
    except ValueError as err:
        raise SystemExit(f"error: {err}") from None
    data = np.require(data, requirements="W")  # torch wants this
    return data, *_pixel_size_and_origin(path, voxel, origin, angpix)


def _read_input_grid(path: str, shape) -> InputGrid | None:
    """The grid recorded in a downsampled field's header, or None."""
    if Path(path).suffix.lower() == ".am":
        labels = [read_label(path) or ""]
    else:
        import mrcfile

        with mrcfile.open(path, permissive=True, header_only=True) as mrc:
            labels = mrc.get_labels()
    found = [InputGrid.from_label(text) for text in labels]
    grid = next((g for g in found if g), None)
    if grid and grid.coarse_shape != tuple(shape):
        print(
            f"warning: {path} was cropped or resampled after 'cyltrace "
            "correlate'; the lines are written on its own grid",
            file=sys.stderr,
        )
        return None
    return grid


def _run_trace(args) -> int:
    """``cyltrace trace``. Fills ``args.output_prefix`` in place."""
    corr, nm, origin = _read_field(args.correlation, args.angpix)
    orient, orient_nm, orient_origin = _read_field(args.orientation, args.angpix)
    if not np.allclose(
        [nm, *origin], [orient_nm, *orient_origin], rtol=1e-4, atol=1e-6
    ):
        raise SystemExit(
            "error: the correlation and orientation fields have different "
            "pixel sizes or origins"
        )
    if args.output_prefix is None:
        stem = Path(args.correlation).with_suffix("").name
        stem = stem.removesuffix("_CorrelationField")
        args.output_prefix = str(Path(args.correlation).with_name(stem))
    grid = _read_input_grid(args.correlation, corr.shape)
    return _trace(args, corr, orient, nm, origin, grid)


def _trace(
    args,
    corr: np.ndarray,
    orient: np.ndarray,
    nm: float,
    origin: np.ndarray,
    grid: InputGrid | None = None,
) -> int:
    """Trace lines through the fields and write them under ``args.output_prefix``.

    ``nm`` and ``origin`` ``(x, y, z)`` are the fields' pixel size and origin in
    nm. The lines are written on the input's ``grid`` if the fields were
    downsampled. Fills unset tracing options (``--species`` preset or defaults)
    and unset thresholds (80 % / 70 % of the correlation maximum) in place."""
    if corr.shape != orient.shape:
        raise SystemExit(
            f"error: correlation {corr.shape} and orientation "
            f"{orient.shape} shapes differ"
        )
    if orient.dtype.kind not in "ui" or orient.dtype.itemsize > 2:
        raise SystemExit(
            f"error: expected ushort orientation codes, got {orient.dtype}"
        )
    _apply_species(
        args,
        required=("cone_length",),
        defaults={
            "cone_angle": 37.0,
            "min_step": 0.1,
            "min_distance": 0.0,
            "min_length": 0.0,
        },
    )
    _warn_if_implausible(
        {"--cone-length": args.cone_length},
        nm,
        corr.shape,
        args.angpix,
    )
    peak = float(corr.max())
    for name, flag, fraction in (
        ("min_seed", "--min-seed", 0.8),
        ("min_continuation", "--min-continuation", 0.7),
    ):
        if getattr(args, name) is None:
            setattr(args, name, fraction * peak)
            print(
                f"note: {flag} not given; using {fraction:.0%} of the correlation "
                f"maximum ({peak:g}) = {fraction * peak:g}. This may not suit "
                f"your data: set {flag} to control it.",
                file=sys.stderr,
            )
    devices = _devices(args.device)
    if len(devices) > 1:
        print(f"note: tracing uses one device: {devices[0]}", file=sys.stderr)

    params = TraceParameters(
        min_seed_correlation=args.min_seed,
        min_continuation_quality=args.min_continuation,
        search_cone_length=args.cone_length,
        direction_coefficient=args.direction_coefficient,
        search_cone_angle=args.cone_angle,
        min_step_fraction=args.min_step,
        min_distance=args.min_distance,
        min_length=args.min_length,
    )
    print(
        f"Volume {corr.shape[::-1]} (x, y, z), {_pixel_size_note(nm, args.angpix)}; "
        f"correlation range {corr.min()}–{corr.max()}",
        file=sys.stderr,
    )
    start = time.time()
    report, finish = _trace_reporter()
    try:
        lines = trace_lines(
            corr,
            orient,
            orientation_code_table(),
            params,
            nm,
            device=devices[0],
            progress=report,
        )
    except ValueError as err:  # e.g. lengths under a voxel
        raise SystemExit(f"error: {err}") from None
    finally:
        finish()
    # From here on: the grid the lines are written on.
    shape = corr.shape
    if grid:
        lines = grid.lines_to_input(lines)
        nm /= grid.factor
        origin = origin - grid.to_input(np.zeros(3)) * nm
        shape = grid.shape
    prefix = f"{args.output_prefix}_CorrelationLines"
    pixel_size = nm * 10  # nm -> Angstrom
    written = []
    if args.amira:  # first: the full-resolution result survives any later error
        graph = lines_to_spatial_graph(lines, origin, nm, "nm")
        write_spatial_graph(f"{prefix}.am", graph)
        written.append(f"{prefix}.am")
    write_lines_star(f"{prefix}.star", lines, pixel_size)
    written.append(f"{prefix}.star")
    total = sum(line.length(nm) for line in lines)
    print(
        f"Traced {len(lines)} lines, total length {total:.4g} nm, "
        f"in {time.time() - start:.1f} s",
        file=sys.stderr,
    )
    if not lines:
        print(
            "warning: no lines were traced. Either no voxel reached --min-seed "
            f"({args.min_seed:g}; correlation maximum {peak:g}) or every line "
            f"was shorter than --min-length ({args.min_length:g}). "
            "The outputs are empty.",
            file=sys.stderr,
        )
    try:
        labels = lines_to_label_volume(lines, shape)
    except ValueError as err:
        if "too many filaments" in str(err):
            raise SystemExit(
                f"error: too many filaments ({len(lines)}) for the uint16 "
                f"instance mask; wrote {', '.join(written)} but no "
                f"{prefix}.mrc"
            ) from None
        raise
    write_mrc(f"{prefix}.mrc", labels, nm, origin)
    written.append(f"{prefix}.mrc")
    print("-> " + ", ".join(written), file=sys.stderr)
    return 0


def _trace_reporter(stream=None, clock=time.monotonic):
    """``(report, finish)`` for ``trace_lines(progress=...)``.

    ``report`` prints how many lines are traced so far, every 1 s during the
    first 10 s and every 10 s after that. On a terminal the message is
    rewritten in place and ``finish`` clears it; otherwise each is a new line.
    """
    stream = stream or sys.stderr
    tty = stream.isatty()
    start = last = clock()
    shown = False

    def report(done: int, total: int, n_lines: int) -> None:
        nonlocal last, shown
        now = clock()
        if now - last < (1.0 if now - start < 10 else 10.0):
            return
        last, shown = now, True
        message = (
            f"Traced {n_lines} lines so far ({done:,} of {total:,} seed voxels "
            f"checked, {now - start:.0f} s)"
        )
        stream.write(f"\r\x1b[K{message}" if tty else f"{message}\n")
        stream.flush()

    def finish() -> None:
        if shown and tty:
            stream.write("\r\x1b[K")
            stream.flush()

    return report, finish


def _devices(text: str | None) -> list[str]:
    """Torch devices from ``--device``: GPU indices, -1 for CPU, None for all GPUs."""
    import torch

    n_gpus = torch.cuda.device_count()
    if text is None:
        return [f"cuda:{i}" for i in range(n_gpus)] or ["cpu"]
    try:
        ids = [int(t) for t in text.split(",") if t.strip()]
    except ValueError:
        raise SystemExit(
            f"error: --device takes comma-separated GPU indices or -1 for CPU, "
            f"not {text!r}"
        ) from None
    if not ids:
        raise SystemExit("error: --device is empty")
    if -1 in ids:
        if len(ids) > 1:
            raise SystemExit("error: --device -1 (CPU) cannot be combined with GPUs")
        return ["cpu"]
    for i in ids:
        if not 0 <= i < n_gpus:
            raise SystemExit(
                f"error: can't find GPU {i}, try changing the `--device` argument"
            )
    return [f"cuda:{i}" for i in dict.fromkeys(ids)]


def _apply_species(args, required, defaults) -> None:
    """Fill unset options from the ``--species`` preset (nm) or from
    ``defaults``; error on unset ``required`` options."""
    names = (*required, *defaults)
    unset = [n for n in names if getattr(args, n) is None]
    if args.species and unset:
        preset = SPECIES_PRESETS[args.species].in_units(1.0)  # nm
        for n in unset:
            setattr(args, n, preset[n])
        values = ", ".join(f"{n.replace('_', ' ')} {preset[n]:g}" for n in unset)
        print(f"{args.species} preset (nm): {values}", file=sys.stderr)
        return
    missing = [n for n in required if getattr(args, n) is None]
    if missing:
        raise SystemExit(
            "error: "
            + ", ".join("--" + n.replace("_", "-") for n in missing)
            + " required (or use --species)"
        )
    for n, value in defaults.items():
        if getattr(args, n) is None:
            setattr(args, n, value)


if __name__ == "__main__":
    sys.exit(main())
