"""Command-line interface: ``cyltrace <command> ...``."""

from __future__ import annotations

import argparse
import contextlib
import sys
import time
from pathlib import Path

import numpy as np

from cyltrace.correlate import CylinderTemplate, cylinder_correlation
from cyltrace.io.amira import (
    AmiraLattice,
    orientation_code_table,
    read_lattice,
    write_lattice,
    write_spatial_graph,
)
from cyltrace.trace import (
    TraceParameters,
    lines_to_label_volume,
    lines_to_spatial_graph,
    trace_lines,
)
from cyltrace.wedge import MissingWedge, read_tilt_angles


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cyltrace", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    _add_wedge_parser(sub)
    _add_correlate_parser(sub)
    _add_trace_parser(sub)
    args = parser.parse_args(argv)
    return args.func(args)


def _add_correlate_parser(sub) -> None:
    p = sub.add_parser(
        "correlate",
        help="Cylinder correlation of a tomogram (Amira Cylinder Correlation).",
        description=(
            "Correlate a tomogram with a solid or hollow cylinder at all "
            "half-sphere orientations and write Amira-compatible "
            "<prefix>.CorrelationField.am and <prefix>.OrientationField.am. "
            "Lengths are in the unit of the input's voxel size (file units for "
            ".am, Angstrom for .mrc)."
        ),
    )
    p.add_argument("input", help="Tomogram, .am or .mrc")
    p.add_argument("-o", "--output-prefix", required=True, help="Output prefix")
    p.add_argument("--length", type=float, required=True, help="Cylinder length")
    p.add_argument(
        "--outer-radius", type=float, required=True, help="Outer cylinder radius"
    )
    p.add_argument(
        "--inner-radius",
        type=float,
        default=0.0,
        help="Inner radius (hollow cylinder); 0 for solid (default)",
    )
    p.add_argument(
        "--mask-radius", type=float, required=True, help="Mask cylinder radius"
    )
    p.add_argument(
        "--contrast",
        choices=["bright", "dark"],
        default="bright",
        help="bright on dark (default) or dark on bright",
    )
    p.add_argument(
        "--angular-sampling",
        type=float,
        default=5.0,
        help="Orientation step, degrees (default 5)",
    )
    p.add_argument(
        "--min-angle-to-z",
        type=float,
        default=0.0,
        help="Skip orientations within this angle of z, degrees (default 0)",
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=1e-5,
        help="CC = 0 where local std is below this (default 1e-5)",
    )
    p.add_argument(
        "--wedge",
        choices=["none", "solid", "slices", "estimate"],
        default="none",
        help="Missing-wedge correction: none (default), solid (Amira), "
        "slices (one Fourier plane per tilt; needs --tilt-angles) or estimate "
        "(measure axis, elevation and angles from the power spectrum as in "
        "'cyltrace wedge', then slices, or solid if no angles are resolved; "
        "excludes the other wedge options)",
    )
    p.add_argument(
        "--estimate-from",
        metavar="TOMOGRAM",
        help="With --wedge estimate: measure the wedge on this tomogram "
        "instead of the input, e.g. the raw reconstruction of a denoised or "
        "cropped input (denoising hides the individual tilts)",
    )
    p.add_argument(
        "--tilt-angles",
        help="Tilt angles: IMOD .tlt (preferred) or SerialEM .mdoc",
    )
    p.add_argument(
        "--tilt-range",
        type=float,
        nargs=2,
        metavar=("MIN", "MAX"),
        help="Tilt range in degrees for --wedge solid without --tilt-angles",
    )
    p.add_argument(
        "--tilt-axis",
        choices=["y", "x", "xy"],
        help="Tilt axis; xy = dual-axis series, same angles about both (default y)",
    )
    p.add_argument(
        "--axis-elevation",
        type=float,
        help="Tilt-axis elevation towards +z, degrees (IMOD XAXISTILT; "
        "cyltrace wedge measures it; default 0)",
    )
    p.add_argument(
        "--mask",
        metavar="MRC",
        help="Binary exclusion mask (e.g. 0/1), same shape as the input: CC "
        "is 0 where the mask is set, i.e. above the middle of its value range. "
        "Label maps with several values are not supported: binarize them "
        "first. Entirely masked tiles are skipped, and the computation is "
        "cropped to the unmasked region where that is cheaper",
    )
    p.add_argument(
        "--mrc-bytes",
        choices=["signed", "unsigned"],
        help="How to read mode-0 MRC data (required for byte MRCs: the "
        "standard says signed, IMOD and Amira write unsigned)",
    )
    p.add_argument(
        "--float",
        action="store_true",
        help="Write float CC in [-1, 1] instead of Amira's byte scale (255 x CC)",
    )
    p.add_argument(
        "--devices",
        default="cpu",
        help="Comma-separated torch devices, e.g. cuda:0,cuda:1 (default cpu)",
    )
    p.add_argument(
        "--tile-size",
        type=int,
        help="Process in cubic tiles of this many voxels to bound GPU memory",
    )
    p.set_defaults(func=_run_correlate)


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
    p.add_argument(
        "--mrc-bytes",
        choices=["signed", "unsigned"],
        help="How to read mode-0 MRC data (required for byte MRCs)",
    )
    p.add_argument(
        "--tile-size",
        type=int,
        default=512,
        help="Tile edge in y, x (tiles span the full depth; default 512)",
    )
    p.add_argument(
        "--band",
        type=float,
        nargs=2,
        metavar=("LOW", "HIGH"),
        help="Frequency band, cycles/voxel (default: chosen from the data)",
    )
    p.add_argument("--device", default="cpu", help="Torch device (default cpu)")
    p.set_defaults(func=_run_wedge)


def _run_wedge(args) -> int:
    start = time.time()
    with _mapped_volume(args.input, args.mrc_bytes) as volume:
        est = _estimate(volume, args.tile_size, args.band, args.device)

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
def _mapped_volume(path: str, mrc_bytes: str | None):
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
            if mrc_bytes is None:
                raise SystemExit("error: byte MRC; pass --mrc-bytes signed or unsigned")
            volume = volume.view(np.uint8 if mrc_bytes == "unsigned" else np.int8)
        yield volume


def _estimate(volume, tile_size=512, band=None, device="cpu"):
    from cyltrace.wedge_estimate import estimate_wedge

    try:
        return estimate_wedge(
            volume,
            tile_size=tile_size,
            band=tuple(band) if band else None,
            device=device,
        )
    except ValueError as err:
        raise SystemExit(f"error: {err}") from None


def _read_volume(path: str, mrc_bytes: str | None) -> AmiraLattice:
    """Read a tomogram as an AmiraLattice (MRC voxel size in Angstrom)."""
    if Path(path).suffix.lower() == ".am":
        return read_lattice(path)
    import mrcfile

    with mrcfile.open(path, permissive=True) as mrc:
        data = np.asarray(mrc.data)
        voxel = np.array([mrc.voxel_size.x, mrc.voxel_size.y, mrc.voxel_size.z])
        origin = np.array(
            [mrc.header.origin.x, mrc.header.origin.y, mrc.header.origin.z]
        )
    if data.ndim != 3:
        raise SystemExit(f"error: {path} is not a 3-D volume")
    if data.dtype.itemsize == 1:
        if mrc_bytes is None:
            raise SystemExit(
                "error: byte MRC; pass --mrc-bytes signed or --mrc-bytes unsigned"
            )
        data = data.view(np.uint8 if mrc_bytes == "unsigned" else np.int8)
    if np.any(voxel <= 0):
        raise SystemExit(f"error: {path} has no voxel size in its header")
    nz, ny, nx = data.shape
    bbox = []
    for o, v, n in zip(origin, voxel, (nx, ny, nz)):
        bbox += [float(o), float(o + v * (n - 1))]
    return AmiraLattice(data, tuple(bbox), "Angstrom")


def _read_exclusion_mask(path: str, shape, mrc_bytes: str | None) -> np.ndarray:
    """Boolean exclusion mask: True above the middle of the mask's value range."""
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
        if mrc_bytes is not None:
            data = data.view(np.uint8 if mrc_bytes == "unsigned" else np.int8)
        elif not np.isin(data.view(np.uint8), (0, 1)).all():
            # 0/1 reads the same either way; 0/255 read as signed is 0/-1, which
            # would invert the mask.
            raise SystemExit(
                "error: byte mask with values other than 0 and 1; pass "
                "--mrc-bytes signed or --mrc-bytes unsigned"
            )
        else:
            data = data.view(np.uint8)
    if not np.isfinite(data).all():
        raise SystemExit(f"error: mask {path} contains non-finite values")
    lo, hi = float(data.min()), float(data.max())
    return data > lo + 0.5 * (hi - lo)  # constant mask: excludes nothing


def _correlate_wedge(args, volume, device: str) -> MissingWedge | None:
    """Missing wedge for ``correlate``: none, from the arguments, or estimated."""
    explicit = {
        "--tilt-angles": args.tilt_angles,
        "--tilt-range": args.tilt_range,
        "--tilt-axis": args.tilt_axis,
        "--axis-elevation": args.axis_elevation,
    }
    given = [name for name, value in explicit.items() if value is not None]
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
            with _mapped_volume(args.estimate_from, args.mrc_bytes) as source:
                est = _estimate(source, device=device)
        else:
            est = _estimate(volume, device=device)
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
    image = _read_volume(args.input, args.mrc_bytes)
    voxel = image.voxel_size
    if abs(voxel.max() - voxel.min()) > 1e-4 * voxel.max():
        raise SystemExit(f"error: voxel size must be isotropic, got {voxel}")
    template = CylinderTemplate(
        length=args.length,
        outer_radius=args.outer_radius,
        mask_radius=args.mask_radius,
        inner_radius=args.inner_radius,
        contrast=args.contrast,
    )
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    exclude = None
    if args.mask:
        exclude = _read_exclusion_mask(args.mask, image.data.shape, args.mrc_bytes)
        print(
            f"Mask {args.mask}: {exclude.mean():.1%} of voxels excluded",
            file=sys.stderr,
        )
    wedge = _correlate_wedge(args, image.data, devices[0])
    units = image.units or "file units"
    print(
        f"Volume {image.shape_xyz} (x, y, z), voxel {voxel[0]:.4g} {units}; "
        f"wedge: {wedge.model if wedge else 'none'}"
        + (f" ({min(wedge.tilt_angles):.1f} to {max(wedge.tilt_angles):.1f} deg, "
           f"{len(wedge.tilt_angles)} tilts, axis {wedge.tilt_axis}, "
           f"elevation {wedge.axis_elevation:g})" if wedge else ""),
        file=sys.stderr,
    )  # fmt: skip
    start = time.time()
    result = cylinder_correlation(
        image.data,
        template,
        float(voxel[0]),
        angular_sampling=args.angular_sampling,
        min_angle_to_z=args.min_angle_to_z,
        std_threshold=args.threshold,
        wedge=wedge,
        devices=devices,
        tile_size=args.tile_size,
        exclude=exclude,
    )
    codes = result.orientation_codes()
    if len(set(result.orientations.codes.tolist())) != len(result.orientations):
        raise SystemExit(
            "error: orientations are too fine for Amira's whole-degree codes"
        )
    cc = result.correlation if args.float else result.correlation_bytes()
    prefix = args.output_prefix
    write_lattice(
        f"{prefix}.CorrelationField.am",
        AmiraLattice(cc, image.bounding_box, image.units),
    )
    write_lattice(
        f"{prefix}.OrientationField.am",
        AmiraLattice(codes, image.bounding_box, image.units),
    )
    print(
        f"{len(result.orientations)} orientations on {devices} in "
        f"{time.time() - start:.1f} s; max CC {result.correlation.max():.3f} -> "
        f"{prefix}.CorrelationField.am, {prefix}.OrientationField.am",
        file=sys.stderr,
    )
    return 0


def _add_trace_parser(sub) -> None:
    p = sub.add_parser(
        "trace",
        help="Trace lines from Amira correlation + orientation fields.",
        description=(
            "Trace centerlines from an Amira Cylinder Correlation output "
            "(byte or float correlation field, ushort orientation codes) and "
            "write an Amira spatial graph. Lengths are in the unit of the "
            "input files' coordinates."
        ),
    )
    p.add_argument("--correlation", required=True, help="CorrelationField .am")
    p.add_argument("--orientation", required=True, help="OrientationField .am")
    p.add_argument("-o", "--output", required=True, help="Output spatial graph .am")
    p.add_argument(
        "--label-volume",
        metavar="MRC",
        help="Also write the centerlines as an instance-label volume (uint16 "
        "MRC, same grid as the correlation field): label n is the n-th traced "
        "line, i.e. edge n-1 of the spatial graph; 0 is background",
    )
    p.add_argument(
        "--min-seed", type=float, required=True, help="Minimum seed correlation"
    )
    p.add_argument(
        "--min-continuation",
        type=float,
        required=True,
        help="Minimum continuation quality",
    )
    p.add_argument(
        "--cone-length",
        type=float,
        required=True,
        help="Search cone length = maximum step",
    )
    p.add_argument(
        "--cone-angle",
        type=float,
        default=37.0,
        help="Full search cone angle, degrees (default 37)",
    )
    p.add_argument(
        "--min-step",
        type=float,
        default=0.1,
        help="Minimum step as a fraction of cone length (default 0.1)",
    )
    p.add_argument(
        "--direction-coefficient",
        type=float,
        default=0.3,
        help="Direction coefficient w (default 0.3)",
    )
    p.add_argument(
        "--min-distance",
        type=float,
        default=0.0,
        help="Exclusion radius around traced lines (default 0)",
    )
    p.add_argument(
        "--min-length",
        type=float,
        default=0.0,
        help="Drop lines shorter than this (default 0)",
    )
    p.add_argument(
        "--device", default="cpu", help="Torch device, e.g. cpu or cuda:0 (default cpu)"
    )
    p.set_defaults(func=_run_trace)


def _run_trace(args) -> int:
    corr = read_lattice(args.correlation)
    orient = read_lattice(args.orientation)
    if corr.data.shape != orient.data.shape:
        raise SystemExit(
            f"error: correlation {corr.data.shape} and orientation "
            f"{orient.data.shape} shapes differ"
        )
    if orient.data.dtype.kind not in "ui" or orient.data.dtype.itemsize > 2:
        raise SystemExit(
            f"error: expected ushort orientation codes, got {orient.data.dtype}"
        )
    voxel = corr.voxel_size
    if abs(voxel.max() - voxel.min()) > 1e-4 * voxel.max():
        raise SystemExit(f"error: voxel size must be isotropic, got {voxel}")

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
    units = corr.units or "file units"
    print(
        f"Volume {corr.shape_xyz} (x, y, z), voxel {voxel[0]:.4g} {units}; "
        f"correlation range {corr.data.min()}–{corr.data.max()}",
        file=sys.stderr,
    )
    start = time.time()
    lines = trace_lines(
        corr.data,
        orient.data,
        orientation_code_table(),
        params,
        float(voxel[0]),
        device=args.device,
    )
    graph = lines_to_spatial_graph(lines, corr.origin, float(voxel[0]), corr.units)
    write_spatial_graph(args.output, graph)
    if args.label_volume:
        _write_label_volume(args.label_volume, lines, corr)
    total = sum(line.length(float(voxel[0])) for line in lines)
    print(
        f"Traced {len(lines)} lines, total length {total:.4g} {units}, "
        f"in {time.time() - start:.1f} s -> {args.output}"
        + (f", {args.label_volume}" if args.label_volume else ""),
        file=sys.stderr,
    )
    return 0


# Ångström per unit, for MRC headers (voxel size and origin are in Å).
_ANGSTROM_PER_UNIT = {
    "angstrom": 1.0, "a": 1.0, "å": 1.0, "nm": 10.0, "um": 1e4, "µm": 1e4,
}  # fmt: skip


def _write_label_volume(path: str, lines, corr: AmiraLattice) -> None:
    """Write traced lines as a uint16 instance-label MRC on ``corr``'s grid."""
    import mrcfile

    try:
        labels = lines_to_label_volume(lines, corr.data.shape)
    except ValueError as err:
        if "too many filaments" in str(err):
            raise SystemExit("error: too many filaments") from None
        raise
    scale = _ANGSTROM_PER_UNIT.get((corr.units or "").lower())
    if scale is None:
        print(
            f"warning: unknown units {corr.units!r}; {path} gets voxel size and "
            "origin in the input's units, not Angstrom",
            file=sys.stderr,
        )
        scale = 1.0
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(labels)
        mrc.voxel_size = tuple(float(v) * scale for v in corr.voxel_size)
        # Origin = centre of voxel 0, as cyltrace reads MRC origins.
        mrc.header.origin = tuple(float(o) * scale for o in corr.origin)


if __name__ == "__main__":
    sys.exit(main())
