"""Command-line interface: ``cyltrace <command> ...``."""

from __future__ import annotations

import argparse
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
from cyltrace.trace import TraceParameters, lines_to_spatial_graph, trace_lines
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
        choices=["none", "solid", "slices"],
        default="none",
        help="Missing-wedge correction: none (default), solid (Amira) or "
        "slices (one Fourier plane per tilt; needs --tilt-angles)",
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
        default="y",
        help="Tilt axis; xy = dual-axis series, same angles about both (default y)",
    )
    p.add_argument(
        "--axis-elevation",
        type=float,
        default=0.0,
        help="Tilt-axis elevation towards +z, degrees (IMOD XAXISTILT; "
        "cyltrace wedge measures it; default 0)",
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
    from cyltrace.wedge_estimate import estimate_wedge

    if Path(args.input).suffix.lower() == ".am":
        volume = read_lattice(args.input).data
        est = _estimate(estimate_wedge, volume, args)
    else:
        import mrcfile

        with mrcfile.mmap(args.input, permissive=True) as mrc:
            volume = mrc.data
            if volume is None or volume.ndim != 3:
                raise SystemExit(f"error: {args.input} is not a 3-D volume")
            if volume.dtype.itemsize == 1:
                if args.mrc_bytes is None:
                    raise SystemExit(
                        "error: byte MRC; pass --mrc-bytes signed or unsigned"
                    )
                volume = volume.view(
                    np.uint8 if args.mrc_bytes == "unsigned" else np.int8
                )
            est = _estimate(estimate_wedge, volume, args)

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


def _estimate(estimate_wedge, volume, args):
    try:
        return estimate_wedge(
            volume,
            tile_size=args.tile_size,
            band=tuple(args.band) if args.band else None,
            device=args.device,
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
    wedge = None
    if args.wedge != "none":
        if args.tilt_angles:
            angles = tuple(float(a) for a in read_tilt_angles(args.tilt_angles))
        elif args.wedge == "solid" and args.tilt_range:
            angles = tuple(args.tilt_range)
        else:
            raise SystemExit(
                "error: --wedge slices needs --tilt-angles; --wedge solid needs "
                "--tilt-angles or --tilt-range"
            )
        wedge = MissingWedge(angles, args.tilt_axis, args.wedge, args.axis_elevation)
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    units = image.units or "file units"
    print(
        f"Volume {image.shape_xyz} (x, y, z), voxel {voxel[0]:.4g} {units}; "
        f"wedge: {args.wedge}"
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
    total = sum(line.length(float(voxel[0])) for line in lines)
    print(
        f"Traced {len(lines)} lines, total length {total:.4g} {units}, "
        f"in {time.time() - start:.1f} s -> {args.output}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
