"""Command-line interface: ``cyltrace <command> ...``."""

from __future__ import annotations

import argparse
import sys
import time

from cyltrace.io.amira import (
    orientation_code_table,
    read_lattice,
    write_spatial_graph,
)
from cyltrace.trace import TraceParameters, lines_to_spatial_graph, trace_lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cyltrace", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    _add_trace_parser(sub)
    args = parser.parse_args(argv)
    return args.func(args)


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
