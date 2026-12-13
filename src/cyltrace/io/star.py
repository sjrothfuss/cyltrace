"""Traced lines as a RELION-style STAR file (one row per line point)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cyltrace.trace import TracedLine


def lines_to_star_tables(
    lines: list[TracedLine], pixel_size: float
) -> dict[str, pd.DataFrame]:
    """Tables for ``write_lines_star``.

    Args:
        lines: Traced lines; ``points`` are voxel coordinates ``(x, y, z)``.
        pixel_size: Voxel size in Angstrom (for the track length and the
            optics block).

    Returns:
        ``{"optics": ..., "particles": ...}``. ``particles`` has one row per
        line point, each line's rows in order along the line:
        ``rlnOpticsGroup`` (1), ``rlnHelicalTubeID`` (1-based line number =
        the label in the instance mask), ``rlnCoordinateX/Y/Z`` (voxels),
        ``rlnHelicalTrackLengthAngst`` (distance along the line from its first
        point, Angstrom) and ``cylContinuationQuality``.
    """
    if pixel_size <= 0:
        raise ValueError("pixel_size must be positive")
    optics = pd.DataFrame(
        {"rlnOpticsGroup": [1], "rlnImagePixelSize": [float(pixel_size)]}
    )
    tube, xyz, track, quality = [], [], [], []
    for i, line in enumerate(lines, start=1):
        steps = np.linalg.norm(np.diff(line.points, axis=0), axis=1)
        tube.append(np.full(len(line.points), i, dtype=np.int64))
        xyz.append(np.asarray(line.points, dtype=float))
        track.append(np.concatenate([[0.0], np.cumsum(steps)]) * pixel_size)
        quality.append(np.asarray(line.quality, dtype=float))

    def cat(parts, dtype, shape=(0,)):
        return np.concatenate(parts) if parts else np.zeros(shape, dtype=dtype)

    tube = cat(tube, np.int64)
    xyz = cat(xyz, float, (0, 3))
    particles = pd.DataFrame(
        {
            "rlnOpticsGroup": np.ones(len(tube), dtype=np.int64),
            "rlnHelicalTubeID": tube,
            "rlnCoordinateX": xyz[:, 0],
            "rlnCoordinateY": xyz[:, 1],
            "rlnCoordinateZ": xyz[:, 2],
            "rlnHelicalTrackLengthAngst": cat(track, float),
            "cylContinuationQuality": cat(quality, float),
        }
    )
    return {"optics": optics, "particles": particles}


def write_lines_star(
    path: str | Path, lines: list[TracedLine], pixel_size: float
) -> None:
    """Write traced lines as a two-block (optics, particles) STAR file.

    See ``lines_to_star_tables`` for the columns. No lines gives a file with
    the optics block and an empty particles table.
    """
    import starfile

    starfile.write(lines_to_star_tables(lines, pixel_size), path, overwrite=True)
