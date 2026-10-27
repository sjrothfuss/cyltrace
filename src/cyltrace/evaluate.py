"""Compare two sets of traced lines (Weber et al. 2012, §2.5).

Both line sets are resampled densely along their polylines. A point is
*matched* if the other set has a point within ``radius``. Then

    FPR = #FP / (#TP_test + #FP)     unmatched fraction of the test tracing
    FNR = #FN / (#TP_ref + #FN)      unmatched fraction of the reference

These measure agreement in total traced length; they are insensitive to how
lines are broken up (see Weber Fig. 5).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class MatchResult:
    """Point-wise agreement between a test and a reference tracing."""

    false_positive_rate: float
    false_negative_rate: float
    n_test_points: int
    n_reference_points: int


def resample_polyline(points: np.ndarray, spacing: float) -> np.ndarray:
    """Points every ``spacing`` along a polyline, including both ends.

    Args:
        points: ``(N, 3)`` vertices, N ≥ 1.
        spacing: Sampling distance, same unit as ``points``.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0:
        raise ValueError(f"points must be (N, 3) with N >= 1, got {points.shape}")
    if spacing <= 0:
        raise ValueError("spacing must be positive")
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    if arc[-1] == 0:
        return points[:1].copy()
    n = int(np.ceil(arc[-1] / spacing)) + 1
    s = np.linspace(0.0, arc[-1], n)
    return np.stack([np.interp(s, arc, points[:, k]) for k in range(3)], axis=1)


def match_rates(
    test_lines: list[np.ndarray],
    reference_lines: list[np.ndarray],
    radius: float,
    spacing: float,
) -> MatchResult:
    """False positive / negative rates of ``test_lines`` against a reference.

    Args:
        test_lines, reference_lines: Lists of ``(N, 3)`` polylines, same units.
        radius: Matching distance (Weber used ~half the filament diameter).
        spacing: Resampling distance; should be well below ``radius``.
    """
    if radius <= 0:
        raise ValueError("radius must be positive")
    test = _sample_all(test_lines, spacing)
    ref = _sample_all(reference_lines, spacing)
    if len(test) == 0 or len(ref) == 0:
        raise ValueError("both line sets must contain at least one point")
    test_matched = cKDTree(ref).query(test, distance_upper_bound=radius)[0] <= radius
    ref_matched = cKDTree(test).query(ref, distance_upper_bound=radius)[0] <= radius
    return MatchResult(
        false_positive_rate=float(1 - test_matched.mean()),
        false_negative_rate=float(1 - ref_matched.mean()),
        n_test_points=len(test),
        n_reference_points=len(ref),
    )


def _sample_all(lines: list[np.ndarray], spacing: float) -> np.ndarray:
    samples = [resample_polyline(line, spacing) for line in lines]
    return np.concatenate(samples) if samples else np.zeros((0, 3))
