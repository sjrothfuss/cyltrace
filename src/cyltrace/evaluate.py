"""Compare traced lines with a reference: another program's or a manual tracing.

Both line sets are sampled evenly, and each sample keeps its line and direction.
A stretch of a test line *follows* a reference line if it runs beside it, within
``radius`` and ``max_angle``. Every stretch is given to one reference line, so
the comparison sees

- missed length: reference that no test line follows
- extra length: test line that follows no reference
- duplicate length: test line beside reference that a longer line already follows
- breaks: a reference line followed by several test lines, one after the other
- joins: a test line that follows several reference lines
- the distance between a test line and the reference line it follows

Weber et al. 2012 (§2.5) compare points only by distance. Their rates are also
given: ``weber_fpr`` and ``weber_fnr``. They cannot see breaks, joins or
duplicates, and are about 1 - precision and 1 - recall.

Lengths and distances are in the unit of the input coordinates.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

_CHUNK = 50_000  # test samples matched at a time, to limit memory


@dataclass(frozen=True)
class LineComparison:
    """Result of ``compare_lines``. Fractions are NaN if their line set is empty.

    Attributes:
        test: One row per test line. ``length`` = ``matched`` + ``duplicate`` +
            ``extra``; ``joins``; ``reference``, the line it follows longest (-1:
            none); ``median_distance`` to the lines it follows.
        reference: One row per reference line. ``length`` = ``found`` +
            ``missed``; ``breaks``.
        distances: Distance to the reference of every matched test sample.
        weber_fpr, weber_fnr: False positive / negative rates of Weber et al.
    """

    test: pd.DataFrame
    reference: pd.DataFrame
    distances: np.ndarray
    weber_fpr: float
    weber_fnr: float

    @property
    def missed_fraction(self) -> float:
        """Share of the reference length that no test line follows."""
        return _ratio(self.reference["missed"].sum(), self.reference["length"].sum())

    @property
    def extra_fraction(self) -> float:
        """Share of the test length that follows no reference line."""
        return _ratio(self.test["extra"].sum(), self.test["length"].sum())

    @property
    def duplicate_fraction(self) -> float:
        """Share of the test length that repeats another test line."""
        return _ratio(self.test["duplicate"].sum(), self.test["length"].sum())

    @property
    def line_count_ratio(self) -> float:
        """Number of test lines / number of reference lines."""
        return _ratio(len(self.test), len(self.reference))

    def distance_percentile(self, percent: float) -> float:
        """Distance that ``percent`` % of the matched samples stay within."""
        return (
            float(np.percentile(self.distances, percent))
            if self.distances.size
            else np.nan
        )

    def summary(self, unit: str = "nm") -> str:
        """The comparison as a few lines of text."""
        test, ref = self.test, self.reference
        return "\n".join(
            [
                f"lines      {len(test)} vs {len(ref)} in the reference "
                f"(ratio {self.line_count_ratio:.2f})",
                f"length     {test['length'].sum():.1f} vs "
                f"{ref['length'].sum():.1f} {unit}; median per line "
                f"{test['length'].median():.1f} vs {ref['length'].median():.1f}",
                f"missed     {ref['missed'].sum():.1f} {unit} "
                f"({self.missed_fraction:.1%} of the reference)",
                f"extra      {test['extra'].sum():.1f} {unit} "
                f"({self.extra_fraction:.1%} of the test lines)",
                f"duplicate  {test['duplicate'].sum():.1f} {unit} "
                f"({self.duplicate_fraction:.1%} of the test lines)",
                f"breaks     {ref['breaks'].sum()}",
                f"joins      {test['joins'].sum()}",
                f"distance   median {self.distance_percentile(50):.2f}, "
                f"95 % within {self.distance_percentile(95):.2f} {unit}",
                f"Weber      FPR {self.weber_fpr:.1%}, FNR {self.weber_fnr:.1%}",
            ]
        )


def compare_lines(
    test_lines: list[np.ndarray],
    reference_lines: list[np.ndarray],
    radius: float,
    max_angle: float = 30.0,
    spacing: float | None = None,
) -> LineComparison:
    """Compare ``test_lines`` with ``reference_lines``.

    Args:
        test_lines, reference_lines: Lists of ``(N, 3)`` polylines, same unit.
        radius: Largest distance between matching lines. Weber used 10 nm, about
            half a microtubule's diameter (§3.1).
        max_angle: Largest angle between matching lines, in degrees. Directions
            are measured over ``4 * radius``.
        spacing: Distance between samples; lengths are accurate to about this
            much per line end. Default ``radius / 10``, Weber's ratio.

    To count as a break or join, a line must follow another for ``2 * radius``, or
    for half the length of the shorter of the two if that is less.
    """
    spacing = radius / 10 if spacing is None else spacing
    if not (radius > 0 and spacing > 0):
        raise ValueError("radius and spacing must be positive")
    if not 0 < max_angle <= 90:
        raise ValueError(f"max_angle must be in (0, 90] degrees, got {max_angle}")
    test = _sample(test_lines, spacing, 2 * radius)
    ref = _sample(reference_lines, spacing, 2 * radius)
    n_test, n_ref = len(test_lines), len(reference_lines)

    point, target, distance = _match(test, ref, radius, max_angle, spacing, n_ref)
    line, ref_line = test.line[point], ref.line[target]
    weight = test.weight[point]
    length = np.bincount(test.line, test.weight, n_test)
    ref_length = np.bincount(ref.line, ref.weight, n_ref)

    # Longest first, each (test line, reference line) pair claims the stretch of
    # reference that it covers. What an earlier pair has claimed is a duplicate.
    pairs, pair_of = np.unique(line * max(n_ref, 1) + ref_line, return_inverse=True)
    shared = np.bincount(pair_of, weight, len(pairs))
    members = np.split(
        np.argsort(pair_of, kind="stable"), np.cumsum(np.bincount(pair_of))[:-1]
    )
    claimed = np.zeros(len(ref.points), bool)
    duplicate = np.zeros(len(point), bool)
    for pair in np.argsort(-shared, kind="stable"):
        rows = members[pair]
        duplicate[rows] = claimed[target[rows]]
        _claim(claimed, target[rows], ref.arc, radius)
    new = np.bincount(pair_of, weight * ~duplicate, len(pairs))

    pair_test, pair_ref = np.divmod(pairs, max(n_ref, 1))
    shorter = np.minimum(length[pair_test], ref_length[pair_ref])
    enough = np.minimum(2 * radius, shorter / 2)
    follows, continues = shared >= enough, new >= enough
    joins = np.bincount(pair_test[follows], minlength=n_test) - 1
    breaks = np.bincount(pair_ref[continues], minlength=n_ref) - 1
    main = np.full(n_test, -1)
    by_shared = np.argsort(shared, kind="stable")  # the last write is the longest
    main[pair_test[by_shared]] = pair_ref[by_shared]

    matched = np.bincount(line, weight * ~duplicate, n_test)
    repeated = np.bincount(line, weight * duplicate, n_test)
    median = pd.Series(distance).groupby(line).median().reindex(range(n_test))
    found = np.bincount(ref.line, ref.weight * claimed, n_ref)
    return LineComparison(
        test=pd.DataFrame(
            {
                "length": length,
                "matched": matched,
                "duplicate": repeated,
                "extra": np.maximum(length - matched - repeated, 0),
                "joins": np.maximum(joins, 0),
                "reference": main,
                "median_distance": median.to_numpy(),
            }
        ),
        reference=pd.DataFrame(
            {
                "length": ref_length,
                "found": found,
                "missed": np.maximum(ref_length - found, 0),
                "breaks": np.maximum(breaks, 0),
            }
        ),
        distances=distance[~duplicate],
        weber_fpr=_unmatched(test.points, ref.points, radius),
        weber_fnr=_unmatched(ref.points, test.points, radius),
    )


@dataclass(frozen=True)
class _Samples:
    """Evenly spaced samples of a line set, in order along each line."""

    points: np.ndarray  # (n, 3)
    directions: np.ndarray  # (n, 3) unit vectors
    line: np.ndarray  # (n,) index of the sample's line
    arc: np.ndarray  # (n,) distance from the start of its line
    weight: np.ndarray  # (n,) length of line that the sample stands for
    end: np.ndarray  # (n,) -1 first, 1 last, 0 other samples of a line


def _sample(lines: list[np.ndarray], spacing: float, reach: float) -> _Samples:
    """Split each line into equal steps of at most ``spacing`` and sample their
    centres. The direction is that of the chord ``reach`` to either side, because
    single steps of a traced line are rounded to voxels."""
    parts = []
    for index, line in enumerate(lines):
        line = np.asarray(line, dtype=float)
        if line.ndim != 2 or line.shape[1] != 3 or len(line) == 0:
            raise ValueError(f"lines must be (N, 3) with N >= 1, got {line.shape}")
        steps = np.linalg.norm(np.diff(line, axis=0), axis=1)
        vertex_arc = np.concatenate([[0.0], np.cumsum(steps)])
        total = vertex_arc[-1]
        n = max(int(np.ceil(total / spacing)), 1)
        arc = (np.arange(n) + 0.5) * total / n

        def at(s, line=line, vertex_arc=vertex_arc):
            return np.stack([np.interp(s, vertex_arc, x) for x in line.T], axis=1)

        chord = at(arc + reach) - at(arc - reach)  # np.interp stops at the ends
        norm = np.linalg.norm(chord, axis=1, keepdims=True)
        chord = np.divide(chord, norm, out=np.zeros_like(chord), where=norm > 0)
        end = np.zeros(n, int)
        end[0], end[-1] = -1, 1
        parts.append(
            (at(arc), chord, np.full(n, index), arc, np.full(n, total / n), end)
        )
    if not parts:
        empty = np.zeros(0)
        none = np.zeros((0, 3))
        return _Samples(none, none, empty.astype(int), empty, empty, empty.astype(int))
    return _Samples(*(np.concatenate(column) for column in zip(*parts)))


def _match(
    test: _Samples,
    ref: _Samples,
    radius: float,
    max_angle: float,
    spacing: float,
    n_ref: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Give each test sample to the reference line that it runs beside.

    Returns:
        ``(point, target, distance)`` for the matched samples: the index of the
        test sample, that of its reference sample, and the distance between the
        lines there.
    """
    found = [(np.zeros(0, int), np.zeros(0, int), np.zeros(0))]
    tree = cKDTree(ref.points) if len(ref.points) else None
    for start in range(0, len(test.points) if tree else 0, _CHUNK):
        chunk = cKDTree(test.points[start : start + _CHUNK])
        near = chunk.sparse_distance_matrix(tree, radius, output_type="ndarray")
        i, j, d = near["i"] + start, near["j"], near["v"]
        cosine = np.abs(np.sum(test.directions[i] * ref.directions[j], axis=1))
        keep = cosine >= np.cos(np.radians(max_angle)) - 1e-9
        i, j, d = i[keep], j[keep], d[keep]
        # The nearest sample of each reference line
        order = np.lexsort((d, ref.line[j], i))
        i, j, d = i[order], j[order], d[order]
        first = _first(i, ref.line[j])
        found.append((i[first], j[first], d[first]))
    i, j, d = (np.concatenate(column) for column in zip(*found))

    # Beyond the end of the reference line is not beside it.
    along = np.sum((test.points[i] - ref.points[j]) * ref.directions[j], axis=1)
    beside = along * ref.end[j] <= spacing
    i, j, d, along = i[beside], j[beside], d[beside], along[beside]
    # Distance between the lines, without the offset between their samples
    d = np.sqrt(np.maximum(d**2 - np.minimum(np.abs(along), spacing / 2) ** 2, 0))

    # Of several reference lines, take the one that the whole test line follows
    # longest and closest, so that it does not flip between neighbours.
    pair = test.line[i] * max(n_ref, 1) + ref.line[j]
    _, pair_of = np.unique(pair, return_inverse=True)
    score = np.bincount(pair_of, radius - d)[pair_of] if len(i) else d
    order = np.lexsort((d, -score, i))
    order = order[_first(i[order])]
    return i[order], j[order], d[order]


def _first(*sorted_keys: np.ndarray) -> np.ndarray:
    """True at the first of each run of equal keys."""
    new = np.ones(len(sorted_keys[0]), bool)
    new[1:] = np.any([key[1:] != key[:-1] for key in sorted_keys], axis=0)
    return new


def _claim(claimed: np.ndarray, target: np.ndarray, arc: np.ndarray, gap: float):
    """Mark the reference samples ``target``, all of one line, and those between
    two of them at most ``gap`` apart."""
    target = np.unique(target)
    claimed[target] = True
    a, b = target[:-1], target[1:]
    for i in np.flatnonzero((b - a > 1) & (arc[b] - arc[a] <= gap)):
        claimed[a[i] : b[i]] = True


def _unmatched(points: np.ndarray, others: np.ndarray, radius: float) -> float:
    """Fraction of ``points`` with none of ``others`` within ``radius``."""
    if len(points) == 0:
        return np.nan
    if len(others) == 0:
        return 1.0
    limit = np.nextafter(radius, np.inf)  # the search excludes its limit
    distance, _ = cKDTree(others).query(points, distance_upper_bound=limit)
    return float(np.mean(distance > radius))


def _ratio(part: float, whole: float) -> float:
    return float(part / whole) if whole > 0 else np.nan
