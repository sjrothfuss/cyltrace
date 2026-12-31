import numpy as np
import pytest

from cyltrace.evaluate import compare_lines

RADIUS = 5.0


def straight(start, end, n=2):
    """Straight line between two ``(x, y, z)`` points."""
    return np.linspace(start, end, n)


LINE = straight((0, 0, 0), (200, 0, 0))


def compare(test, reference, **options):
    result = compare_lines(test, reference, RADIUS, **options)
    # Every nm is counted exactly once, whatever the lines look like.
    parts = result.test[["matched", "duplicate", "extra"]].sum(axis=1)
    np.testing.assert_allclose(parts, result.test["length"])
    parts = result.reference[["found", "missed"]].sum(axis=1)
    np.testing.assert_allclose(parts, result.reference["length"])
    return result


def totals(result):
    """(missed, extra, duplicate) length, breaks, joins"""
    t, r = result.test, result.reference
    lengths = (r["missed"].sum(), t["extra"].sum(), t["duplicate"].sum())
    return pytest.approx(lengths, abs=1.0), r["breaks"].sum(), t["joins"].sum()


def assert_totals(result, missed=0, extra=0, duplicate=0, breaks=0, joins=0):
    lengths, n_breaks, n_joins = totals(result)
    assert (missed, extra, duplicate) == lengths
    assert (n_breaks, n_joins) == (breaks, joins)


def test_identical_lines():
    result = compare([LINE], [LINE])
    assert_totals(result)
    assert result.distance_percentile(100) == pytest.approx(0, abs=1e-6)
    assert result.line_count_ratio == 1
    assert result.weber_fpr == result.weber_fnr == 0
    assert result.test["reference"].tolist() == [0]


def test_direction_and_vertices_do_not_matter():
    other = straight(LINE[1], LINE[0], n=38) + [0, 1.5, 0]
    result = compare([other], [LINE])
    assert_totals(result)
    np.testing.assert_allclose(result.distances, 1.5, atol=1e-6)


def test_missed_and_extra_length():
    # Test line: 50 short at one end, 30 too long at the other.
    result = compare([straight((50, 0, 0), (230, 0, 0))], [LINE])
    assert_totals(result, missed=50, extra=30)
    assert result.missed_fraction == pytest.approx(0.25, abs=0.01)
    assert result.extra_fraction == pytest.approx(30 / 180, abs=0.01)


def test_line_beyond_the_radius_is_missed_and_extra():
    result = compare([LINE + [0, 6, 0]], [LINE])
    assert_totals(result, missed=200, extra=200)
    assert result.test["reference"].tolist() == [-1]
    assert np.isnan(result.test["median_distance"][0])
    assert np.isnan(result.distance_percentile(50))


def test_exactly_at_the_radius_matches():
    result = compare([LINE + [0, RADIUS, 0]], [LINE])
    assert_totals(result)
    assert result.weber_fpr == result.weber_fnr == 0


def test_breaks():
    pieces = [straight((x, 0, 0), (x + 40, 0, 0)) for x in (0, 50, 100, 150)]
    result = compare(pieces, [LINE])
    assert_totals(result, missed=40, breaks=3)
    assert result.line_count_ratio == 4


def test_fragments_shorter_than_the_radius_are_breaks_too():
    fragments = [straight((x, 0, 0), (x + 4, 0, 0)) for x in range(0, 200, 20)]
    result = compare(fragments, [LINE])
    assert_totals(result, missed=160, breaks=9)
    assert result.weber_fnr < 0.35  # reaches the radius beyond each end


def test_join_is_a_break_with_the_sets_swapped():
    halves = [straight((0, 0, 0), (100, 0, 0)), straight((100, 0, 0), (200, 0, 0))]
    assert_totals(compare([LINE], halves), joins=1)
    assert_totals(compare(halves, [LINE]), breaks=1)


def test_duplicates():
    copies = [
        LINE,
        LINE * [0.5, 1, 1] + [0, 1, 0],
        LINE * [0.25, 1, 1] - [0, 1, 0],
    ]
    result = compare(copies, [LINE])
    assert_totals(result, duplicate=150)
    # The longest is the one kept.
    np.testing.assert_allclose(result.test["duplicate"], [0, 100, 50], atol=1)
    assert result.weber_fpr == result.weber_fnr == 0


@pytest.mark.parametrize("angle, matches", [(20, True), (40, False), (90, False)])
def test_crossing_lines_match_only_if_nearly_parallel(angle, matches):
    a = np.radians(angle)
    half = 100 * np.array([np.cos(a), np.sin(a), 0])
    crossing = straight([100, 0, 0] - half, [100, 0, 0] + half)
    result = compare([crossing], [LINE])
    assert (result.test["matched"][0] > 0) == matches
    assert result.weber_fpr < 1  # by distance alone, some of it always matches


def test_neighbours_closer_than_the_radius_are_kept_apart():
    bundle = [LINE, LINE + [0, 4, 0]]
    noise = np.random.default_rng(0).normal(0, 0.5, (2, 41, 3))
    traced = [straight(*line, n=41) + e for line, e in zip(bundle, noise)]
    result = compare(traced, bundle)
    assert result.test["reference"].tolist() == [0, 1]
    assert result.missed_fraction < 0.02 and result.extra_fraction < 0.02
    assert result.duplicate_fraction < 0.02
    # One of the two not traced: seen here, not by Weber's rates.
    result = compare(traced[:1], bundle)
    assert result.missed_fraction == pytest.approx(0.5, abs=0.02)
    assert result.weber_fnr == 0


def test_curved_line_rounded_to_voxels():
    t = np.linspace(0, np.pi / 2, 61)
    arc = 150 * np.stack([np.cos(t), np.sin(t), 0.3 * t], axis=1)
    voxel = 2.5
    result = compare([np.round(arc[::2] / voxel) * voxel], [arc])
    assert result.missed_fraction < 0.02 and result.extra_fraction < 0.02
    assert result.distance_percentile(95) < voxel


def test_moving_and_rotating_everything_changes_nothing():
    rng = np.random.default_rng(1)
    reference = [rng.uniform(0, 300, (2, 3)) for _ in range(12)]
    test = [line + rng.normal(0, 1, (2, 3)) for line in reference[:9]]
    test += [rng.uniform(0, 300, (2, 3)) for _ in range(3)]
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    a = compare(test, reference)
    b = compare([x @ q + 1e3 for x in test], [x @ q + 1e3 for x in reference])
    np.testing.assert_allclose(a.test, b.test, atol=1.0)
    np.testing.assert_allclose(a.reference, b.reference, atol=1.0)


def test_empty_sets():
    nothing_traced = compare([], [LINE])
    assert nothing_traced.missed_fraction == nothing_traced.weber_fnr == 1
    assert np.isnan(nothing_traced.extra_fraction) and np.isnan(
        nothing_traced.weber_fpr
    )
    nothing_there = compare([LINE], [])
    assert nothing_there.extra_fraction == nothing_there.weber_fpr == 1
    assert np.isnan(nothing_there.missed_fraction)
    for result in (nothing_traced, nothing_there, compare([], [])):
        assert "missed" in result.summary()


def test_single_point_line_has_no_length():
    result = compare([LINE, LINE[:1]], [LINE])
    assert_totals(result)
    assert result.test["length"].tolist() == [200, 0]


def test_input_validation():
    with pytest.raises(ValueError, match="positive"):
        compare_lines([LINE], [LINE], radius=0)
    with pytest.raises(ValueError, match="max_angle"):
        compare_lines([LINE], [LINE], radius=1, max_angle=0)
    with pytest.raises(ValueError, match=r"\(N, 3\)"):
        compare_lines([np.zeros((2, 2))], [LINE], radius=1)
