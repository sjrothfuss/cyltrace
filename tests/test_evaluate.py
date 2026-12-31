import numpy as np
import pytest

from cyltrace.evaluate import match_rates, resample_polyline


def test_resample_polyline_spacing_and_ends():
    pts = resample_polyline(np.array([[0, 0, 0], [10, 0, 0], [10, 5, 0]]), 1.0)
    assert len(pts) == 16
    np.testing.assert_allclose(pts[0], [0, 0, 0])
    np.testing.assert_allclose(pts[-1], [10, 5, 0])
    np.testing.assert_allclose(np.linalg.norm(np.diff(pts, axis=0), axis=1), 1.0)


def test_identical_sets_match_perfectly():
    line = np.array([[0, 0, 0], [20, 0, 0]], dtype=float)
    r = match_rates([line], [line], radius=1.0, spacing=0.5)
    assert r.false_positive_rate == 0 and r.false_negative_rate == 0


def test_disjoint_and_partial_overlap():
    a = np.array([[0, 0, 0], [20, 0, 0]], dtype=float)
    far = a + [0, 10, 0]
    r = match_rates([a], [far], radius=1.0, spacing=0.5)
    assert r.false_positive_rate == 1 and r.false_negative_rate == 1

    longer = np.array([[0, 0, 0], [40, 0, 0]], dtype=float)
    r = match_rates([a], [longer], radius=1.0, spacing=0.5)
    assert r.false_positive_rate == 0
    assert r.false_negative_rate == pytest.approx(0.5, abs=0.03)


def test_line_counts_show_what_the_rates_cannot():
    line = np.array([[0, 0, 0], [20, 0, 0]], dtype=float)
    halves = [line / 2, line / 2 + [10, 0, 0]]
    duplicates = [line, line + [0, 0.5, 0], line - [0, 0.5, 0]]
    for test, n_lines in ((halves, 2), (duplicates, 3)):
        r = match_rates(test, [line], radius=1.0, spacing=0.5)
        assert r.false_positive_rate == 0 and r.false_negative_rate == 0
        assert (r.n_test_lines, r.n_reference_lines) == (n_lines, 1)


def test_input_validation():
    with pytest.raises(ValueError):
        match_rates([], [np.zeros((2, 3))], radius=1, spacing=0.5)
    with pytest.raises(ValueError):
        resample_polyline(np.zeros((2, 2)), 1.0)
