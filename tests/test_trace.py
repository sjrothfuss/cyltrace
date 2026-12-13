import numpy as np
import pytest
import torch

from cyltrace.evaluate import match_rates
from cyltrace.io.amira import (
    decode_orientation_codes,
    orientation_code_table,
    read_lattice,
    read_spatial_graph,
    write_spatial_graph,
)
from cyltrace.trace import (
    TracedLine,
    TraceParameters,
    lines_to_label_volume,
    lines_to_spatial_graph,
    trace_lines,
)

SHAPE = (40, 60, 120)  # (z, y, x)


def ridge(shape, centers, peak=100.0, sigma=1.5):
    """Correlation field with Gaussian ridges along x at given (y, z) centers."""
    z, y, _ = np.indices(shape)
    field = np.zeros(shape)
    for yc, zc in centers:
        field = np.maximum(
            field, peak * np.exp(-((y - yc) ** 2 + (z - zc) ** 2) / (2 * sigma**2))
        )
    return field


def x_aligned():
    """Orientation index field (all 0) and a single +x direction."""
    return np.zeros(SHAPE, dtype=np.int64), np.array([[1.0, 0.0, 0.0]])


def params(**kw):
    defaults = dict(
        min_seed_correlation=60,
        min_continuation_quality=40,
        search_cone_length=10,
        search_cone_angle=37,
        min_distance=4,
    )
    defaults.update(kw)
    return TraceParameters(**defaults)


# --- orientation decoding ------------------------------------------------------


def test_decode_orientation_codes():
    hi_lo = lambda hi, lo: (hi << 8) | lo  # noqa: E731
    v = decode_orientation_codes(np.array([hi_lo(0, 0), hi_lo(90, 0), hi_lo(0, 90)]))
    np.testing.assert_allclose(v, [[1, 0, 0], [0, 1, 0], [0, 0, -1]], atol=1e-12)
    table = orientation_code_table()
    assert table.shape == (65536, 3)
    np.testing.assert_allclose(np.linalg.norm(table, axis=1), 1.0)


def test_decode_orientation_codes_rejects_bad_input():
    with pytest.raises(TypeError):
        decode_orientation_codes(np.array([1.5]))
    with pytest.raises(ValueError):
        decode_orientation_codes(np.array([70000]))


# --- synthetic tracing -----------------------------------------------------------


def test_straight_ridge_gives_one_straight_line():
    corr = ridge(SHAPE, [(30, 20)])
    lines = trace_lines(corr, *x_aligned(), params(), voxel_size=1.0)
    assert len(lines) == 1
    pts = lines[0].points
    np.testing.assert_array_equal(pts[:, 1], 30)
    np.testing.assert_array_equal(pts[:, 2], 20)
    assert pts[:, 0].min() < 10 and pts[:, 0].max() > SHAPE[2] - 11  # spans the box
    assert np.all(np.diff(pts[:, 0]) > 0)  # ordered end to end
    # Straight steps along the ridge: S equals the correlation (L = 1).
    interior = np.arange(len(pts)) != lines[0].seed_index
    np.testing.assert_allclose(lines[0].quality[interior], 100.0, rtol=1e-5)


def test_parallel_ridges_separate_vs_merged_by_min_distance():
    corr = ridge(SHAPE, [(20, 20), (40, 20)])
    assert len(trace_lines(corr, *x_aligned(), params(min_distance=4), 1.0)) == 2
    # Exclusion radius larger than the separation suppresses the second line.
    assert len(trace_lines(corr, *x_aligned(), params(min_distance=25), 1.0)) == 1


def test_gap_longer_than_cone_splits_line():
    corr = ridge(SHAPE, [(30, 20)])
    corr[:, :, 50:66] = 0  # 16-voxel gap
    assert len(trace_lines(corr, *x_aligned(), params(search_cone_length=10), 1.0)) == 2
    assert len(trace_lines(corr, *x_aligned(), params(search_cone_length=25), 1.0)) == 1


def test_partly_outside_cone_continues_to_volume_edge():
    # Ridge on the volume's y = 0, z = 0 edge: three quarters of every cone lies
    # outside. Tracing continues with the inside candidates and stops only when
    # the whole cone is outside, i.e. at the first and last x voxel.
    corr = ridge(SHAPE, [(0, 0)])
    lines = trace_lines(corr, *x_aligned(), params(), voxel_size=1.0)
    assert len(lines) == 1
    pts = lines[0].points
    np.testing.assert_array_equal(pts[:, 1:], 0)
    np.testing.assert_array_equal(pts[:, 0], np.arange(SHAPE[2]))


def test_thresholds():
    corr = ridge(SHAPE, [(30, 20)])
    assert trace_lines(corr, *x_aligned(), params(min_seed_correlation=100), 1.0) == []
    # Continuation threshold above the ridge: seeds trace nothing.
    assert (
        trace_lines(corr, *x_aligned(), params(min_continuation_quality=100), 1.0) == []
    )


def test_min_length_drops_short_lines():
    corr = ridge(SHAPE, [(30, 20)])
    corr[:, :, 30:] = 0
    kept = trace_lines(corr, *x_aligned(), params(min_length=20), voxel_size=1.0)
    assert len(kept) == 1
    assert trace_lines(corr, *x_aligned(), params(min_length=20), voxel_size=0.5) == []


def test_curved_ridge_followed_with_tangent_orientations():
    shape, radius, center = (30, 100, 100), 35.0, (50.0, 50.0)
    z, y, x = np.indices(shape)
    r = np.hypot(x - center[0], y - center[1])
    corr = 100 * np.exp(-((r - radius) ** 2 + (z - 15) ** 2) / (2 * 1.5**2))
    angle = np.arctan2(y - center[1], x - center[0])
    tangents = np.stack([-np.sin(angle), np.cos(angle), np.zeros_like(angle)], -1)
    index = np.arange(corr.size).reshape(shape)
    p = params(search_cone_length=8, search_cone_angle=60, min_seed_correlation=90)
    lines = trace_lines(corr, index, tangents.reshape(-1, 3), p, voxel_size=1.0)

    assert len(lines) == 1
    pts = lines[0].points
    dist = np.hypot(pts[:, 0] - center[0], pts[:, 1] - center[1])
    assert np.abs(dist - radius).max() < 1.5
    assert lines[0].length() > 0.9 * 2 * np.pi * radius  # most of the circle


def test_input_validation():
    corr = ridge(SHAPE, [(30, 20)])
    index, dirs = x_aligned()
    with pytest.raises(ValueError, match="same 3-D shape"):
        trace_lines(corr[:-1], index, dirs, params(), 1.0)
    with pytest.raises(ValueError, match="outside directions"):
        trace_lines(corr, index + 1, dirs, params(), 1.0)
    with pytest.raises(ValueError, match="search_cone_angle"):
        trace_lines(corr, index, dirs, params(search_cone_angle=200), 1.0)
    with pytest.raises(ValueError, match="shorter than one voxel"):
        trace_lines(corr, index, dirs, params(search_cone_length=0.5), 1.0)


def _line(*points):
    pts = np.asarray(points, dtype=float)
    return TracedLine(points=pts, quality=np.ones(len(pts)), seed_index=0)


def test_label_volume_draws_connected_one_voxel_lines():
    line = _line((0, 0, 0), (3, 1, 2), (3, 5, 2))  # (x, y, z)
    labels = lines_to_label_volume([line], (4, 7, 5))
    z, y, x = np.nonzero(labels)
    voxels = np.stack([x, y, z], 1)
    assert len(voxels) == 4 + 4  # one voxel per step along the longest axis
    for p in line.points.astype(int):
        assert labels[p[2], p[1], p[0]] == 1  # every vertex is drawn
    # 26-connected chain: walk it from the first vertex.
    seen, todo = {(0, 0, 0)}, [(0, 0, 0)]
    remaining = {tuple(v) for v in voxels}
    while todo:
        c = np.array(todo.pop())
        for v in list(remaining - seen):
            if np.abs(np.array(v) - c).max() == 1:
                seen.add(v)
                todo.append(v)
    assert seen == remaining


def test_label_volume_crossing_keeps_earlier_line():
    first = _line((0, 5, 5), (10, 5, 5))
    second = _line((5, 0, 5), (5, 10, 5))
    labels = lines_to_label_volume([first, second], (11, 11, 11))
    assert labels[5, 5, 5] == 1
    assert np.count_nonzero(labels == 1) == 11
    assert np.count_nonzero(labels == 2) == 10  # lost the shared voxel


def test_label_volume_errors_and_empty():
    assert not lines_to_label_volume([], (3, 4, 5)).any()
    with pytest.raises(ValueError, match="outside"):
        lines_to_label_volume([_line((0, 0, 0), (5, 0, 0))], (3, 4, 5))
    with pytest.raises(ValueError, match="too many filaments"):
        lines_to_label_volume([_line((0, 0, 0), (1, 0, 0))] * 65536, (3, 4, 5))


def test_label_volume_of_traced_ridges():
    corr = ridge(SHAPE, [(20, 20), (40, 20)])
    lines = trace_lines(corr, *x_aligned(), params(), voxel_size=1.0)
    labels = lines_to_label_volume(lines, SHAPE)
    assert set(np.unique(labels)) == {0, 1, 2}
    for i, line in enumerate(lines):  # straight lines along x
        y, z = line.points[0, 1:].astype(int)
        x0, x1 = line.points[:, 0].min().astype(int), line.points[:, 0].max()
        expected = np.zeros(SHAPE, bool)
        expected[z, y, x0 : int(x1) + 1] = True
        np.testing.assert_array_equal(labels == i + 1, expected)


def test_spatial_graph_export(tmp_path):
    corr = ridge(SHAPE, [(20, 20), (40, 20)])
    lines = trace_lines(corr, *x_aligned(), params(), voxel_size=2.0)
    graph = lines_to_spatial_graph(
        lines, origin=[10, 20, 30], voxel_size=2.0, units="nm"
    )
    write_spatial_graph(tmp_path / "lines.am", graph)
    back = read_spatial_graph(tmp_path / "lines.am")
    assert len(back.edges) == 2
    expected = np.array([10, 20, 30]) + 2.0 * lines[0].points
    np.testing.assert_allclose(back.edge_points(0), expected, atol=1e-4)
    np.testing.assert_allclose(
        back.edge_attributes["CurvedLength"][0], lines[0].length(2.0), rtol=1e-6
    )


@pytest.mark.gpu
def test_gpu_matches_cpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    corr = ridge(SHAPE, [(20, 20), (40, 25)])
    cpu = trace_lines(corr, *x_aligned(), params(), 1.0, device="cpu")
    gpu = trace_lines(corr, *x_aligned(), params(), 1.0, device="cuda")
    assert len(cpu) == len(gpu)
    for a, b in zip(cpu, gpu):
        np.testing.assert_array_equal(a.points, b.points)
        np.testing.assert_allclose(a.quality, b.quality, rtol=1e-5)


# --- Amira reference data --------------------------------------------------------

# (fields directory, lines directory, file stem, parameters) per reference run.
# Parameters are in each dataset's file units (tutorial files are 10x
# mislabeled). The _dc1/_dc5 runs retrace the tutorial fields with direction
# coefficient 0.1 / 0.5; _mw has its own (dual-axis wedge) fields.
_TUTORIAL = "microtubules_tutorial"
REFERENCE = {
    _TUTORIAL: (
        _TUTORIAL,
        _TUTORIAL,
        "MicrotubuleExample",
        TraceParameters(68, 45, 500, 0.3, 37, 0.1, 140, 0),
    ),
    f"{_TUTORIAL}_dc1": (
        _TUTORIAL,
        f"{_TUTORIAL}_dc1",
        "MicrotubuleExample",
        TraceParameters(68, 45, 500, 0.1, 37, 0.1, 140, 0),
    ),
    f"{_TUTORIAL}_dc5": (
        _TUTORIAL,
        f"{_TUTORIAL}_dc5",
        "MicrotubuleExample",
        TraceParameters(68, 45, 500, 0.5, 37, 0.1, 140, 0),
    ),
    f"{_TUTORIAL}_mw": (
        f"{_TUTORIAL}_mw",
        f"{_TUTORIAL}_mw",
        "MicrotubuleExample",
        # From the lines file's history (params.md there lists 500/140/0).
        TraceParameters(68, 45, 600, 0.3, 37, 0.1, 200, 600),
    ),
    "synapse_mts_p12": (
        "synapse_mts_p12",
        "synapse_mts_p12",
        "0615D166YP12_bin2.rec",
        TraceParameters(70, 55, 150, 0.3, 20, 0.1, 25, 360),
    ),
}


@pytest.mark.parametrize("run", sorted(REFERENCE))
def test_matches_amira_reference(amira_reference, run):
    fields_dir, lines_dir, stem, p = REFERENCE[run]
    f = amira_reference / fields_dir
    lines_file = amira_reference / lines_dir / f"{stem}.CorrelationLines.am"
    if not lines_file.is_file():
        pytest.skip(f"{lines_file} not present")
    corr = read_lattice(f / f"{stem}.CorrelationField.am")
    orient = read_lattice(f / f"{stem}.OrientationField.am")
    amira = read_spatial_graph(lines_file)
    vs = float(corr.voxel_size[0])

    lines = trace_lines(corr.data, orient.data, orientation_code_table(), p, vs)
    ours = [corr.origin + vs * line.points for line in lines]
    ref = [amira.edge_points(e) for e in range(len(amira.edges))]

    assert len(ours) == len(ref)
    rates = match_rates(ours, ref, radius=2 * vs, spacing=0.25 * vs)
    assert rates.false_positive_rate < 0.03
    assert rates.false_negative_rate < 0.03

    # Most lines are reproduced point for point, with Amira's quality values.
    q = amira.point_attributes["ContinuationQuality"]
    exact = 0
    for e, r in enumerate(ref):
        for line, pts in zip(lines, ours):
            for flip in (slice(None), slice(None, None, -1)):
                if pts.shape == r.shape and np.allclose(pts[flip], r, atol=1e-2):
                    exact += 1
                    qa = q[amira.edge_offsets[e] : amira.edge_offsets[e + 1]]
                    np.testing.assert_allclose(
                        line.quality[flip], qa, rtol=1e-4, atol=1e-3
                    )
    assert exact >= 0.7 * len(ref)


def test_progress_reports_every_seed_and_leaves_lines_unchanged():
    corr = ridge(SHAPE, [(30, 20)])
    plain = trace_lines(corr, *x_aligned(), params(), voxel_size=1.0)
    calls = []
    lines = trace_lines(
        corr, *x_aligned(), params(), voxel_size=1.0,
        progress=lambda *a: calls.append(a),
    )  # fmt: skip
    total = calls[0][1]
    assert [c[0] for c in calls] == list(range(1, total + 1))  # every seed, in order
    assert {c[1] for c in calls} == {total}
    n_lines = [c[2] for c in calls]
    assert n_lines == sorted(n_lines) and n_lines[-1] == len(lines) >= 1
    assert len(lines) == len(plain)
    for a, b in zip(lines, plain):
        np.testing.assert_array_equal(a.points, b.points)
