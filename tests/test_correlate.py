import math
import warnings
from typing import NamedTuple

import numpy as np
import pytest
import torch

from cyltrace import correlate
from cyltrace.correlate import (
    CylinderTemplate,
    cylinder_correlation,
    decode_orientation_codes,
    half_sphere_orientations,
    orientation_code_table,
    _tile_slices,
    rasterize_cylinder,
    template_half_width,
)
from cyltrace.evaluate import compare_lines
from cyltrace.io.amira import read_lattice, read_spatial_graph
from cyltrace.trace import TraceParameters, trace_lines
from cyltrace.wedge import MissingWedge

# Microtubule-like template in voxels (voxel_size 1).
MT = CylinderTemplate(length=16, outer_radius=4, mask_radius=6, inner_radius=2)


def needs_cuda(n=1):
    if not torch.cuda.is_available() or torch.cuda.device_count() < n:
        pytest.skip(f"needs {n} CUDA device(s)")


def tube_volume(direction, shape=(40, 48, 56), noise=0.0, seed=0):
    """Hollow tube (radii 2-4 voxels) through the volume centre."""
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    z, y, x = np.indices(shape).astype(float)
    p = np.stack([x, y, z], -1) - (np.array(shape[::-1]) - 1) / 2
    s = p @ d
    rho = np.sqrt(np.maximum((p * p).sum(-1) - s * s, 0))
    vol = ((rho >= 2) & (rho <= 4)).astype(float)
    if noise:
        vol += np.random.default_rng(seed).normal(0, noise, shape)
    return vol


# --- orientations ---------------------------------------------------------------


def test_half_sphere_orientations_match_amira_sampling():
    o = half_sphere_orientations(5.0)
    assert len(o) == 843  # Amira's 844 codes minus one duplicate axis
    assert len(set(o.codes.tolist())) == len(o)
    np.testing.assert_allclose(np.linalg.norm(o.axes, axis=1), 1.0)
    # Codes round azimuths to whole degrees: decoded axes stay within ~0.5°.
    cos = np.abs((decode_orientation_codes(o.codes) * o.axes).sum(1))
    assert np.degrees(np.arccos(np.clip(cos, -1, 1))).max() < 0.51
    # No two orientations are the same axis (sign-free). The closest pairs,
    # 0.69° apart, straddle the azimuth 0/180 seam next to the pole.
    gram = np.abs(o.axes @ o.axes.T) - np.eye(len(o))
    assert gram.max() < math.cos(math.radians(0.5))


def test_min_angle_to_z_restricts_search():
    o = half_sphere_orientations(5.0, min_angle_to_z=30)
    angle_to_z = np.degrees(np.arccos(np.abs(o.axes[:, 2])))
    assert angle_to_z.min() >= 30 - 1e-9
    assert len(o) < 843
    with pytest.raises(ValueError):
        half_sphere_orientations(0)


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


# --- template -------------------------------------------------------------------


def test_rasterized_cylinder_volumes():
    T, M = rasterize_cylinder((1, 1, 0), MT, voxel_size=1.0)
    assert T.shape == M.shape and T.shape[0] % 2 == 1
    wall = math.pi * (4**2 - 2**2) * 16
    mask = math.pi * 6**2 * 16
    assert T.sum().item() == pytest.approx(wall, rel=0.05)
    assert M.sum().item() == pytest.approx(mask, rel=0.05)
    assert set(torch.unique(M).tolist()) <= {0.0, 1.0}
    # Point symmetric about the centre voxel.
    torch.testing.assert_close(T, torch.flip(T, (0, 1, 2)))
    dark, _ = rasterize_cylinder(
        (1, 1, 0), MT.__class__(**{**MT.__dict__, "contrast": "dark"}), 1.0
    )
    torch.testing.assert_close(dark, -T)


def test_template_validation():
    with pytest.raises(ValueError):
        CylinderTemplate(10, outer_radius=4, mask_radius=3).validate()
    with pytest.raises(ValueError):
        CylinderTemplate(10, outer_radius=4, mask_radius=6, inner_radius=5).validate()
    with pytest.raises(ValueError):
        CylinderTemplate(10, 4, 6, contrast="grey").validate()


# --- correlation ----------------------------------------------------------------


@pytest.mark.parametrize("direction", [(1, 0, 0), (1, 1, 1), (0, 1, 2)])
def test_tube_found_with_its_orientation(direction):
    vol = tube_volume(direction, noise=0.3)
    res = cylinder_correlation(vol, MT, 1.0, angular_sampling=10)
    centre = tuple(n // 2 for n in vol.shape)
    # Binary voxel-centre tube vs partial-volume template: CC ~0.6-0.75 here.
    assert res.correlation[centre] > 0.55
    axis = res.orientations.axes[res.orientation_index[centre]]
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    assert np.degrees(np.arccos(abs(axis @ d))) < 10
    # The tube axis is a ridge: off-axis voxels correlate less.
    off = (centre[0], centre[1], centre[2])
    if direction == (1, 0, 0):
        off = (centre[0] + 5, centre[1], centre[2])
        assert res.correlation[off] < res.correlation[centre] - 0.3


def test_dark_contrast_inverts_sign():
    vol = tube_volume((1, 0, 0))
    bright = cylinder_correlation(vol, MT, 1.0, angular_sampling=15)
    dark = cylinder_correlation(
        -vol,
        MT.__class__(**{**MT.__dict__, "contrast": "dark"}),
        1.0,
        angular_sampling=15,
    )
    np.testing.assert_allclose(bright.correlation, dark.correlation, atol=1e-4)


def test_constant_region_has_zero_correlation():
    vol = np.zeros((30, 30, 60))
    vol[:, :, 40:] = np.random.default_rng(1).normal(size=(30, 30, 20))
    res = cylinder_correlation(vol, MT, 1.0, angular_sampling=20, std_threshold=1e-3)
    # Masks (reach <= 11 voxels) centred at x = 19, 20 see only the constant part.
    assert np.all(res.correlation[:, :, 19:21] == 0)
    assert np.all(res.correlation[:, :, 45:55] != 0)


def sparse_volume(shape=(64, 96, 96)):
    """A bright tube (values up to 254) and a faint speck in an empty volume."""
    vol = np.zeros(shape)
    vol[12:52, 28:76, 20:76] = 254 * tube_volume((1, 1, 0))
    vol[5, 5, 5] = 1
    return vol


@pytest.mark.parametrize("scale", [1.0, 1 / 254, 1e4])
def test_sparse_volume_correlation_is_bounded_and_scale_free(scale):
    vol = sparse_volume()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = cylinder_correlation(vol * scale, MT, 1.0, angular_sampling=30)
        ref = cylinder_correlation(vol, MT, 1.0, angular_sampling=30)
    assert res.correlation.max() <= 1.001
    np.testing.assert_allclose(res.correlation, ref.correlation, atol=1e-3)
    # Masks reach <= 11 voxels, so these see only empty volume.
    assert np.all(res.correlation[20:, :, 87:90] == 0)
    peak = np.unravel_index(res.correlation.argmax(), vol.shape)
    assert vol[tuple(slice(p - 4, p + 5) for p in peak)].any()


def test_default_std_threshold_is_one_percent_of_volume_std():
    vol = tube_volume((1, 0, 0)) + 1e-3 * tube_volume((0, 1, 0), noise=1.0)
    default = cylinder_correlation(vol, MT, 1.0, angular_sampling=30)
    explicit = cylinder_correlation(
        vol, MT, 1.0, angular_sampling=30, std_threshold=0.01 * vol.std()
    )
    np.testing.assert_array_equal(default.correlation, explicit.correlation)


def test_warns_when_correlation_exceeds_one(monkeypatch):
    def too_large(block, axes, *_):
        return torch.full(block.shape, 1.5), torch.zeros(block.shape, dtype=torch.int32)

    monkeypatch.setattr(correlate, "_correlate_block", too_large)
    with pytest.warns(UserWarning, match="maximum correlation is 1.500"):
        cylinder_correlation(tube_volume((1, 0, 0)), MT, 1.0, angular_sampling=30)


def test_tiling_does_not_change_result():
    vol = tube_volume((1, 2, 0), noise=0.5)
    whole = cylinder_correlation(vol, MT, 1.0, angular_sampling=30)
    tiled = cylinder_correlation(vol, MT, 1.0, angular_sampling=30, tile_size=24)
    np.testing.assert_allclose(tiled.correlation, whole.correlation, atol=1e-4)
    assert np.mean(tiled.orientation_index == whole.orientation_index) > 0.999


def _record_blocks(monkeypatch):
    """Record the shape of every block _correlate_block is asked to compute."""
    import cyltrace.correlate as correlate

    shapes, original = [], correlate._correlate_block

    def recording(block, *args):
        shapes.append(tuple(block.shape))
        return original(block, *args)

    monkeypatch.setattr(correlate, "_correlate_block", recording)
    return shapes


def test_unsplit_axes_get_no_halo(monkeypatch):
    vol = tube_volume((1, 2, 0), shape=(30, 60, 90), noise=0.5)
    whole = cylinder_correlation(vol, MT, 1.0, angular_sampling=30)
    shapes = _record_blocks(monkeypatch)
    tiled = cylinder_correlation(vol, MT, 1.0, angular_sampling=30, tile_size=30)
    h = template_half_width(MT, 1.0)
    assert 30 + 2 * h < 60
    # z is not split, so its blocks span it exactly; y and x carry a halo.
    assert shapes == [(30, 30 + 2 * h, 30 + 2 * h)] * 6
    np.testing.assert_allclose(tiled.correlation, whole.correlation, atol=1e-4)
    assert np.mean(tiled.orientation_index == whole.orientation_index) > 0.999


def test_halo_never_exceeds_the_axis(monkeypatch):
    vol = tube_volume((1, 2, 0), noise=0.5)  # shape (40, 48, 56)
    whole = cylinder_correlation(vol, MT, 1.0, angular_sampling=30)
    shapes = _record_blocks(monkeypatch)
    # Every axis is split, but 30 + 2h spans z and y, and x only partly
    # (tiles of 30 and 26 voxels: 52 and 48 < 56).
    tiled = cylinder_correlation(vol, MT, 1.0, angular_sampling=30, tile_size=30)
    h = template_half_width(MT, 1.0)
    assert len(shapes) == 8
    assert {s[0] for s in shapes} <= {40, 10 + 2 * h}
    assert {s[1] for s in shapes} <= {48, 18 + 2 * h}
    assert {s[2] for s in shapes} == {30 + 2 * h, 26 + 2 * h}
    np.testing.assert_allclose(tiled.correlation, whole.correlation, atol=1e-4)
    assert np.mean(tiled.orientation_index == whole.orientation_index) > 0.999


@pytest.mark.parametrize(
    "shape, h, voxels, expected",
    [
        ((264, 884, 884), 79, 117e6, (264, 442, 442)),  # MT at 10 A, 11 GB GPU
        ((200, 670, 670), 60, 117e6, (200, 670, 670)),  # fits whole
        # x must be cut to 75 before its blocks shrink; y and z stay whole.
        ((300, 300, 300), 79, 25e6, None),
    ],
)
def test_auto_tile_shape(monkeypatch, shape, h, voxels, expected):
    import cyltrace.correlate as correlate

    free = voxels * correlate._BYTES_PER_VOXEL / correlate._MEMORY_FRACTION
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (free, free))
    tile = correlate._auto_tile_shape(shape, h, [torch.device("cuda:0")])
    if expected is not None:
        assert tile == expected
    else:
        assert sorted(tile) == [75, 300, 300]
    assert np.prod([min(t + 2 * h, n) for t, n in zip(tile, shape)]) <= voxels


@pytest.mark.parametrize("tile_size", [None, 24])
def test_exclude_zeroes_correlation_and_keeps_the_rest(monkeypatch, tile_size):
    vol = tube_volume((1, 2, 0), noise=0.5)  # shape (40, 48, 56)
    whole = cylinder_correlation(vol, MT, 1.0, angular_sampling=30)
    z, y, x = np.indices(vol.shape)
    ball = (x - 44) ** 2 + (y - 24) ** 2 + (z - 20) ** 2 < 36
    if tile_size is None:
        exclude = np.ones(vol.shape, bool)
        exclude[10:30, 14:34, 36:56] = False  # small kept box ...
    else:
        exclude = np.zeros(vol.shape, bool)
        exclude[:, :, :30] = True  # ... or a large excluded slab
    exclude |= ball
    shapes = _record_blocks(monkeypatch)
    res = cylinder_correlation(
        vol, MT, 1.0, angular_sampling=30, tile_size=tile_size, exclude=exclude
    )
    assert np.all(res.correlation[exclude] == 0)
    assert np.all(res.orientation_index[exclude] == 0)
    np.testing.assert_allclose(
        res.correlation[~exclude], whole.correlation[~exclude], atol=1e-4
    )
    keep = res.orientation_index[~exclude] == whole.orientation_index[~exclude]
    assert keep.mean() > 0.999
    h = template_half_width(MT, 1.0)
    if tile_size is None:
        # Cropped to the kept box plus its halo, but never beyond the volume
        # (z has 40 voxels, fewer than 20 + 2h).
        assert shapes == [(40, 20 + 2 * h, 20 + 2 * h)]
    else:
        # 2 x 2 x 3 tiles; the tiles with x < 24 are skipped, x 24-47 cropped.
        assert len(shapes) == 2 * 2 * 2
        assert sorted({s[2] for s in shapes}) == [8 + 2 * h, 18 + 2 * h]


def test_exclude_everything_or_nothing(monkeypatch):
    vol = tube_volume((1, 0, 0))
    shapes = _record_blocks(monkeypatch)
    res = cylinder_correlation(
        vol, MT, 1.0, angular_sampling=30, exclude=np.ones(vol.shape, bool)
    )
    assert shapes == [] and not res.correlation.any()
    whole = cylinder_correlation(vol, MT, 1.0, angular_sampling=30)
    none = cylinder_correlation(
        vol, MT, 1.0, angular_sampling=30, exclude=np.zeros(vol.shape, bool)
    )
    np.testing.assert_array_equal(none.correlation, whole.correlation)
    assert shapes[-1] == vol.shape  # whole volume, no halo


def test_exclude_validation():
    vol = tube_volume((1, 0, 0))
    with pytest.raises(ValueError, match="shape"):
        cylinder_correlation(vol, MT, 1.0, exclude=np.zeros((4, 4, 4), bool))
    with pytest.raises(ValueError, match="boolean"):
        cylinder_correlation(vol, MT, 1.0, exclude=np.zeros(vol.shape))


def test_wedge_lowers_mismatch_for_wedged_data():
    """A tube imaged with a missing wedge matches a wedge-corrected template better."""
    from cyltrace.wedge import apply_wedge, wedge_weights

    wedge = MissingWedge((-45.0, 45.0), "y", "solid")
    vol = torch.as_tensor(tube_volume((0, 1, 1), shape=(48, 48, 48)))
    vol = apply_wedge(vol, wedge_weights(wedge, vol.shape).double()).numpy()
    plain = cylinder_correlation(vol, MT, 1.0, angular_sampling=15)
    corrected = cylinder_correlation(vol, MT, 1.0, angular_sampling=15, wedge=wedge)
    c = (24, 24, 24)
    assert corrected.correlation[c] > plain.correlation[c] + 0.05


def test_correlation_input_validation():
    with pytest.raises(ValueError):
        cylinder_correlation(np.zeros((8, 8)), MT, 1.0)
    with pytest.raises(ValueError, match="exceeds"):
        cylinder_correlation(np.random.rand(10, 10, 10), MT, 1.0)
    with pytest.raises(ValueError, match="constant"):
        cylinder_correlation(np.ones((30, 30, 30)), MT, 1.0)
    with pytest.raises(ValueError, match="non-finite"):
        vol = np.random.rand(30, 30, 30)
        vol[0, 0, 0] = np.nan
        cylinder_correlation(vol, MT, 1.0)


def test_correlation_bytes_and_codes():
    vol = tube_volume((1, 0, 0), noise=0.3)
    res = cylinder_correlation(vol, MT, 1.0, angular_sampling=15)
    b = res.correlation_bytes()
    assert b.dtype == np.uint8
    np.testing.assert_array_equal(b, np.clip(np.rint(255 * res.correlation), 0, 255))
    codes = res.orientation_codes()
    assert codes.dtype == np.uint16
    np.testing.assert_array_equal(codes, res.orientations.codes[res.orientation_index])


@pytest.mark.gpu
def test_multi_gpu_matches_cpu():
    needs_cuda(2)
    vol = tube_volume((1, 1, 0), noise=0.5)
    cpu = cylinder_correlation(vol, MT, 1.0, angular_sampling=15)
    gpu = cylinder_correlation(
        vol, MT, 1.0, angular_sampling=15, devices=["cuda:0", "cuda:1"]
    )
    np.testing.assert_allclose(gpu.correlation, cpu.correlation, atol=1e-4)
    assert np.mean(gpu.orientation_index == cpu.orientation_index) > 0.999


# --- Amira reference data (GPU: 843 orientations on full volumes) ----------------


class Ref(NamedTuple):
    """One Amira Cylinder Correlation run; lengths in the dataset's file units."""

    input: str
    stem: str
    template: CylinderTemplate
    wedge: MissingWedge | None
    within_1: float  # min fraction of interior bytes within ±1 of Amira
    same_code: float  # min fraction of strong voxels with Amira's orientation
    trace: TraceParameters | None = None  # from the lines file's history
    lines: str | None = None
    exact_lines: bool = True  # False: Amira traced a masked field (FNR only)
    line_rates: float = 0.05  # max FPR/FNR of lines traced on our fields
    std_threshold: float = 1e-5


_TUT = "microtubules_tutorial/MicrotubuleExample"
_P26 = "easymode_actin_ltp_p26/Position_26_bin2_corrected_supercrop__actin"
REFERENCE = {
    "microtubules_tutorial": Ref(
        "microtubules_tutorial/input.am", _TUT,
        CylinderTemplate(600, 100, 125, 55, "dark"), None, 0.95, 0.9,
        TraceParameters(68, 45, 500, 0.3, 37, 0.1, 140, 0),
        f"{_TUT}.CorrelationLines.am",
    ),
    "microtubules_tutorial_mw": Ref(
        "microtubules_tutorial/input.am", "microtubules_tutorial_mw/MicrotubuleExample",
        CylinderTemplate(600, 100, 125, 55, "dark"),
        MissingWedge((-60.0, 60.0), "xy", "solid"), 0.95, 0.9,
        TraceParameters(68, 45, 600, 0.3, 37, 0.1, 200, 600),
        "microtubules_tutorial_mw/MicrotubuleExample.CorrelationLines.am",
        # 600-unit steps: a ±1 byte difference can shift a step sideways by
        # > 2 voxels (FPR 5.2 %, FNR 2.0 %; Amira's own fields: 1.9 %, 0 %).
        line_rates=0.075,
    ),
    "synapse_mts_p12": Ref(
        "synapse_mts_p12/input.am", "synapse_mts_p12/0615D166YP12_bin2.rec",
        CylinderTemplate(150, 14, 19, 8.6, "dark"),
        MissingWedge((-60.0, 60.0), "y", "solid"), 0.95, 0.9,
        TraceParameters(70, 55, 150, 0.3, 20, 0.1, 25, 360),
        "synapse_mts_p12/0615D166YP12_bin2.rec.CorrelationLines.am",
        std_threshold=1e-4,  # from the fields' history
    ),
    # Thin actin templates (3-voxel radius) on smooth or sparse inputs fit
    # less tightly: ~1.7-2.3 bytes rms per orientation vs ~0.4 for microtubules.
    "actin_p74": Ref(
        "actin_p74/input.am", "actin_p74/P74_psd_crop",
        CylinderTemplate(42, 4, 6, 0, "dark"),
        MissingWedge((-52.0, 50.0), "y", "solid"), 0.9, 0.85,
    ),
    "easymode_actin_ltp_p26": Ref(
        f"{_P26}.mrc.am", _P26, CylinderTemplate(50, 4, 7, 0, "bright"), None,
        0.8, 0.9, TraceParameters(106, 90, 60, 0.2, 37, 0.1, 8, 70),
        "easymode_actin_ltp_p26/actin-correlation-field-masked-foo.CorrelationLines.am",
        exact_lines=False,
    ),
}  # fmt: skip


@pytest.mark.gpu
@pytest.mark.parametrize("dataset", sorted(REFERENCE))
def test_matches_amira_reference(amira_reference, dataset):
    needs_cuda()
    ref = REFERENCE[dataset]
    image = read_lattice(amira_reference / ref.input)
    amira_cc = read_lattice(amira_reference / f"{ref.stem}.CorrelationField.am")
    amira_codes = read_lattice(amira_reference / f"{ref.stem}.OrientationField.am").data
    vs = float(image.voxel_size[0])

    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    res = cylinder_correlation(
        image.data,
        ref.template,
        vs,
        wedge=ref.wedge,
        std_threshold=ref.std_threshold,
        devices=devices,
    )

    # Away from the border (Amira's border handling is not reproduced), the
    # byte correlation agrees to within 1 and the orientation code is the same.
    b = template_half_width(ref.template, vs) + 1
    inner = (slice(b, -b),) * 3
    c = amira_cc.data[inner].astype(int)
    diff = res.correlation_bytes()[inner].astype(int) - c
    assert np.mean(np.abs(diff) <= 1) > ref.within_1
    assert np.mean(np.abs(diff) <= 3) > 0.9
    strong = c > 45
    same = res.orientation_codes()[inner][strong] == amira_codes[inner][strong]
    assert same.mean() > ref.same_code

    if ref.lines is None:
        return
    # Tracing our fields reproduces Amira's lines.
    lines = trace_lines(
        res.correlation_bytes(), res.orientation_index, res.orientations.axes,
        ref.trace, vs,
    )  # fmt: skip
    amira = read_spatial_graph(amira_reference / ref.lines)
    ours = [image.origin + vs * line.points for line in lines]
    amira_lines = [amira.edge_points(e) for e in range(len(amira.edges))]
    result = compare_lines(ours, amira_lines, radius=2 * vs)
    if ref.exact_lines:
        assert abs(len(ours) - len(amira_lines)) <= 1
        assert result.weber_fpr < ref.line_rates, result.summary()
        assert result.weber_fnr < ref.line_rates, result.summary()
    else:
        assert result.weber_fnr < 0.1, result.summary()


def test_progress_reports_every_orientation_and_leaves_result_unchanged():
    vol = tube_volume((1, 2, 0), noise=0.5)
    calls = []
    plain = cylinder_correlation(vol, MT, 1.0, angular_sampling=30)
    res = cylinder_correlation(
        vol, MT, 1.0, angular_sampling=30, progress=lambda d, t: calls.append((d, t))
    )
    n = len(res.orientations)
    assert calls == [(i, n) for i in range(1, n + 1)]
    np.testing.assert_array_equal(res.correlation, plain.correlation)
    np.testing.assert_array_equal(res.orientation_index, plain.orientation_index)


def test_progress_total_counts_tiles():
    vol = tube_volume((1, 2, 0), noise=0.5)
    calls = []
    res = cylinder_correlation(
        vol, MT, 1.0, angular_sampling=30, tile_size=24,
        progress=lambda d, t: calls.append((d, t)),
    )  # fmt: skip
    n_tiles = len(_tile_slices(vol.shape, (24, 24, 24)))
    assert n_tiles > 1
    assert {t for _, t in calls} == {n_tiles * len(res.orientations)}
    assert [d for d, _ in calls] == list(range(1, len(calls) + 1))
    assert calls[-1][0] == calls[-1][1]
