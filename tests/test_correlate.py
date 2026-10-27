import math

import numpy as np
import pytest
import torch

from cyltrace.correlate import (
    CylinderTemplate,
    cylinder_correlation,
    half_sphere_orientations,
    rasterize_cylinder,
)
from cyltrace.evaluate import match_rates
from cyltrace.io.amira import decode_orientation_codes, read_lattice, read_spatial_graph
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


def test_tiling_does_not_change_result():
    vol = tube_volume((1, 2, 0), noise=0.5)
    whole = cylinder_correlation(vol, MT, 1.0, angular_sampling=30)
    tiled = cylinder_correlation(vol, MT, 1.0, angular_sampling=30, tile_size=24)
    np.testing.assert_allclose(tiled.correlation, whole.correlation, atol=1e-4)
    assert np.mean(tiled.orientation_index == whole.orientation_index) > 0.999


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

# (stem, template in file units, wedge, trace parameters in file units)
REFERENCE = {
    "microtubules_tutorial": (
        "MicrotubuleExample",
        CylinderTemplate(600, 100, 125, 55, "dark"),
        None,
        TraceParameters(68, 45, 500, 0.3, 37, 0.1, 140, 0),
    ),
    "synapse_mts_p12": (
        "0615D166YP12_bin2.rec",
        CylinderTemplate(150, 14, 19, 8.6, "dark"),
        MissingWedge((-60.0, 60.0), "y", "solid"),
        TraceParameters(70, 55, 150, 0.3, 20, 0.1, 25, 360),
    ),
}


@pytest.mark.gpu
@pytest.mark.parametrize("dataset", sorted(REFERENCE))
def test_matches_amira_reference(amira_reference, dataset):
    needs_cuda()
    stem, template, wedge, trace_params = REFERENCE[dataset]
    d = amira_reference / dataset
    image = read_lattice(d / "input.am")
    amira_cc = read_lattice(d / f"{stem}.CorrelationField.am").data.astype(int)
    amira_codes = read_lattice(d / f"{stem}.OrientationField.am").data
    vs = float(image.voxel_size[0])

    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    res = cylinder_correlation(image.data, template, vs, wedge=wedge, devices=devices)

    # Away from the border (Amira's border handling is not reproduced), the
    # byte correlation agrees to within 1 and the orientation code is the same.
    b = math.ceil(math.hypot(template.length / 2, template.mask_radius) / vs) + 1
    inner = (slice(b, -b),) * 3
    diff = res.correlation_bytes()[inner].astype(int) - amira_cc[inner]
    assert np.mean(np.abs(diff) <= 1) > 0.95
    strong = amira_cc[inner] > trace_params.min_continuation_quality
    same = res.orientation_codes()[inner][strong] == amira_codes[inner][strong]
    assert same.mean() > 0.9

    # Tracing our fields reproduces Amira's lines.
    lines = trace_lines(
        res.correlation_bytes(), res.orientation_index, res.orientations.axes,
        trace_params, vs,
    )  # fmt: skip
    amira = read_spatial_graph(d / f"{stem}.CorrelationLines.am")
    ours = [image.origin + vs * line.points for line in lines]
    ref = [amira.edge_points(e) for e in range(len(amira.edges))]
    assert abs(len(ours) - len(ref)) <= 1
    rates = match_rates(ours, ref, radius=2 * vs, spacing=0.25 * vs)
    assert rates.false_positive_rate < 0.05
    assert rates.false_negative_rate < 0.05
