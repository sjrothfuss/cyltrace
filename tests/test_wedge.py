import math

import numpy as np
import pytest
import torch

from cyltrace.wedge import MissingWedge, apply_wedge, read_tilt_angles, wedge_weights

N = 32


def weight_at(weights, angle_deg, radius=0.25, tilt_axis="y"):
    """Weight at Fourier direction (cos a, sin a) in (k_a, k_z), |k| = radius."""
    a = math.radians(angle_deg)
    ka, kz = radius * math.cos(a), radius * math.sin(a)
    if ka < 0:  # rfft half: use the Friedel mate
        ka, kz = -ka, -kz
    iz = int(round(kz * N)) % N
    ia = int(round(ka * N))
    return float(weights[iz, 0, ia] if tilt_axis == "y" else weights[iz, ia, 0])


@pytest.mark.parametrize("model", ["solid", "slices"])
@pytest.mark.parametrize("tilt_axis", ["y", "x"])
def test_one_sided_tilt_range_samples_one_side(model, tilt_axis):
    wedge = MissingWedge(tuple(np.arange(0.0, 61.0, 1.0)), tilt_axis, model)
    w = wedge_weights(wedge, (N, N, N))
    assert w.shape == (N, N, N // 2 + 1)
    assert weight_at(w, 30, tilt_axis=tilt_axis) == pytest.approx(1.0)
    assert weight_at(w, -30, tilt_axis=tilt_axis) == pytest.approx(0.0)
    assert weight_at(w, 80, tilt_axis=tilt_axis) == pytest.approx(0.0)


def weight_elevated(weights, angle_deg, along_axis, elevation_deg, tilt_axis):
    """Weight at in-frame angle ``angle_deg`` with a component along the tilt axis.

    The frame is the one where the elevated tilt axis lies in the xy plane.
    """
    a, e = math.radians(angle_deg), math.radians(elevation_deg)
    ka, kz_r = 0.25 * math.cos(a), 0.25 * math.sin(a)
    kt = along_axis
    k_tilt = math.cos(e) * kt - math.sin(e) * kz_r  # lab component along axis
    kz = math.sin(e) * kt + math.cos(e) * kz_r
    kx, ky = (ka, k_tilt) if tilt_axis == "y" else (k_tilt, ka)
    if kx < 0:  # rfft half: use the Friedel mate
        kx, ky, kz = -kx, -ky, -kz
    iz, iy, ix = (int(round(k * N)) % N for k in (kz, ky, kx))
    return float(weights[iz, iy, ix])


@pytest.mark.parametrize("model", ["solid", "slices"])
@pytest.mark.parametrize("tilt_axis", ["y", "x"])
def test_axis_elevation_tips_the_sampled_planes(model, tilt_axis):
    tilts = tuple(np.arange(0.0, 61.0, 1.0))
    w = wedge_weights(MissingWedge(tilts, tilt_axis, model, 20.0), (N, N, N))
    for along in (0.0, 0.2):
        assert weight_elevated(w, 30, along, 20.0, tilt_axis) == pytest.approx(1.0)
        assert weight_elevated(w, -30, along, 20.0, tilt_axis) == pytest.approx(0.0)
    # Off the axis-perpendicular plane, ignoring the elevation misclassifies:
    # in-frame -10° (unsampled) lies at lab angle +6° (sampled when flat).
    assert weight_elevated(w, -10, 0.2, 20.0, tilt_axis) == pytest.approx(0.0)
    flat = wedge_weights(MissingWedge(tilts, tilt_axis, model), (N, N, N))
    assert weight_elevated(flat, -10, 0.2, 20.0, tilt_axis) == pytest.approx(1.0)


@pytest.mark.parametrize("model", ["solid", "slices"])
def test_dual_axis_is_union_of_single_axes(model):
    tilts = tuple(np.arange(-60.0, 61.0, 3.0))
    x, y, xy = (
        wedge_weights(MissingWedge(tilts, axis, model), (N, N, N))
        for axis in ("x", "y", "xy")
    )
    torch.testing.assert_close(xy, torch.maximum(x, y))
    assert (xy > x).any() and (xy > y).any()
    # Steep along both k_x and k_y (missing pyramid): unsampled.
    assert weight_at(xy, 80) == pytest.approx(0.0)
    assert weight_at(xy, 80, tilt_axis="x") == pytest.approx(0.0)


def test_slices_fill_wedge_at_low_frequency_and_leave_gaps_at_high():
    tilts = tuple(np.arange(-60.0, 61.0, 6.0))
    solid = wedge_weights(MissingWedge(tilts, "y", "solid"), (N, N, N))
    slices = wedge_weights(MissingWedge(tilts, "y", "slices"), (N, N, N))
    kz = torch.fft.fftfreq(N)[:, None, None]
    ky = torch.fft.fftfreq(N)[None, :, None]
    kx = torch.fft.rfftfreq(N)[None, None, :]
    r = torch.sqrt(kx**2 + ky**2 + kz**2).expand(solid.shape)
    inside = solid > 0
    low = inside & (r < 0.1)
    high = inside & (r > 0.4)
    assert slices[low].mean() > 0.99
    assert slices[high].mean() < 0.9
    assert slices.max() <= 1.0 and slices.min() >= 0.0


def test_apply_wedge_with_full_sampling_is_identity():
    vol = torch.randn(N, N, N, dtype=torch.float64)
    full = MissingWedge((-90.0, 90.0), "y", "solid")
    out = apply_wedge(vol, wedge_weights(full, vol.shape).double())
    torch.testing.assert_close(out, vol)


def test_wedge_validation():
    with pytest.raises(ValueError):
        MissingWedge((), "y").validate()
    with pytest.raises(ValueError):
        MissingWedge((0.0,), "z").validate()
    with pytest.raises(ValueError):
        MissingWedge((100.0,), "y").validate()
    with pytest.raises(ValueError):
        wedge_weights(MissingWedge((0.0,), "y", "slices"), (8, 8, 10))
    with pytest.raises(ValueError):
        MissingWedge((0.0,), "y", axis_elevation=60.0).validate()


def test_read_tilt_angles(tmp_path):
    tlt = tmp_path / "a.tlt"
    tlt.write_text(" -60.0\n -58.0\n  0.5\n 61.0\n")
    np.testing.assert_allclose(read_tilt_angles(tlt), [-60, -58, 0.5, 61])
    mdoc = tmp_path / "a.mdoc"
    mdoc.write_text(
        "PixelSpacing = 3.3\nImageSize = 10 10\n\n"
        "[ZValue = 0]\nTiltAngle = -0.21\nPixelSpacing = 3.3\n\n"
        "[ZValue = 1]\nTiltAngle = 2.5\nPixelSpacing = 3.3\n"
    )
    np.testing.assert_allclose(read_tilt_angles(mdoc), [-0.21, 2.5])
    empty = tmp_path / "e.tlt"
    empty.write_text("\n")
    with pytest.raises(ValueError):
        read_tilt_angles(empty)
