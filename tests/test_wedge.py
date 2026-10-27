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
