import numpy as np
import pytest
import torch

from cyltrace.wedge import MissingWedge, wedge_weights
from cyltrace.wedge_estimate import estimate_wedge

N = 128
# Asymmetric, 4° steps: resolved by a 128-voxel box at high frequency.
TILTS = tuple(np.arange(-52.0, 46.0, 4.0))


def wedged_noise(wedge, seed=0, floor=0.02):
    """White noise sampled through ``wedge``, plus a weak isotropic floor."""
    g = torch.Generator().manual_seed(seed)
    noise = torch.randn((N, N, N), generator=g)
    w = wedge_weights(wedge, (N, N, N))
    vol = torch.fft.irfftn(torch.fft.rfftn(noise) * w, s=(N, N, N))
    vol += floor * vol.std() * torch.randn((N, N, N), generator=g)
    return vol.numpy()


@pytest.mark.parametrize("tilt_axis, elevation", [("y", 0.0), ("y", 4.0), ("x", -3.0)])
def test_recovers_axis_elevation_range_and_angles(tilt_axis, elevation):
    vol = wedged_noise(MissingWedge(TILTS, tilt_axis, "slices", elevation))
    est = estimate_wedge(vol, tile_size=N)
    assert est.tilt_axis == tilt_axis
    assert est.axis_elevation == pytest.approx(elevation, abs=0.5)
    assert est.tilt_range[0] == pytest.approx(min(TILTS), abs=2.0)
    assert est.tilt_range[1] == pytest.approx(max(TILTS), abs=2.0)
    assert est.tilt_angles is not None
    found = np.array(est.tilt_angles)
    err = np.abs(found[:, None] - np.array(TILTS)[None]).min(1)
    # Within half the grid's angular resolution at |k| = 0.45 (~1°); no spurious.
    assert np.all(err < 0.5)
    assert len(found) >= len(TILTS) - 2  # weakest edge views may be missed
    wedge = est.to_wedge()
    assert wedge.model == "slices" and wedge.axis_elevation == est.axis_elevation


def test_solid_wedge_gives_range_without_angles():
    vol = wedged_noise(MissingWedge((-50.0, 55.0), "y", "solid"))
    est = estimate_wedge(vol, tile_size=N)
    assert est.tilt_axis == "y"
    assert est.tilt_angles is None
    assert est.tilt_range[0] == pytest.approx(-50, abs=2.0)
    assert est.tilt_range[1] == pytest.approx(55, abs=2.0)
    assert est.to_wedge().model == "solid"
    with pytest.raises(ValueError, match="no resolved"):
        est.to_wedge("slices")


def test_dual_axis_detected():
    vol = wedged_noise(MissingWedge((-60.0, 60.0), "xy", "solid"))
    est = estimate_wedge(vol, tile_size=N)
    assert est.tilt_axis == "xy"
    for lo, hi in est.axis_ranges.values():
        assert lo == pytest.approx(-60, abs=3.0) and hi == pytest.approx(60, abs=3.0)


def test_no_wedge_is_an_error():
    vol = np.random.default_rng(0).normal(size=(64, 64, 64))
    with pytest.raises(ValueError, match="no sharp missing-wedge edge"):
        estimate_wedge(vol, tile_size=64)
    with pytest.raises(ValueError):
        estimate_wedge(np.zeros((8, 8)))
    with pytest.raises(ValueError):
        estimate_wedge(vol, band=(0.3, 0.2))
