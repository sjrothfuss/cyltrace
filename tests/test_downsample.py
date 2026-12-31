import numpy as np
import pytest

from cyltrace.cli import main
from cyltrace.downsample import InputGrid, downsample, downsample_mask
from cyltrace.io.amira import read_spatial_graph
from cyltrace.presets import SPECIES_PRESETS


def test_integer_factor_is_block_averaging():
    vol = np.random.default_rng(0).normal(size=(40, 9, 12))
    out = downsample(vol, 2)
    assert out.dtype == np.float32 and out.shape == (20, 4, 6)
    blocks = vol[:, :8].reshape(20, 2, 4, 2, 6, 2).mean((1, 3, 5))
    np.testing.assert_allclose(out, blocks, atol=1e-6)


@pytest.mark.parametrize("factor", [1.0, 1.3, 1.894, 2.0, 3.7])
def test_coarse_voxels_sit_where_the_grid_says(factor):
    # Averaging a coordinate ramp gives each coarse voxel's centre of mass. With
    # a fractional factor, partly covered voxels shift it by up to 1/8 voxel.
    shape = (37, 41, 53)
    grid = InputGrid(shape, factor)
    for axis, ramp in enumerate(np.indices(shape)):
        out = downsample(ramp, factor)
        assert out.shape == grid.coarse_shape
        error = out - grid.to_input(np.indices(out.shape)[axis])
        assert np.abs(error).max() <= (1e-4 if factor == int(factor) else 0.125)
        assert abs(error.mean()) < 0.03


def test_empty_regions_stay_exactly_empty():
    vol = np.zeros((40, 40, 40), dtype=np.uint8)
    vol[:, :, :10] = 255
    assert (downsample(vol, 1.9)[:, :, 6:] == 0).all()


def test_read_only_and_flipped_input():
    vol = np.random.default_rng(0).normal(size=(20, 21, 22))
    flipped = vol[:, ::-1]
    flipped.flags.writeable = False
    np.testing.assert_array_equal(downsample(flipped, 2), downsample(flipped.copy(), 2))


def test_mask_keeps_one_voxel_membranes_closed():
    mask = np.zeros((20, 20, 30), dtype=bool)
    mask[:, :, 13] = True
    coarse = downsample_mask(mask, 1.9)
    assert coarse.dtype == bool
    # Coarse voxels 6 and 7 cover input edges 11.4-13.3 and 13.3-15.2.
    np.testing.assert_array_equal(np.flatnonzero(coarse.any((0, 1))), [6, 7])
    assert coarse[:, :, 6:8].all()


def test_grid_survives_the_header_label():
    grid = InputGrid((12345, 12345, 12345), 25 / 13.1981811)
    label = grid.to_label()
    assert len(label) <= 80
    back = InputGrid.from_label(label)
    assert back.shape == grid.shape and back.factor == pytest.approx(grid.factor)
    assert InputGrid.from_label("Created by mrcfile.py") is None


def test_errors():
    vol = np.zeros((10, 10, 10))
    with pytest.raises(ValueError, match="factor"):
        downsample(vol, 0.5)
    with pytest.raises(ValueError, match="3-D"):
        downsample(vol[0], 2)
    with pytest.raises(ValueError, match="smaller than one coarse voxel"):
        downsample(vol, 11)


# --- command line --------------------------------------------------------------

SHAPE = (62, 80, 97)  # 0.55 nm voxels
AXIS_YZ = (45.0, 30.0)  # tube along x, off centre


def _write_tube(path, shape=SHAPE):
    import mrcfile

    z, y, _ = np.indices(shape)
    rho = 0.55 * np.hypot(y - AXIS_YZ[0], z - AXIS_YZ[1])
    with mrcfile.new(path) as mrc:
        mrc.set_data(((rho >= 2) & (rho <= 4)).astype(np.float32))
        mrc.voxel_size = 5.5
        mrc.header.origin = (100.0, 200.0, 300.0)


def _run(tmp_path, out, *extra, command="run"):
    return main([
        command, str(tmp_path / "tomo.mrc"), "-o", str(tmp_path / out),
        "--wedge", "none", "--device", "-1", "--length", "16",
        "--outer-radius", "4", "--inner-radius", "2", "--mask-radius", "6",
        "--angular-sampling", "15", *extra,
    ])  # fmt: skip


TRACE = ("--cone-length", "8", "--min-distance", "6")


def _points(path):
    import starfile

    tables = starfile.read(path)
    pts = tables["particles"]
    names = ["rlnCoordinateX", "rlnCoordinateY", "rlnCoordinateZ"]
    return float(tables["optics"]["rlnImagePixelSize"].iloc[0]), pts[names].to_numpy()


def test_run_writes_lines_on_the_input_grid(tmp_path):
    import mrcfile

    _write_tube(tmp_path / "tomo.mrc")
    assert _run(tmp_path, "a", *TRACE, "--downsample-to", "10", "--amira") == 0
    with mrcfile.open(tmp_path / "a_CorrelationField.mrc") as mrc:
        assert mrc.data.shape == (34, 44, 53)
        assert float(mrc.voxel_size.x) == pytest.approx(10)
    pixel, xyz = _points(tmp_path / "a_CorrelationLines.star")
    assert pixel == pytest.approx(5.5)
    np.testing.assert_allclose(np.median(xyz[:, 1:], axis=0), AXIS_YZ, atol=1.0)
    assert np.ptp(xyz[:, 0]) > 60
    with (
        mrcfile.open(tmp_path / "a_CorrelationLines.mrc") as mask,
        mrcfile.open(tmp_path / "tomo.mrc") as tomo,
    ):
        assert mask.data.shape == tomo.data.shape
        assert float(mask.voxel_size.x) == pytest.approx(5.5)
        for axis, value in zip("xyz", (100, 200, 300)):
            assert float(mask.header.origin[axis]) == pytest.approx(value, abs=1e-3)
        assert (mask.data == 1).any()
    # The Amira graph is in nm: header origin + input voxels.
    graph = read_spatial_graph(tmp_path / "a_CorrelationLines.am")
    np.testing.assert_allclose(graph.points, [10, 20, 30] + 0.55 * xyz, atol=1e-3)

    # 'trace' on the saved fields finds the input's grid in their headers.
    fields = [str(tmp_path / f"a_{n}Field.mrc") for n in ("Correlation", "Orientation")]
    trace = ["trace", "--correlation", fields[0], "--orientation", fields[1]]
    assert main([*trace, "-o", str(tmp_path / "b"), "--device", "-1", *TRACE]) == 0
    pixel, again = _points(tmp_path / "b_CorrelationLines.star")
    assert pixel == pytest.approx(5.5)
    np.testing.assert_allclose(again, xyz, atol=1e-4)
    with mrcfile.open(tmp_path / "b_CorrelationLines.mrc") as mask:
        assert mask.data.shape == SHAPE

    # So does 'trace' on the .am fields.
    fields = [f.replace(".mrc", ".am") for f in fields]
    trace = ["trace", "--correlation", fields[0], "--orientation", fields[1]]
    assert main([*trace, "-o", str(tmp_path / "c"), "--device", "-1", *TRACE]) == 0
    pixel, again = _points(tmp_path / "c_CorrelationLines.star")
    assert pixel == pytest.approx(5.5)
    np.testing.assert_allclose(again, xyz, atol=1e-4)
    with mrcfile.open(tmp_path / "c_CorrelationLines.mrc") as mask:
        assert mask.data.shape == SHAPE


def test_mask_applies_to_a_downsampled_run(tmp_path):
    import mrcfile

    _write_tube(tmp_path / "tomo.mrc")
    mask = np.zeros(SHAPE, dtype=np.int16)
    mask[:, :, 50:] = 1
    with mrcfile.new(tmp_path / "mask.mrc") as mrc:
        mrc.set_data(mask)
    extra = ("--downsample-to", "10", "--mask", str(tmp_path / "mask.mrc"))
    assert _run(tmp_path, "m", *extra, command="correlate") == 0
    with mrcfile.open(tmp_path / "m_CorrelationField.mrc") as mrc:
        cc = mrc.data
        assert (cc[:, :, 27:] == 0).all() and cc[:, :, :27].any()  # 50 / 1.818


@pytest.mark.parametrize(
    "extra, pixel",
    [
        ((), 5.5),  # no species: off
        (("--species", "actin"), 5.5),
        (("--species", "microtubule"), 25.0),
        (("--species", "microtubule", "--downsample-to", "0"), 5.5),
        (("--species", "microtubule", "--downsample-to", "10"), 10.0),
        (("--downsample-to", "3"), 5.5),  # never upsamples
    ],
)
def test_when_downsampling_happens(tmp_path, monkeypatch, extra, pixel):
    from cyltrace import cli

    class Stop(Exception):
        pass

    def spy(volume, template, voxel_size, **_):
        assert voxel_size * 10 == pytest.approx(pixel)
        raise Stop

    monkeypatch.setattr(cli, "cylinder_correlation", spy)
    _write_tube(tmp_path / "tomo.mrc")
    small = ("--length", "10", "--outer-radius", "4", "--mask-radius", "6")
    with pytest.raises(Stop):
        _run(tmp_path, "s", *extra, *small, command="correlate")


def test_microtubule_preset_leaves_nearly_coarse_input_alone():
    from argparse import Namespace

    from cyltrace.cli import _downsampling_factor

    args = Namespace(downsample_to=None, species="microtubule")
    assert SPECIES_PRESETS["microtubule"].downsample_to == 2.5
    assert _downsampling_factor(args, 2.1) == 1.0
    assert _downsampling_factor(args, 6.0) == 1.0
    assert _downsampling_factor(args, 1.25) == pytest.approx(2)


def test_negative_downsampling_is_an_error(tmp_path):
    _write_tube(tmp_path / "tomo.mrc")
    with pytest.raises(SystemExit, match="--downsample-to must be >= 0"):
        _run(tmp_path, "n", "--downsample-to", "-1", command="correlate")
