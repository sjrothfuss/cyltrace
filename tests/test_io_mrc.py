import numpy as np
import pytest

from cyltrace.io.amira import AmiraLattice
from cyltrace.io.mrc import read_mrc_lattice, write_mrc_lattice


def _lattice(dtype, units="nm"):
    data = (np.arange(4 * 5 * 6) % 251).reshape(4, 5, 6).astype(dtype)
    # voxel 2 nm; origin (4, 6, 8) nm
    bbox = (4.0, 4.0 + 2 * 5, 6.0, 6.0 + 2 * 4, 8.0, 8.0 + 2 * 3)
    return AmiraLattice(data, bbox, units)


@pytest.mark.parametrize("dtype", [np.uint16, np.int16, np.float32])
def test_round_trip_converts_nm_to_angstrom(tmp_path, dtype):
    lat = _lattice(dtype)
    write_mrc_lattice(tmp_path / "a.mrc", lat)
    back = read_mrc_lattice(tmp_path / "a.mrc")
    assert back.units == "Angstrom"
    assert back.data.dtype == dtype
    np.testing.assert_array_equal(back.data, lat.data)
    np.testing.assert_allclose(back.bounding_box, np.array(lat.bounding_box) * 10)
    np.testing.assert_allclose(back.voxel_size, [20, 20, 20])


def test_uint8_is_stored_unsigned_16_bit_with_values_intact(tmp_path):
    lat = _lattice(np.uint8)
    lat.data[0, 0, :3] = [0, 128, 255]  # would flip sign if read as signed bytes
    write_mrc_lattice(tmp_path / "a.mrc", lat)
    back = read_mrc_lattice(tmp_path / "a.mrc")
    assert back.data.dtype == np.uint16
    np.testing.assert_array_equal(back.data, lat.data)


def test_float64_is_written_as_float32(tmp_path):
    write_mrc_lattice(tmp_path / "a.mrc", _lattice(np.float64))
    assert read_mrc_lattice(tmp_path / "a.mrc").data.dtype == np.float32


def test_unknown_units_warn_and_stay_unconverted(tmp_path):
    with pytest.warns(UserWarning, match="unknown units"):
        write_mrc_lattice(tmp_path / "a.mrc", _lattice(np.float32, units=None))
    np.testing.assert_allclose(
        read_mrc_lattice(tmp_path / "a.mrc").voxel_size, [2, 2, 2]
    )


def test_write_errors(tmp_path):
    with pytest.raises(ValueError, match="no MRC equivalent"):
        write_mrc_lattice(tmp_path / "a.mrc", _lattice(np.int64))
    flat = AmiraLattice(np.zeros((4, 5), np.float32), (0,) * 6, "nm")
    with pytest.raises(ValueError, match="must be"):
        write_mrc_lattice(tmp_path / "a.mrc", flat)


def test_read_byte_mrc_needs_sign(tmp_path):
    import mrcfile

    with mrcfile.new(tmp_path / "b.mrc") as mrc:
        mrc.set_data(np.full((3, 3, 3), -56, dtype=np.int8))
        mrc.voxel_size = 1.0
    with pytest.raises(ValueError, match="mrc-bytes"):
        read_mrc_lattice(tmp_path / "b.mrc")
    assert read_mrc_lattice(tmp_path / "b.mrc", "unsigned").data.dtype == np.uint8
    assert read_mrc_lattice(tmp_path / "b.mrc", "signed").data.dtype == np.int8
