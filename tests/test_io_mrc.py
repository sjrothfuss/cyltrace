import numpy as np
import pytest

from cyltrace.io.mrc import read_mrc, write_mrc

PIXEL, ORIGIN = 2.0, (4.0, 6.0, 8.0)  # nm


def _volume(dtype):
    return (np.arange(4 * 5 * 6) % 251).reshape(4, 5, 6).astype(dtype)


@pytest.mark.parametrize("dtype", [np.uint16, np.int16, np.float32])
def test_round_trip_in_nm_with_angstrom_header(tmp_path, dtype):
    import mrcfile

    volume = _volume(dtype)
    write_mrc(tmp_path / "a.mrc", volume, PIXEL, ORIGIN)
    with mrcfile.open(tmp_path / "a.mrc") as mrc:  # the header is in Angstrom
        assert float(mrc.voxel_size.x) == 20 and float(mrc.header.origin.x) == 40
    data, voxel_size, origin = read_mrc(tmp_path / "a.mrc")
    assert data.dtype == dtype
    np.testing.assert_array_equal(data, volume)
    np.testing.assert_array_equal(voxel_size, [PIXEL] * 3)
    np.testing.assert_array_equal(origin, ORIGIN)


def test_header_values_survive_repeated_round_trips_exactly(tmp_path):
    import mrcfile

    angstrom = np.float32([13.1981811, 1234.567, -678.9, 321.01])
    write_mrc(tmp_path / "a.mrc", _volume(np.int16), 1.0)
    with mrcfile.open(tmp_path / "a.mrc", "r+") as mrc:
        mrc.voxel_size = angstrom[0]
        mrc.header.origin = tuple(angstrom[1:])
    with mrcfile.open(tmp_path / "a.mrc") as mrc:
        pixel = float(mrc.voxel_size.x)
    for _ in range(3):
        data, voxel_size, origin = read_mrc(tmp_path / "a.mrc")
        write_mrc(tmp_path / "a.mrc", data, voxel_size[0], origin)
    with mrcfile.open(tmp_path / "a.mrc") as mrc:
        assert float(mrc.voxel_size.x) == pixel
        assert [float(mrc.header.origin[c]) for c in "xyz"] == angstrom[1:].tolist()


def test_uint8_is_stored_unsigned_16_bit_with_values_intact(tmp_path):
    volume = _volume(np.uint8)
    volume[0, 0, :3] = [0, 128, 255]  # would flip sign if read as signed bytes
    write_mrc(tmp_path / "a.mrc", volume, PIXEL)
    data, _, origin = read_mrc(tmp_path / "a.mrc")
    assert data.dtype == np.uint16
    np.testing.assert_array_equal(data, volume)
    np.testing.assert_array_equal(origin, [0, 0, 0])


def test_float64_is_written_as_float32(tmp_path):
    write_mrc(tmp_path / "a.mrc", _volume(np.float64), PIXEL)
    assert read_mrc(tmp_path / "a.mrc")[0].dtype == np.float32


def test_write_errors(tmp_path):
    with pytest.raises(ValueError, match="no MRC equivalent"):
        write_mrc(tmp_path / "a.mrc", _volume(np.int64), PIXEL)
    with pytest.raises(ValueError, match="must be"):
        write_mrc(tmp_path / "a.mrc", np.zeros((4, 5), np.float32), PIXEL)


def _byte_mrc(path, values, stamp_flags=None, stats="file"):
    """Mode-0 MRC holding ``values`` (as unsigned bytes). ``stamp_flags``: None
    for no IMOD stamp, else the imodFlags to write with one. ``stats``:
    "file" (as mrcfile computes them, from the signed reading), "unsigned"
    (0-255 range) or None (not set: dmax < dmin)."""
    import struct

    import mrcfile

    raw = np.asarray(values, np.uint8).reshape(1, 1, -1).repeat(2, 0).repeat(2, 1)
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(raw.view(np.int8))  # int8 is written as mode 0
        mrc.voxel_size = 1.0
        if stats == "unsigned":
            mrc.header.dmin, mrc.header.dmax = raw.min(), raw.max()
        elif stats is None:
            mrc.header.dmin, mrc.header.dmax = 0, -1
    if stamp_flags is not None:
        with open(path, "r+b") as f:  # mrcfile writes little-endian here
            f.seek(152)
            f.write(struct.pack("<ii", 1146047817, stamp_flags))
    return raw


@pytest.mark.parametrize(
    "values, stamp_flags, stats, sign, reason",
    [
        ([0, 100, 200], 1, "file", "signed", "IMOD header flag"),
        ([0, 100, 200], 0, "file", "unsigned", "IMOD header flag"),
        ([0, 100, 200], None, "file", "signed", "header minimum/maximum"),
        ([0, 100, 200], None, "unsigned", "unsigned", "header minimum/maximum"),
        ([0, 100, 127], None, None, "unsigned", "all values below 128"),
    ],
)
def test_byte_sign_follows_imod(tmp_path, values, stamp_flags, stats, sign, reason):
    import mrcfile

    from cyltrace.io.mrc import detect_byte_sign

    raw = _byte_mrc(tmp_path / "b.mrc", values, stamp_flags, stats)
    with mrcfile.open(tmp_path / "b.mrc", permissive=True) as mrc:
        found, why, guessed = detect_byte_sign(mrc.header, mrc.data)
    assert (found, guessed) == (sign, False) and why.startswith(reason)
    data, _, _ = read_mrc(tmp_path / "b.mrc")
    assert data.dtype == (np.int8 if sign == "signed" else np.uint8)
    np.testing.assert_array_equal(data, raw.view(data.dtype))


def test_byte_sign_guess_warns_and_explicit_sign_overrides(tmp_path):
    _byte_mrc(tmp_path / "b.mrc", [0, 100, 200], stats=None)
    with pytest.warns(UserWarning, match="read as unsigned .guessed as IMOD does"):
        assert read_mrc(tmp_path / "b.mrc")[0].dtype == np.uint8
    _byte_mrc(tmp_path / "s.mrc", [0, 100, 200], stamp_flags=1)
    assert read_mrc(tmp_path / "s.mrc", "unsigned")[0].max() == 200
