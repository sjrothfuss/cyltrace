"""MRC volumes as lattices (the container used for the Amira fields).

MRC headers hold the voxel size and origin in Angstrom, so lattices are
converted to Angstrom on write and are always in Angstrom after a read.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from cyltrace.io.amira import AmiraLattice

ANGSTROM_PER_UNIT = {
    "angstrom": 1.0, "a": 1.0, "å": 1.0, "nm": 10.0, "um": 1e4, "µm": 1e4,
}  # fmt: skip


def read_mrc_lattice(path: str | Path, byte_sign: str | None = None) -> AmiraLattice:
    """Read a 3-D MRC as a lattice in Angstrom.

    Args:
        path: ``.mrc``/``.rec`` file; data shape ``(z, y, x)``.
        byte_sign: ``"signed"`` or ``"unsigned"``, how to read mode-0 (byte)
            data, which MRC leaves ambiguous. Required for byte files.

    Returns:
        Lattice with ``bounding_box`` from the header origin and voxel size
        (origin = centre of voxel 0) and ``units = "Angstrom"``. A header
        without a voxel size gives voxel size 0: callers must supply one.

    Raises:
        ValueError: Not 3-D, or byte data without ``byte_sign``.
    """
    import mrcfile

    with mrcfile.open(path, permissive=True) as mrc:
        data = np.asarray(mrc.data)
        voxel = np.array([mrc.voxel_size.x, mrc.voxel_size.y, mrc.voxel_size.z])
        origin = np.array(
            [mrc.header.origin.x, mrc.header.origin.y, mrc.header.origin.z]
        )
    if data.ndim != 3:
        raise ValueError(f"{path} is not a 3-D volume")
    if data.dtype.itemsize == 1:
        if byte_sign is None:
            raise ValueError(
                "byte MRC; pass --mrc-bytes signed or --mrc-bytes unsigned"
            )
        data = data.view(np.uint8 if byte_sign == "unsigned" else np.int8)
    voxel = np.maximum(voxel, 0)
    nz, ny, nx = data.shape
    bbox = []
    for o, v, n in zip(origin, voxel, (nx, ny, nz)):
        bbox += [float(o), float(o + v * (n - 1))]
    return AmiraLattice(data, tuple(bbox), "Angstrom")


def write_mrc_lattice(path: str | Path, lattice: AmiraLattice) -> None:
    """Write a 3-D lattice as MRC, with voxel size and origin in Angstrom.

    Lattice coordinates are converted from ``lattice.units`` (nm, um, Angstrom).
    With unknown or missing units a warning is issued and the coordinates are
    written unconverted.

    Data types: ``uint8`` is stored as 16-bit (MRC mode 0 has no unsigned
    byte), ``float64`` as ``float32``; ``int8``, ``int16``, ``uint16`` and
    ``float32`` as they are. Other types are an error.
    """
    import mrcfile

    data = np.asarray(lattice.data)
    if data.ndim != 3:
        raise ValueError(f"MRC data must be (z, y, x), got shape {data.shape}")
    if data.dtype == np.uint8:
        data = data.astype(np.uint16)
    elif data.dtype == np.float64:
        data = data.astype(np.float32)
    elif data.dtype not in (np.int8, np.int16, np.uint16, np.float32):
        raise ValueError(f"dtype {data.dtype} has no MRC equivalent")
    scale = ANGSTROM_PER_UNIT.get((lattice.units or "").lower())
    if scale is None:
        warnings.warn(
            f"unknown units {lattice.units!r}; {path} gets voxel size and origin "
            "in the input's units, not Angstrom",
            stacklevel=2,
        )
        scale = 1.0
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(data)
        mrc.voxel_size = tuple(float(v) * scale for v in lattice.voxel_size)
        # Origin = centre of voxel 0, as read_mrc_lattice reads it.
        mrc.header.origin = tuple(float(o) * scale for o in lattice.origin)
