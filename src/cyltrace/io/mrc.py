"""MRC volumes as lattices (the container used for the Amira fields).

MRC headers hold the voxel size and origin in Angstrom. Lattices are read
in nm (the unit of the command line and of Amira's own files) and converted
to Angstrom on write.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from cyltrace.io.amira import AmiraLattice

ANGSTROM_PER_UNIT = {
    "angstrom": 1.0, "a": 1.0, "å": 1.0, "nm": 10.0, "um": 1e4, "µm": 1e4,
}  # fmt: skip

#: IMOD's header stamp (bytes 152-155) and its "bytes are signed" flag (bit 1
#: of the int32 at bytes 156-159). IMOD >= 4.8.24 writes signed bytes so marked.
IMOD_STAMP = 1146047817
IMOD_FLAG_SIGNED_BYTES = 1


def detect_byte_sign(header, data) -> tuple[str, str, bool]:
    """How to read mode-0 (byte) data, which MRC leaves ambiguous, as IMOD does.

    1. A file with IMOD's stamp: its "signed bytes" flag decides.
    2. Otherwise signed if the header minimum is negative, else unsigned. If
       the header has no minimum/maximum (dmax < dmin) and the data hold
       bytes above 127 as unsigned, this is a guess (IMOD makes the same
       one); with all bytes at most 127 both readings agree.

    Checked against IMOD 4.11 (``clip stats``) on each case.

    Args:
        header: The file's mrcfile header.
        data: The file's byte data (any 1-byte dtype); read only when the
            header has no minimum/maximum.

    Returns:
        ``(sign, reason, guessed)``: ``"signed"`` or ``"unsigned"``, a short
        reason for logs, and whether it is a guess.
    """
    order = header.dtype["nx"].byteorder
    words = np.frombuffer(header.tobytes()[152:160], np.dtype("i4").newbyteorder(order))
    if words[0] == IMOD_STAMP:
        signed = bool(words[1] & IMOD_FLAG_SIGNED_BYTES)
        return ("signed" if signed else "unsigned"), "IMOD header flag", False
    dmin, dmax = float(header.dmin), float(header.dmax)
    sign = "signed" if dmin < 0 else "unsigned"
    if dmin <= dmax:
        return sign, "header minimum/maximum", False
    if int(np.asarray(data).view(np.uint8).max()) <= 127:
        return sign, "all values below 128: either reading is the same", False
    return (
        sign,
        "guessed as IMOD does: no IMOD stamp and no minimum/maximum in the header",
        True,
    )


def read_mrc_lattice(path: str | Path, byte_sign: str | None = None) -> AmiraLattice:
    """Read a 3-D MRC as a lattice in nm.

    Args:
        path: ``.mrc``/``.rec`` file; data shape ``(z, y, x)``.
        byte_sign: ``"signed"`` or ``"unsigned"``, how to read mode-0 (byte)
            data, which MRC leaves ambiguous; ``None`` detects it with
            ``detect_byte_sign`` (warning if that has to guess).

    Returns:
        Lattice with ``bounding_box`` from the header origin and voxel size
        (origin = centre of voxel 0), converted from Angstrom to nm, and
        ``units = "nm"``. A header without a voxel size gives voxel size 0:
        callers must supply one.

    Raises:
        ValueError: Not 3-D.
    """
    import mrcfile

    with mrcfile.open(path, permissive=True) as mrc:
        data = np.asarray(mrc.data)
        if data.dtype.itemsize == 1 and byte_sign is None:
            byte_sign, reason, guessed = detect_byte_sign(mrc.header, data)
            if guessed:
                warnings.warn(f"{path}: byte data read as {byte_sign} ({reason})")
        voxel = np.array([mrc.voxel_size.x, mrc.voxel_size.y, mrc.voxel_size.z])
        origin = np.array(
            [mrc.header.origin.x, mrc.header.origin.y, mrc.header.origin.z]
        )
    if data.ndim != 3:
        raise ValueError(f"{path} is not a 3-D volume")
    if data.dtype.itemsize == 1:
        data = data.view(np.uint8 if byte_sign == "unsigned" else np.int8)
    voxel = np.maximum(voxel, 0) / 10  # Angstrom -> nm
    origin = origin / 10
    nz, ny, nx = data.shape
    bbox = []
    for o, v, n in zip(origin, voxel, (nx, ny, nz)):
        bbox += [float(o), float(o + v * (n - 1))]
    return AmiraLattice(data, tuple(bbox), "nm")


def write_mrc_lattice(
    path: str | Path, lattice: AmiraLattice, label: str | None = None
) -> None:
    """Write a 3-D lattice as MRC, with voxel size and origin in Angstrom.

    Lattice coordinates are converted from ``lattice.units`` (nm, um, Angstrom).
    With unknown or missing units a warning is issued and the coordinates are
    written unconverted.

    Data types: ``uint8`` is stored as 16-bit (MRC mode 0 has no unsigned
    byte), ``float64`` as ``float32``; ``int8``, ``int16``, ``uint16`` and
    ``float32`` as they are. Other types are an error.

    ``label`` is added to the header's text labels (at most 80 characters).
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
        if label is not None:
            mrc.add_label(label)
