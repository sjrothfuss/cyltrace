"""Downsample volumes before correlation, and map traced lines back.

Correlation time grows with the number of voxels, and wide templates
(microtubules) do not need fine ones. Each coarse voxel is the mean of the
cube of input it covers, with partly covered input voxels weighted by their
overlap, so any factor >= 1 works and voxels stay cubic. Unlike cropping in
Fourier space this does not ring: empty regions of a segmentation stay empty.

Coarse voxel ``j`` covers the input from edge ``j * factor`` to
``(j + 1) * factor``, so its centre is at input voxel ``(j + 0.5) * factor - 0.5``.
Input beyond the last complete coarse voxel is dropped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import numpy as np
import torch

from cyltrace.trace import TracedLine

# Input z slices reduced at a time (bounds memory).
_SLICES = 16

_LABEL = "cyltrace input grid: {} x {} x {} voxels, downsampled {!r}x"
_LABEL_PATTERN = re.compile(
    r"cyltrace input grid: (\d+) x (\d+) x (\d+) voxels, downsampled ([\d.]+)x"
)


@dataclass(frozen=True)
class InputGrid:
    """The voxel grid a volume had before it was downsampled.

    Attributes:
        shape: ``(Z, Y, X)`` of the input.
        factor: Coarse voxel size / input voxel size.
    """

    shape: tuple[int, int, int]
    factor: float

    @property
    def coarse_shape(self) -> tuple[int, int, int]:
        """``(Z, Y, X)`` of the downsampled volume."""
        return tuple(_coarse_size(n, self.factor) for n in self.shape)

    def to_label(self) -> str:
        """Header text (at most 80 characters, MRC's limit) from which ``from_label``
        restores the grid."""
        return _LABEL.format(*self.shape[::-1], round(self.factor, 12))

    @classmethod
    def from_label(cls, label: str) -> InputGrid | None:
        """The grid in a header text, or None if it is not one."""
        match = _LABEL_PATTERN.search(label)
        if match is None:
            return None
        nx, ny, nz, factor = match.groups()
        return cls((int(nz), int(ny), int(nx)), float(factor))

    def to_input(self, coarse: np.ndarray) -> np.ndarray:
        """Input voxel coordinates of coarse voxel coordinates (any shape)."""
        return (np.asarray(coarse, dtype=float) + 0.5) * self.factor - 0.5

    def lines_to_input(self, lines: list[TracedLine]) -> list[TracedLine]:
        """``lines`` with their points in input voxels."""
        return [replace(line, points=self.to_input(line.points)) for line in lines]


def _coarse_size(n: int, factor: float) -> int:
    return int(np.floor(n / factor + 1e-9))


def _overlap_weights(n: int, factor: float) -> torch.Tensor:
    """``(m, n)`` matrix averaging ``n`` voxels into ``m = floor(n / factor)``."""
    m = _coarse_size(n, factor)
    lo = np.arange(m)[:, None] * factor
    voxel = np.arange(n)[None]
    overlap = np.minimum(lo + factor, voxel + 1) - np.maximum(lo, voxel)
    weights = np.clip(overlap, 0, None)
    return torch.from_numpy((weights / weights.sum(1, keepdims=True)).astype("f4"))


def downsample(
    volume: np.ndarray, factor: float, device: str | torch.device = "cpu"
) -> np.ndarray:
    """Average ``volume`` onto voxels ``factor`` times larger.

    Args:
        volume: ``(Z, Y, X)`` array of any real dtype.
        factor: Coarse voxel size / input voxel size, >= 1.
        device: Torch device; only a few slices at a time are moved to it.

    Returns:
        float32 volume of shape ``floor(n / factor)`` per axis.
    """
    if volume.ndim != 3:
        raise ValueError(f"volume must be 3-D, got shape {volume.shape}")
    if not factor >= 1:
        raise ValueError(f"factor must be >= 1, got {factor}")
    if min(volume.shape) < factor:
        raise ValueError(f"volume {volume.shape} is smaller than one coarse voxel")
    wz, wy, wx = (_overlap_weights(n, factor).to(device) for n in volume.shape)
    out = torch.zeros((len(wz), len(wy), len(wx)), device=device)
    for z in range(0, volume.shape[0], _SLICES):
        chunk = np.array(volume[z : z + _SLICES], dtype=np.float32, order="C")
        plane = wy @ torch.from_numpy(chunk).to(device) @ wx.T
        w = wz[:, z : z + _SLICES]
        rows = torch.nonzero(w.any(1))[:, 0]
        if len(rows):
            out[rows] += torch.tensordot(w[rows], plane, dims=1)
    return out.cpu().numpy()


def downsample_mask(
    mask: np.ndarray, factor: float, device: str | torch.device = "cpu"
) -> np.ndarray:
    """Boolean ``mask`` on the coarse grid: True where any of it is covered.

    Thin masks (e.g. a one-voxel membrane) therefore never develop holes; a
    mask can grow by up to one coarse voxel.
    """
    return downsample(mask, factor, device) > 1e-6
