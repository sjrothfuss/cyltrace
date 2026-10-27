"""Missing-wedge models: which Fourier components a single-axis tomogram samples.

Convention (verified on the synapse reference tomogram, an IMOD reconstruction
with tilt axis y, against its power spectrum and IMOD's ``.tlt`` angles): a
projection at tilt angle α samples the central Fourier plane that contains the
tilt axis and the direction ``(cos α, sin α)`` in the ``(k_a, k_z)`` plane,
where ``k_a`` is the frequency along the axis perpendicular to the tilt axis
(``k_x`` for tilt axis y, ``k_y`` for tilt axis x). The sign for tilt axis x is
by analogy and unverified.

Two models:

- ``"solid"`` (Amira): every direction between the minimum and maximum tilt
  angle is sampled.
- ``"slices"``: only the central planes of the actual tilts are sampled, one
  Fourier voxel thick, so gaps open between tilts at high frequency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class MissingWedge:
    """Single-axis tilt geometry for template correction.

    Attributes:
        tilt_angles: Tilt angles, degrees (only min and max matter for
            ``"solid"``).
        tilt_axis: ``"y"`` or ``"x"``, the tomogram axis the specimen was
            tilted about.
        model: ``"slices"`` (one central plane per tilt) or ``"solid"``.
    """

    tilt_angles: tuple[float, ...]
    tilt_axis: str = "y"
    model: str = "slices"

    def validate(self) -> None:
        if len(self.tilt_angles) == 0:
            raise ValueError("tilt_angles must not be empty")
        if any(not -90 <= a <= 90 for a in self.tilt_angles):
            raise ValueError("tilt angles must be in [-90, 90] degrees")
        if self.tilt_axis not in ("x", "y"):
            raise ValueError("tilt_axis must be 'x' or 'y'")
        if self.model not in ("slices", "solid"):
            raise ValueError("model must be 'slices' or 'solid'")
        if self.model == "solid" and min(self.tilt_angles) > max(self.tilt_angles):
            raise ValueError("invalid tilt range")


def wedge_weights(
    wedge: MissingWedge, shape: tuple[int, int, int], device="cpu"
) -> torch.Tensor:
    """Fourier sampling weights in [0, 1] for a box of ``shape`` ``(z, y, x)``.

    Returns:
        Real tensor of the (non-shifted) ``rfftn`` shape of ``shape``; multiply
        a template's ``rfftn`` by it to remove the unsampled components.
    """
    wedge.validate()
    if wedge.model == "solid":
        return _solid_weights(wedge, shape, device)
    return _slice_weights(wedge, shape, device)


def _rfft_freqs(shape, device):
    kz = torch.fft.fftfreq(shape[0], device=device, dtype=torch.float64)
    ky = torch.fft.fftfreq(shape[1], device=device, dtype=torch.float64)
    kx = torch.fft.rfftfreq(shape[2], device=device, dtype=torch.float64)
    return torch.meshgrid(kz, ky, kx, indexing="ij")


def _solid_weights(wedge, shape, device):
    kz, ky, kx = _rfft_freqs(shape, device)
    ka = kx if wedge.tilt_axis == "y" else ky
    # Direction angle in the (k_a, k_z) plane, folded to (-90, 90].
    angle = torch.rad2deg(torch.atan2(kz, ka))
    angle = torch.where(angle > 90, angle - 180, angle)
    angle = torch.where(angle <= -90, angle + 180, angle)
    lo, hi = min(wedge.tilt_angles), max(wedge.tilt_angles)
    eps = 1e-9
    sampled = (angle >= lo - eps) & (angle <= hi + eps)
    sampled |= (ka == 0) & (kz == 0)  # the tilt axis itself
    return sampled.to(torch.float32)


def _slice_weights(wedge, shape, device):
    from torch_fourier_slice import insert_central_slices_rfft_3d

    if len(set(shape)) != 1:
        raise ValueError(f"slice wedge needs a cubic box, got {shape}")
    n = shape[0]
    alpha = torch.tensor(
        [math.radians(a) for a in wedge.tilt_angles], dtype=torch.float32
    )
    c, s = torch.cos(alpha), torch.sin(alpha)
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    # Rotation (xyz) taking the untilted central plane (spanned by x, y) to the
    # plane spanned by the tilt axis and (cos α, sin α) in (k_a, k_z).
    if wedge.tilt_axis == "y":
        rows = [[c, zero, -s], [zero, one, zero], [s, zero, c]]
    else:
        rows = [[one, zero, zero], [zero, c, -s], [zero, s, c]]
    rot = torch.stack([torch.stack(r, dim=-1) for r in rows], dim=-2)
    ones = torch.ones((len(alpha), n, n // 2 + 1), dtype=torch.complex64)
    _, weights = insert_central_slices_rfft_3d(
        ones.to(device), (n, n, n), rot.to(device)
    )
    weights = torch.fft.ifftshift(weights, dim=(0, 1))  # undo fftshift
    return weights.clamp(max=1.0).to(torch.float32)


def apply_wedge(volume: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Filter a centred cubic box with ``wedge_weights`` of the same shape."""
    shifted = torch.fft.ifftshift(volume)
    filtered = torch.fft.irfftn(torch.fft.rfftn(shifted) * weights, s=volume.shape)
    return torch.fft.fftshift(filtered)


def read_tilt_angles(path) -> np.ndarray:
    """Read tilt angles (degrees) from an IMOD ``.tlt``/``.rawtlt`` or ``.mdoc``.

    Prefer the aligned ``.tlt`` from IMOD: it includes the angle offset found
    during alignment and omits excluded views; ``.mdoc`` has the stage angles of
    every acquired view.
    """
    from pathlib import Path

    path = Path(path)
    if path.suffix.lower() == ".mdoc":
        import contextlib
        import io

        import mdocfile

        with contextlib.redirect_stdout(io.StringIO()):
            df = mdocfile.read(path)
        angles = df["TiltAngle"].to_numpy(dtype=float)
    else:
        angles = np.array(path.read_text().split(), dtype=float)
    if angles.size == 0:
        raise ValueError(f"no tilt angles in {path}")
    return angles
