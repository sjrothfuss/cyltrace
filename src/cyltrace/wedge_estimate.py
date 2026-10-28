"""Estimate a tomogram's missing wedge from its power spectrum.

Each projection at tilt α contributes one central plane to the tomogram's
Fourier transform (``cyltrace.wedge``), so the angular distribution of power
around the tilt axis shows the tilt range and, where the planes are resolved
(``|k| · Δα`` larger than the inverse thickness), every individual tilt.

Steps:

1. Power spectrum averaged over tiles that span the full depth (Hann window).
2. Tilt axis: of ``y`` and ``x``, the one whose perpendicular ``(k_a, k_z)``
   plane shows the sharper wedge edge.
3. Axis elevation (IMOD ``XAXISTILT``): every sampled plane contains the tilt
   axis, which shows up as a bright line in the ``(k_t, k_z)`` plane; refined
   by maximizing the fine angular structure of the ``(k_a, k_z)`` profile.
4. Tilt range: half-maximum edges of the angular log-power profile in a
   high-frequency band, between the in-wedge plateau and the missing-wedge
   floor.
5. Tilt angles: peaks of that profile, when the planes are resolved.

Validated on three IMOD tomograms (bin2, 1.32 nm voxels) against the aligned
``.tlt`` (docs/algorithm_notes.md): every resolved view found to ≤ 0.05° rms,
no spurious peaks; range edges 0.6–1.5° outside the outermost views.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from cyltrace.wedge import MissingWedge


@dataclass(frozen=True)
class WedgeEstimate:
    """Tilt geometry measured from a power spectrum.

    Attributes:
        tilt_axis: ``"y"``, ``"x"``, or ``"xy"`` (dual-axis: wedge edges about
            both axes; heuristic, checked on one dataset).
        axis_elevation: Tilt-axis elevation towards +z, degrees (0 for
            ``"xy"``).
        tilt_range: (min, max) sampled angle, degrees: half-maximum edges of
            the angular profile, typically 0.5–1.5° outside the outermost
            tilts. For ``"xy"`` the mean of the two axes' ranges.
        tilt_angles: Resolved tilt angles, degrees, or None when the profile
            shows no resolved planes (denoised or strongly filtered volumes,
            dual-axis). Weak views near the range edges can be missed
            (compare ``tilt_range``).
        band: Frequency band used, cycles/voxel.
        edge_sharpness: Largest log-power step over 2° of the profile, per
            candidate axis; the tilt axis has the larger one.
        axis_ranges: Half-maximum range per axis analysed.
        profile_angles, profile: Angular log-power profile of the tilt axis
            in ``band`` (for inspection).
    """

    tilt_axis: str
    axis_elevation: float
    tilt_range: tuple[float, float]
    tilt_angles: tuple[float, ...] | None
    band: tuple[float, float]
    edge_sharpness: dict[str, float]
    axis_ranges: dict[str, tuple[float, float]]
    profile_angles: np.ndarray = field(repr=False, compare=False)
    profile: np.ndarray = field(repr=False, compare=False)

    def to_wedge(self, model: str | None = None) -> MissingWedge:
        """``MissingWedge`` for correlation; ``"slices"`` needs tilt angles.

        Args:
            model: ``"slices"`` or ``"solid"``; default ``"slices"`` when tilt
                angles were resolved, else ``"solid"``.
        """
        if model is None:
            model = "slices" if self.tilt_angles else "solid"
        if model == "slices":
            if not self.tilt_angles:
                raise ValueError("no resolved tilt angles; use model='solid'")
            angles = self.tilt_angles
        else:
            angles = self.tilt_range
        return MissingWedge(angles, self.tilt_axis, model, self.axis_elevation)


# Thresholds, in natural-log power (validated on the data in the module doc).
_MIN_EDGE_SHARPNESS = 1.0  # raw tomograms 3.7-5.7; NLM-denoised crop 0.3
_DUAL_RATIO = 0.5  # second/first axis sharpness: single-axis <= 0.2, dual 0.67
_MIN_PLANE_CONTRAST = 0.8  # fine angular structure: resolved 1.5-2.2, NLM <= 0.4


def estimate_wedge(
    volume,
    tile_size: int = 512,
    band: tuple[float, float] | None = None,
    device: str | torch.device = "cpu",
) -> WedgeEstimate:
    """Estimate the missing wedge of a tomogram from its power spectrum.

    Args:
        volume: Tomogram ``(z, y, x)``, array-like (an ``mrcfile`` memmap
            works; tiles are read one at a time). Use the full, unfiltered
            reconstruction: denoising removes the structure that resolves
            individual tilts and can blur the wedge edges.
        tile_size: Tile edge in y and x, voxels (capped at the volume size).
            Tiles span the full depth; lower it if the device runs out of
            memory.
        band: Frequency band, cycles/voxel (Nyquist = 0.5). Default: chosen
            from the data, where the tilt planes are best resolved (or, if
            they are not, where the wedge is deepest).
        device: Torch device.

    Returns:
        WedgeEstimate.

    Raises:
        ValueError: If the power spectrum shows no sharp wedge edge.
    """
    shape = np.shape(volume)
    if len(shape) != 3:
        raise ValueError(f"volume must be 3D, got shape {shape}")
    if band is not None and not 0 < band[0] < band[1] <= 0.5:
        raise ValueError("band must satisfy 0 < low < high <= 0.5 cycles/voxel")
    spec = _Spectrum(_tile_power(volume, tile_size, device))

    coarse = {axis: spec.coarse_elevation(axis) for axis in ("y", "x")}
    sharpness = {axis: spec.edge_sharpness(axis, coarse[axis]) for axis in coarse}
    axis, other = sorted(sharpness, key=sharpness.get, reverse=True)
    if sharpness[axis] < _MIN_EDGE_SHARPNESS:
        raise ValueError(
            f"no sharp missing-wedge edge in the power spectrum (sharpness "
            f"{sharpness[axis]:.2f} < {_MIN_EDGE_SHARPNESS}); use the unfiltered "
            "reconstruction, or give the tilt angles explicitly"
        )
    dual = sharpness[other] >= _DUAL_RATIO * sharpness[axis]

    bins = np.arange(-90.0, 90.0001, 0.05)
    angles = (bins[:-1] + bins[1:]) / 2
    if dual:
        elevation, resolved = 0.0, False
        band = band or spec.deepest_band(axis, 0.0)
    else:
        # Refine the elevation on a broad band first: a wrong elevation smears
        # the planes, which would hide them from the band choice.
        elevation = spec.refine_elevation(axis, coarse[axis], (0.15, 0.45))
        if band is None:
            band, resolved = spec.plane_band(axis, elevation)
        else:
            resolved = spec.plane_band(axis, elevation)[1]
        if resolved:
            elevation = spec.refine_elevation(axis, elevation, band)
        else:  # no planes to sharpen: sharpen the wedge edges instead
            elevation = spec.refine_elevation_by_edges(axis, coarse[axis])
            band = band or spec.deepest_band(axis, elevation)

    # Edges on 0.25° bins (robust on small volumes), peaks on 0.05° bins.
    coarse_bins = np.arange(-90.0, 90.0001, 0.25)
    coarse_angles = (coarse_bins[:-1] + coarse_bins[1:]) / 2
    axis_ranges = {}
    for a in (axis, other) if dual else (axis,):
        p = spec.profile(a, elevation, band, coarse_bins)
        edges = _half_max_edges(coarse_angles, p)
        axis_ranges[a] = tuple(round(v, 2) for v in edges)
    lo, hi = np.mean(list(axis_ranges.values()), axis=0)
    profile = spec.profile(axis, elevation, band, bins)
    # Grid directions near the axes are only ~1/(|k| n) rad apart (|k| at
    # the band centre): closer peaks can be lattice artifacts, not tilts.
    k_mid = (band[0] + band[1]) / 2
    min_sep = max(0.8, 1.5 * math.degrees(1.0 / (k_mid * spec.n_min)))
    tilts = _resolved_tilts(angles, profile, lo, hi, min_sep) if resolved else None
    return WedgeEstimate(
        tilt_axis="xy" if dual else axis,
        axis_elevation=round(elevation, 2),
        tilt_range=(round(float(lo), 2), round(float(hi), 2)),
        tilt_angles=None if tilts is None else tuple(round(a, 2) for a in tilts),
        band=(round(band[0], 3), round(band[1], 3)),
        edge_sharpness={k: round(v, 3) for k, v in sharpness.items()},
        axis_ranges=axis_ranges,
        profile_angles=angles,
        profile=profile,
    )


def _tile_power(volume, tile_size, device) -> torch.Tensor:
    """Mean |rfftn|² over non-overlapping full-depth tiles, Hann-windowed."""
    nz, ny, nx = np.shape(volume)
    t = min(tile_size, ny, nx)
    if t < 32 or nz < 32:
        raise ValueError(f"volume {nz, ny, nx} too small for a power spectrum")
    win = [
        torch.hann_window(n, periodic=False, device=device, dtype=torch.float32)
        for n in (nz, t, t)
    ]
    window = win[0][:, None, None] * win[1][None, :, None] * win[2][None, None, :]
    total, count = None, 0
    for y0 in range(0, ny - t + 1, t):
        for x0 in range(0, nx - t + 1, t):
            block = np.array(volume[:, y0 : y0 + t, x0 : x0 + t], dtype=np.float32)
            block = torch.as_tensor(block, device=device)
            block = (block - block.mean()) * window
            p = torch.fft.rfftn(block).abs().square_()
            total = p if total is None else total.add_(p)
            count += 1
    return total / count


class _Spectrum:
    """Log power on the rfftn grid, with angular profiles about either axis."""

    def __init__(self, power: torch.Tensor):
        nz, ny, nxh = power.shape
        nx = ny  # tiles are square in y, x
        self.n_min = min(nz, ny)
        dev = power.device
        # A relative floor keeps exact zeros (e.g. masked or synthetic data)
        # from dominating the mean log power.
        self.log_power = torch.log(power.clamp_min(1e-6 * power.mean().item()))
        k = torch.meshgrid(
            torch.fft.fftfreq(nz, device=dev),
            torch.fft.fftfreq(ny, device=dev),
            torch.fft.rfftfreq(nx, device=dev),
            indexing="ij",
        )
        self.kz, self.ky, self.kx = k

    def _components(self, axis):
        """(k_a, k_t): perpendicular in-plane and along-axis frequencies."""
        return (self.kx, self.ky) if axis == "y" else (self.ky, self.kx)

    def _binned(self, u, v, band, bins):
        """Mean log power vs folded angle of (u, v), within |(u, v)| in band."""
        angle = torch.rad2deg(torch.atan2(v, u))
        angle = torch.where(angle > 90, angle - 180, angle)
        angle = torch.where(angle <= -90, angle + 180, angle)
        r = torch.hypot(u, v)
        sel = (r > band[0]) & (r < band[1])
        edges = torch.as_tensor(bins, device=u.device, dtype=angle.dtype)
        idx = torch.bucketize(angle[sel], edges)
        n = len(bins) + 1
        total = torch.bincount(idx, weights=self.log_power[sel].double(), minlength=n)
        count = torch.bincount(idx, minlength=n)
        mean = total[1 : len(bins)] / count[1 : len(bins)].clamp_min(1)
        mean[count[1 : len(bins)] == 0] = torch.nan
        return mean.cpu().numpy()

    def profile(self, axis, elevation, band, bins):
        """Profile of the in-plane angle in the frame of the elevated axis."""
        ka, kt = self._components(axis)
        e = math.radians(elevation)
        kz = math.cos(e) * self.kz - math.sin(e) * kt
        return self._binned(ka, kz, band, bins)

    def edge_sharpness(self, axis, elevation):
        bins = np.arange(-90.0, 90.0001, 0.25)
        p = _fill_nan(self.profile(axis, elevation, (0.15, 0.4), bins))
        p = np.convolve(p, np.ones(5) / 5, mode="same")
        return float(np.max(np.abs(p[8:] - p[:-8])[4:-4]))

    _SHELLS = np.arange(0.1, 0.4751, 0.025)  # shell lower edges, width 0.025

    def _shell_stats(self, axis, elevation):
        """Per shell: wedge depth and fine angular (plane) structure."""
        bins = np.arange(-90.0, 90.0001, 0.05)
        angles = (bins[:-1] + bins[1:]) / 2
        depth, planes = [], []
        for r0 in self._SHELLS:
            p = _fill_nan(self.profile(axis, elevation, (r0, r0 + 0.025), bins))
            depth.append(
                np.median(p[np.abs(angles) < 30]) - np.median(p[np.abs(angles) > 75])
            )
            fine = p - np.convolve(p, np.ones(81) / 81, mode="same")
            planes.append(np.std(fine[np.abs(angles) < 40]))
        return np.array(depth), np.array(planes)

    def _band_around_max(self, values):
        """Contiguous shells around the maximum with values >= half of it."""
        i = j = int(np.argmax(values))
        while i > 0 and values[i - 1] >= values.max() / 2:
            i -= 1
        while j < len(values) - 1 and values[j + 1] >= values.max() / 2:
            j += 1
        return float(self._SHELLS[i]), float(self._SHELLS[j] + 0.025)

    def plane_band(self, axis, elevation):
        """(band, resolved): where the tilt planes stand out most."""
        _, planes = self._shell_stats(axis, elevation)
        return self._band_around_max(planes), planes.max() >= _MIN_PLANE_CONTRAST

    def deepest_band(self, axis, elevation):
        depth, _ = self._shell_stats(axis, elevation)
        return self._band_around_max(depth)

    def coarse_elevation(self, axis):
        """Angle of the bright tilt-axis line in the (k_t, k_z) plane."""
        _, kt = self._components(axis)
        bins = np.arange(-30.0, 30.0001, 0.05)
        p = self._binned(kt, self.kz, (0.1, 0.4), bins)
        return float(((bins[:-1] + bins[1:]) / 2)[np.nanargmax(p)])

    def refine_elevation_by_edges(self, axis, start):
        steps = np.arange(start - 3.0, start + 3.0001, 0.25)
        scores = [self.edge_sharpness(axis, e) for e in steps]
        return float(steps[int(np.argmax(scores))])

    def refine_elevation(self, axis, start, band):
        bins = np.arange(-90.0, 90.0001, 0.05)
        best, best_score = start, -np.inf
        for e in np.arange(start - 3.0, start + 3.0001, 0.1):
            p = _fill_nan(self.profile(axis, e, band, bins))
            fine = p - np.convolve(p, np.ones(81) / 81, mode="same")
            score = np.std(fine[40:-40])
            if score > best_score:
                best, best_score = float(e), score
        return best


def _fill_nan(p):
    """Interpolate empty angle bins (small volumes leave fine bins empty)."""
    ok = ~np.isnan(p)
    if ok.all():
        return p
    i = np.arange(len(p))
    return np.interp(i, i[ok], p[ok])


def _half_max_edges(angles, profile):
    n = max(1, int(round(0.5 / (angles[1] - angles[0])))) | 1  # ~0.5°, odd
    p = np.convolve(_fill_nan(profile), np.ones(n) / n, mode="same")
    plateau = np.median(p[np.abs(angles) < 30])
    floor = np.median(p[np.abs(angles) > 75])
    above = np.flatnonzero(p > (plateau + floor) / 2)
    if plateau - floor < 1.0 or above.size == 0:
        raise ValueError(
            "no missing wedge found in the power spectrum "
            f"(plateau - floor = {plateau - floor:.2f} in log power)"
        )
    return float(angles[above[0]]), float(angles[above[-1]])


def _resolved_tilts(angles, profile, lo, hi, min_sep):
    """Peaks of the profile within the range, or None if planes are unresolved.

    Peaks must stand ≥ 0.1 (log power) above their surroundings, ``min_sep``
    degrees apart,
    and ≥ 0.3 × the median prominence of the peaks within 4° (this rejects
    the weak sidelobes some reconstructions show midway between tilts).
    """
    from scipy.signal import find_peaks

    step = angles[1] - angles[0]
    p = np.convolve(_fill_nan(profile), np.ones(3) / 3, mode="same")
    peaks, props = find_peaks(p, distance=int(min_sep / step), prominence=0.1)
    prom = props["prominences"]
    inside = (angles[peaks] > lo - 0.5) & (angles[peaks] < hi + 0.5)
    peaks, prom = peaks[inside], prom[inside]
    keep = np.ones(len(peaks), bool)
    for i in range(len(peaks)):
        near = np.abs(angles[peaks] - angles[peaks[i]]) < 4
        near[i] = False
        if near.any() and prom[i] < 0.3 * np.median(prom[near]):
            keep[i] = False
    peaks = peaks[keep]
    if len(peaks) < 5:
        return None
    # Parabolic sub-bin refinement.
    y0, y1, y2 = p[peaks - 1], p[peaks], p[peaks + 1]
    offset = 0.5 * (y0 - y2) / np.where(y0 - 2 * y1 + y2 == 0, -1e-12, y0 - 2 * y1 + y2)
    return [float(a) for a in angles[peaks] + offset * step]
