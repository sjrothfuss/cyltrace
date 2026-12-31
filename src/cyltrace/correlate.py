"""Cylinder correlation: template matching of a tomogram with a cylinder.

Implements step 1 of Rigort et al. 2012 / Weber et al. 2012 as found in
Amira's *Cylinder Correlation* module (behaviour checked against Amira output;
see docs/algorithm_notes.md):

- A solid or hollow cylinder of ``length`` and radii, embedded in a cylindrical
  mask of ``mask_radius`` and the same length, is rasterized for every
  orientation on a half sphere.
- The template is rasterized at 2x sampling and binned by 2; the mask is
  binary, sampled at voxel centres.
- Score: Roseman's (2003) fast local correlation, normalized per voxel over
  the mask:

      CC(x) = Σ_y T'(y) I(x + y) / (N · σ_I(x))

  with ``T'`` the template standardized under the mask (zero mean, unit
  variance), ``N`` the mask size and ``σ_I(x)`` the image standard deviation
  under the mask placed at ``x``. CC is 0 where ``σ_I < std_threshold``.
- Missing wedge (optional): the template is rasterized longer than the
  cylinder (``wedge_extension`` × length), its unsampled Fourier components are
  removed (``cyltrace.wedge``), and it is cropped back to the mask before
  standardization [Weber §2.3]. Amira uses a solid wedge; ``"slices"`` uses
  the actual tilt angles.
- Output: the maximum CC over orientations and the index of the orientation
  that achieved it.
- Exclusion mask (optional, not in Amira): CC is 0 at excluded voxels. The
  FFT correlates a whole tile at once, so computation is skipped only for
  tiles that are entirely excluded; voxels outside the mask get exactly the
  values they would get without it.

The volume is treated as periodic (as Amira's Fourier-space computation is);
correlation values within half a template of the border are unreliable.

Volumes are indexed ``[z, y, x]``; axes and coordinates are ``(x, y, z)``.
"""

from __future__ import annotations

import math
import queue
import threading
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import torch

from cyltrace.wedge import MissingWedge, apply_wedge, wedge_weights

# Template length (× cylinder length) used before wedge filtering. Fitted to
# Amira on one dataset (synapse_mts_p12; flat optimum 1.6–1.8) and consistent
# with Weber's 60 nm cylinder computed at 100 nm. See algorithm notes (OPEN).
DEFAULT_WEDGE_EXTENSION = 5 / 3

# CC is set to 0 where the local std is below this fraction of the volume's std.
# In (nearly) constant regions the float32 local variance is only round-off, and
# dividing by it gives CC of any size. At 1 % the CC error stayed <= 0.02 on
# sparse segmentations (ISSUES.md #1). Amira uses an absolute 1e-5 instead.
DEFAULT_RELATIVE_STD_THRESHOLD = 0.01


@dataclass(frozen=True)
class CylinderTemplate:
    """Cylinder template geometry. Lengths are physical, in the voxel size's unit.

    Attributes:
        length: Cylinder (and mask) length.
        outer_radius: Outer radius of the cylinder wall (radius of a solid
            cylinder).
        mask_radius: Radius of the cylindrical background mask; must exceed
            ``outer_radius``.
        inner_radius: Inner radius of a hollow cylinder; 0 for a solid one.
        contrast: ``"bright"`` for bright structures on a dark background
            (Amira's default) or ``"dark"`` for dark on bright.
    """

    length: float
    outer_radius: float
    mask_radius: float
    inner_radius: float = 0.0
    contrast: str = "bright"

    def validate(self) -> None:
        if self.length <= 0:
            raise ValueError("length must be positive")
        if not 0 <= self.inner_radius < self.outer_radius:
            raise ValueError("need 0 <= inner_radius < outer_radius")
        if self.mask_radius <= self.outer_radius:
            raise ValueError("mask_radius must exceed outer_radius")
        if self.contrast not in ("bright", "dark"):
            raise ValueError("contrast must be 'bright' or 'dark'")


@dataclass(frozen=True)
class Orientations:
    """Cylinder axis orientations.

    Attributes:
        axes: ``(K, 3)`` unit axes ``(x, y, z)``.
        codes: ``(K,)`` Amira ``ushort`` orientation codes (high byte azimuth,
            low byte latitude, whole degrees); decode with
            ``decode_orientation_codes``.
    """

    axes: np.ndarray
    codes: np.ndarray

    def __len__(self) -> int:
        return len(self.axes)


def half_sphere_orientations(
    angular_sampling: float = 5.0, min_angle_to_z: float = 0.0
) -> Orientations:
    """Sample cylinder axes over the half sphere as Amira does.

    Latitude rings every ``angular_sampling`` degrees; on each ring, azimuths
    ``k · angular_sampling / cos(latitude)`` in ``[0, 180)`` degrees. With 5°
    this gives Amira's 843 distinct orientations (Amira's 844th code is a
    float-rounding duplicate of another axis).

    Args:
        angular_sampling: Angular step, degrees, in (0, 90].
        min_angle_to_z: Drop axes closer than this to the z axis, degrees
            (restricts the search; 0 keeps all).

    Returns:
        Orientations with exact axes and Amira codes (rounded degrees).
    """
    if not 0 < angular_sampling <= 90:
        raise ValueError("angular_sampling must be in (0, 90] degrees")
    if not 0 <= min_angle_to_z <= 90:
        raise ValueError("min_angle_to_z must be in [0, 90] degrees")
    axes, codes = [], []
    n_rings = int(round(180 / angular_sampling))
    for i in range(n_rings):
        lo = i * angular_sampling  # code latitude: (90, 180) mirrors (0, 90)
        lat = math.radians(min(lo, 180 - lo))
        sin_lo, cos_lo = math.sin(math.radians(lo)), math.cos(math.radians(lo))
        if math.cos(lat) < 1e-9:
            azimuths = [0.0]
        else:
            step = angular_sampling / math.cos(lat)
            azimuths = [k * step for k in range(math.ceil(180 / step - 1e-9))]
        for az in azimuths:
            a = math.radians(az)
            axes.append((cos_lo * math.cos(a), cos_lo * math.sin(a), -sin_lo))
            codes.append((int(round(az)) << 8) | int(round(lo)))
    axes = np.array(axes)
    codes = np.array(codes, dtype=np.uint16)
    keep = np.abs(axes[:, 2]) <= math.cos(math.radians(min_angle_to_z)) + 1e-12
    if not keep.any():
        raise ValueError("min_angle_to_z excludes every orientation")
    return Orientations(axes=axes[keep], codes=codes[keep])


def decode_orientation_codes(codes: np.ndarray) -> np.ndarray:
    """Decode ``ushort`` orientation codes (Amira's convention, used in all our
    orientation fields); the inverse of the codes in ``half_sphere_orientations``.

    Each code packs two angles in whole degrees: low byte ``lo`` (0–179, a
    latitude; 90 is the pole) and high byte ``hi`` (0–180, an azimuth). The
    cylinder axis is ``(cos lo·cos hi, cos lo·sin hi, −sin lo)`` in ``(x, y, z)``.

    This convention was fitted to Amira reference data (median 2° between the
    decoded axis and the traced line direction, consistent with 5° angular
    sampling); see docs/algorithm_notes.md. The axis is undirected: ``v`` and
    ``−v`` are equivalent.

    Args:
        codes: Integer array of any shape.

    Returns:
        Float array of shape ``codes.shape + (3,)``, unit vectors ``(x, y, z)``.
    """
    codes = np.asarray(codes)
    if not np.issubdtype(codes.dtype, np.integer):
        raise TypeError(f"orientation codes must be integers, got {codes.dtype}")
    if codes.size and (codes.min() < 0 or codes.max() > 0xFFFF):
        raise ValueError("orientation codes must fit in an unsigned 16-bit integer")
    hi = np.deg2rad(codes >> 8)
    lo = np.deg2rad(codes & 0xFF)
    x, y, z = np.cos(lo) * np.cos(hi), np.cos(lo) * np.sin(hi), -np.sin(lo)
    return np.stack([x, y, z], axis=-1)  # (..., xyz)


def orientation_code_table() -> np.ndarray:
    """``(65536, 3)`` unit axes for every possible ushort orientation code."""
    return decode_orientation_codes(np.arange(0x10000))


def template_half_width(template: CylinderTemplate, voxel_size: float) -> int:
    """Half width (voxels) of the cubic box holding the template and mask."""
    half_len = template.length / 2 / voxel_size
    radius = template.mask_radius / voxel_size
    return math.ceil(math.hypot(half_len, radius)) + 1


def rasterize_cylinder(
    axis: np.ndarray | tuple[float, float, float],
    template: CylinderTemplate,
    voxel_size: float,
    supersample: int = 2,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rasterize one oriented cylinder template and its mask.

    Args:
        axis: Cylinder axis ``(x, y, z)`` (normalized internally).
        template: Geometry, lengths in the unit of ``voxel_size``.
        voxel_size: Isotropic voxel spacing.
        supersample: Template sampling factor before binning (Amira uses 2).
        device: Torch device.

    Returns:
        ``(T, M)``, cubes ``(2h + 1,) * 3`` indexed ``[z, y, x]`` and centred on
        the middle voxel. ``T`` is the fraction of each voxel inside the
        cylinder wall, negated for dark contrast; ``M`` is the binary mask
        (voxel centres within the mask cylinder), float32.
    """
    template.validate()
    a = np.asarray(axis, dtype=np.float64)
    if a.shape != (3,) or not np.linalg.norm(a) > 0:
        raise ValueError("axis must be a non-zero 3-vector")
    a = (a / np.linalg.norm(a)).tolist()
    h = template_half_width(template, voxel_size)
    n = 2 * h + 1
    half_len = template.length / 2 / voxel_size
    r_out = template.outer_radius / voxel_size
    r_in = template.inner_radius / voxel_size
    r_mask = template.mask_radius / voxel_size

    def cylinder_coords(ss):
        # Sub-voxel sample positions, symmetric about each voxel centre.
        # float32 is exact enough here (|c| < 1e3) and fast on consumer GPUs.
        c = torch.arange(n * ss, device=device, dtype=torch.float32)
        c = (c + 0.5) / ss - 0.5 - h
        z, y, x = torch.meshgrid(c, c, c, indexing="ij")
        s = x * a[0] + y * a[1] + z * a[2]
        rho2 = (x * x + y * y + z * z - s * s).clamp_min(0)
        return s.abs(), rho2

    s, rho2 = cylinder_coords(supersample)
    wall = (s <= half_len) & (rho2 <= r_out**2) & (rho2 >= r_in**2)
    T = wall.to(torch.float32)
    T = T.reshape(n, supersample, n, supersample, n, supersample).mean((1, 3, 5))
    if template.contrast == "dark":
        T = -T
    s, rho2 = cylinder_coords(1)
    M = ((s <= half_len) & (rho2 <= r_mask**2)).to(torch.float32)
    return T, M


@dataclass
class CorrelationResult:
    """Output of ``cylinder_correlation``.

    Attributes:
        correlation: ``(Z, Y, X)`` float32 maximum CC over orientations, in
            [-1, 1]; 0 where the local standard deviation is below threshold.
        orientation_index: ``(Z, Y, X)`` int16 index into ``orientations``.
        orientations: The sampled orientations.
    """

    correlation: np.ndarray
    orientation_index: np.ndarray
    orientations: Orientations

    def correlation_bytes(self) -> np.ndarray:
        """CC on Amira's byte scale: ``clip(round(255 · CC), 0, 255)``."""
        return np.clip(np.rint(255 * self.correlation), 0, 255).astype(np.uint8)

    def orientation_codes(self) -> np.ndarray:
        """Amira ``ushort`` orientation codes per voxel."""
        return self.orientations.codes[self.orientation_index]


def cylinder_correlation(
    volume: np.ndarray | torch.Tensor,
    template: CylinderTemplate,
    voxel_size: float,
    angular_sampling: float = 5.0,
    min_angle_to_z: float = 0.0,
    std_threshold: float | None = None,
    wedge: MissingWedge | None = None,
    wedge_extension: float = DEFAULT_WEDGE_EXTENSION,
    devices: str | torch.device | list[str | torch.device] = "cpu",
    tile_size: int | None = None,
    exclude: np.ndarray | torch.Tensor | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> CorrelationResult:
    """Correlate a volume with a cylinder at all half-sphere orientations.

    Args:
        volume: ``(Z, Y, X)`` tomogram, any real dtype.
        template: Cylinder geometry, lengths in the unit of ``voxel_size``.
        voxel_size: Isotropic voxel spacing.
        angular_sampling: Orientation step, degrees (Amira default 5).
        min_angle_to_z: Skip axes within this angle of z, degrees.
        std_threshold: CC is set to 0 where the local standard deviation under
            the mask is below this, in the volume's intensity units. ``None``:
            1 % of the whole volume's standard deviation, which removes
            round-off in empty regions. Amira's default is 1e-5.
        wedge: Missing-wedge model for template correction; ``None`` for none.
        wedge_extension: Template length, as a multiple of the cylinder
            length, used before wedge filtering (ignored without ``wedge``).
        devices: One torch device or a list; work is split across them.
        tile_size: Edge length (voxels) of the cubic tiles the volume is split
            into to bound memory. ``None``: the whole volume on CPU; on CUDA,
            the largest tiles that fit the smallest device's free memory.
            Results do not depend on tiling.
        exclude: ``(Z, Y, X)`` boolean array, same shape as ``volume``; True
            marks voxels whose CC is set to 0 (and orientation index to 0).
            Tiles that are entirely excluded are not computed; pass
            ``tile_size`` to let large excluded regions be skipped. Excluded
            voxels still contribute intensity to their neighbours' CC.
        progress: Called as ``progress(done, total)`` after each orientation of
            each tile has been correlated, from the worker threads one at a
            time; ``total`` is ``n_tiles * n_orientations``. On CUDA each call
            waits for the device, so it reports finished work (and costs a
            little speed). Results do not depend on it.

    Returns:
        Maximum correlation and its orientation per voxel.
    """
    template.validate()
    if voxel_size <= 0:
        raise ValueError("voxel_size must be positive")
    if std_threshold is not None and std_threshold < 0:
        raise ValueError("std_threshold must be non-negative")
    if isinstance(volume, torch.Tensor):
        volume = volume.detach().cpu().numpy()
    volume = np.asarray(volume)
    if volume.ndim != 3:
        raise ValueError(f"volume must be 3-D, got shape {volume.shape}")
    if not np.isfinite(volume).all():
        raise ValueError("volume contains non-finite values")
    if isinstance(devices, (str, torch.device)):
        devices = [devices]
    devices = [torch.device(d) for d in devices]
    if not devices:
        raise ValueError("devices must not be empty")
    h = template_half_width(template, voxel_size)
    if any(2 * h + 1 > n for n in volume.shape):
        raise ValueError(
            f"template box ({2 * h + 1} voxels) exceeds volume {volume.shape}"
        )
    if tile_size is not None and tile_size < 1:
        raise ValueError("tile_size must be positive")
    if exclude is not None:
        if isinstance(exclude, torch.Tensor):
            exclude = exclude.detach().cpu().numpy()
        exclude = np.asarray(exclude)
        if exclude.shape != volume.shape:
            raise ValueError(
                f"exclude shape {exclude.shape} differs from volume {volume.shape}"
            )
        if exclude.dtype != bool:
            raise ValueError(f"exclude must be boolean, got {exclude.dtype}")
    if wedge is not None:
        wedge.validate()
        if wedge_extension < 1:
            raise ValueError("wedge_extension must be >= 1")

    orientations = half_sphere_orientations(angular_sampling, min_angle_to_z)

    # CC is invariant to affine intensity changes: standardize for float32.
    mean = float(volume.mean(dtype=np.float64))
    std = float(volume.std(dtype=np.float64))
    if std == 0:
        raise ValueError("volume is constant")
    vol = volume.astype(np.float32)
    vol -= mean
    vol /= std
    vol = torch.from_numpy(vol)
    if std_threshold is None:
        std_threshold = DEFAULT_RELATIVE_STD_THRESHOLD * std
    var_threshold = (std_threshold / std) ** 2

    if tile_size is not None:
        tile_shape = (tile_size,) * 3
    else:
        tile_shape = _auto_tile_shape(vol.shape, h, devices)
    tiles = _tile_slices(vol.shape, tile_shape)
    if exclude is not None:
        tiles = _crop_tiles(tiles, exclude)
    # Wrap-pad so each tile sees its periodic neighbourhood: tiling then
    # reproduces the whole-volume periodic result exactly. Axes that every tile
    # takes whole need no padding: the FFT wraps around them by itself.
    pad = [
        h if any(_needs_halo(tile[a], n, h) for tile in tiles) else 0
        for a, n in enumerate(vol.shape)
    ]
    padded = vol
    if any(pad):
        z, y, x = pad
        padded = torch.nn.functional.pad(
            vol[None, None], (x, x, y, y, z, z), mode="circular"
        )[0, 0]
    n_chunks = max(1, len(devices) // max(len(tiles), 1))
    chunks = np.array_split(np.arange(len(orientations)), n_chunks)
    work = queue.Queue()
    for tile in tiles:
        for chunk in chunks:
            work.put((tile, chunk))

    best = torch.full(vol.shape, -torch.inf, dtype=torch.float32)
    best_index = torch.zeros(vol.shape, dtype=torch.int16)
    lock = threading.Lock()
    errors = []
    total_steps = len(tiles) * len(orientations)
    steps_done = 0

    def step():
        nonlocal steps_done
        with lock:
            steps_done += 1
            progress(steps_done, total_steps)

    def worker(device):
        try:
            while True:
                try:
                    tile, chunk = work.get_nowait()
                except queue.Empty:
                    return
                block, core = _tile_block(tile, vol.shape, h, pad)
                templates = _TemplateMaker(
                    template, voxel_size, wedge, wedge_extension, device
                )
                cc, idx = _correlate_block(
                    padded[block].to(device),
                    orientations.axes[chunk],
                    templates,
                    var_threshold,
                    step if progress is not None else None,
                )
                cc, idx = cc[core].cpu(), torch.as_tensor(chunk)[idx[core].cpu()]
                with lock:
                    target = best[tile]
                    better = cc > target
                    target[better] = cc[better]
                    best_index[tile][better] = idx[better].to(torch.int16)
        except BaseException as exc:  # surfaced in the calling thread
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(d,)) for d in devices]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    if exclude is not None:
        mask = torch.from_numpy(exclude)
        best[mask] = 0.0
        best_index[mask] = 0
    max_cc = float(best.max())
    if max_cc > 1.001:  # beyond float32 rounding of a perfect match
        warnings.warn(
            f"maximum correlation is {max_cc:.3f}, but a correlation cannot exceed "
            "1: round-off in nearly constant regions of the volume. Increase "
            f"std_threshold (now {std_threshold:g}).",
            stacklevel=2,
        )
    return CorrelationResult(
        correlation=best.numpy(),
        orientation_index=best_index.numpy(),
        orientations=orientations,
    )


# Peak GPU memory of _correlate_block per block voxel (measured ~62 B).
_BYTES_PER_VOXEL = 72
_MEMORY_FRACTION = 0.8


def _auto_tile_shape(shape, h, devices) -> tuple[int, int, int]:
    """Whole volume if it fits every CUDA device, else halve the longest side."""
    cuda = [d for d in devices if d.type == "cuda"]
    if not cuda:
        return tuple(shape)
    free = min(torch.cuda.mem_get_info(d)[0] for d in cuda)
    budget = _MEMORY_FRACTION * free / _BYTES_PER_VOXEL
    tile = list(shape)
    # Block sizes as in _tile_block: a 2h halo, but never more than the axis.
    while math.prod(min(t + 2 * h, n) for t, n in zip(tile, shape)) > budget:
        i = int(np.argmax(tile))
        if tile[i] == 1:
            raise MemoryError("template too large for the available GPU memory")
        tile[i] = math.ceil(tile[i] / 2)
    # Splitting an axis whose blocks span it anyway only repeats work.
    return tuple(n if t + 2 * h >= n else t for t, n in zip(tile, shape))


def _tile_slices(shape, tile_shape) -> list[tuple[slice, slice, slice]]:
    ranges = [
        [slice(i, min(i + t, n)) for i in range(0, n, t)]
        for n, t in zip(shape, tile_shape)
    ]
    return [(z, y, x) for z in ranges[0] for y in ranges[1] for x in ranges[2]]


def _needs_halo(s: slice, n: int, h: int) -> bool:
    """Whether tile range ``s`` plus its 2h halo is shorter than its axis ``n``."""
    return s.stop - s.start + 2 * h < n


def _tile_block(tile, shape, h, pad) -> tuple[tuple[slice, ...], tuple[slice, ...]]:
    """What to correlate for ``tile``: ``(block, core)`` slices.

    ``block`` indexes the volume wrap-padded by ``pad`` voxels per axis; ``core``
    is the tile within that block. Each axis carries a halo of ``h`` voxels on
    both sides, or, where that would reach all the way around, is taken whole.
    """
    block, core = [], []
    for s, n, p in zip(tile, shape, pad):
        if _needs_halo(s, n, h):  # implies p == h
            block.append(slice(s.start, s.stop + 2 * h))
            core.append(slice(h, h + s.stop - s.start))
        else:
            block.append(slice(p, p + n))
            core.append(s)
    return tuple(block), tuple(core)


def _crop_tiles(tiles, exclude) -> list[tuple[slice, slice, slice]]:
    """Shrink each tile to the bounding box of its non-excluded voxels.

    Entirely excluded tiles are dropped. Values are unchanged, as every tile is
    computed with its periodic neighbourhood (``_tile_block``).
    """
    cropped = []
    for tile in tiles:
        keep = ~exclude[tile]
        if not keep.any():
            continue
        box = []
        for axis, s in enumerate(tile):
            other = tuple(a for a in range(3) if a != axis)
            hit = np.flatnonzero(keep.any(axis=other))
            box.append(slice(s.start + int(hit[0]), s.start + int(hit[-1]) + 1))
        cropped.append(tuple(box))
    return cropped


class _TemplateMaker:
    """Oriented (optionally wedge-corrected) templates; wedge weights cached."""

    def __init__(self, template, voxel_size, wedge, extension, device):
        self.template = template
        self.voxel_size = voxel_size
        self.wedge = wedge
        self.long = replace(template, length=template.length * extension)
        self.device = device
        self.weights = None

    def __call__(self, axis) -> tuple[torch.Tensor, torch.Tensor]:
        T, M = rasterize_cylinder(
            axis, self.template, self.voxel_size, device=self.device
        )
        if self.wedge is None:
            return T, M
        T_long, _ = rasterize_cylinder(
            axis, self.long, self.voxel_size, device=self.device
        )
        if self.weights is None:
            self.weights = wedge_weights(self.wedge, T_long.shape, self.device)
        T_long = apply_wedge(T_long, self.weights)
        d = (T_long.shape[0] - T.shape[0]) // 2
        return T_long[d : d + T.shape[0], d : d + T.shape[0], d : d + T.shape[0]], M


def _correlate_block(
    block: torch.Tensor,
    axes: np.ndarray,
    make_template: _TemplateMaker,
    var_threshold: float,
    on_step: Callable[[], None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Max CC over ``axes`` for a periodic block; returns (cc, local index).

    ``on_step`` is called after each axis, once the device has finished it."""
    device = block.device
    shape = block.shape
    f_img = torch.fft.rfftn(block)
    f_img2 = torch.fft.rfftn(block * block)
    best = torch.full(shape, -torch.inf, device=device)
    best_index = torch.zeros(shape, dtype=torch.int32, device=device)
    wrapped = None

    def kernel_rfft(kernel):
        # FFT of the kernel placed in the block with its centre at the origin,
        # so that irfftn(f · conj(K)) = Σ_y k(y) f(x + y).
        nonlocal wrapped
        n = kernel.shape[0]
        if wrapped is None:
            wrapped = [
                ((torch.arange(n, device=device) - n // 2) % size) for size in shape
            ]
        padded = torch.zeros(shape, device=device)
        padded[wrapped[0][:, None, None], wrapped[1][None, :, None], wrapped[2]] = (
            kernel
        )
        return torch.fft.rfftn(padded).conj()

    for i, axis in enumerate(axes):
        T, M = make_template(axis)
        n_mask = M.sum()
        t = (T - (T * M).sum() / n_mask) * M
        t = t / torch.sqrt((t * t).sum() / n_mask)
        f_t, f_mask = kernel_rfft(t), kernel_rfft(M)
        numerator = torch.fft.irfftn(f_img * f_t, s=shape)
        local_mean = torch.fft.irfftn(f_img * f_mask, s=shape) / n_mask
        local_var = torch.fft.irfftn(f_img2 * f_mask, s=shape) / n_mask
        local_var -= local_mean**2
        ok = local_var > max(var_threshold, 1e-12)
        cc = numerator / (n_mask * torch.sqrt(local_var.clamp_min(1e-12)))
        cc = torch.where(ok, cc, 0.0)
        better = cc > best
        best = torch.where(better, cc, best)
        best_index = torch.where(better, i, best_index)
        if on_step is not None:
            if device.type == "cuda":
                torch.cuda.synchronize(device)  # CUDA runs ahead of the loop
            on_step()
    return best, best_index
