"""Trace filament centerlines from a correlation field and an orientation field.

Implements the tracing step of Rigort et al. 2012 / Weber et al. 2012 as found
in Amira's *Trace Correlation Lines* module (behaviour verified against Amira
outputs; see docs/algorithm_notes.md):

- Seeds: voxels with correlation > ``min_seed_correlation``, in descending order.
- From a seed, trace both ways along the seed's orientation axis. Each step
  moves to the voxel in a search cone that maximizes

      S = C(x) · exp(-(β + γ)² / (π·w)²)

  where ``C`` is the correlation at candidate ``x``, ``β`` and ``γ`` are the
  angles (radians) between the step vector and the orientation axes at the
  current point and at ``x``, and ``w`` is the direction coefficient.
- The cone has its apex at the current point, its axis along the current
  orientation (signed to keep going forward), full aperture
  ``search_cone_angle``, and contains voxels between ``min_step_fraction ×
  search_cone_length`` and ``search_cone_length`` away.
- A line stops when no candidate has ``S > min_continuation_quality``.
- Voxels within ``min_distance`` of a finished line cannot seed or continue
  later lines. Lines shorter than ``min_length`` are dropped from the output
  but still exclude their neighbourhood.

Coordinates inside this module are voxel indices ``(x, y, z)``; volumes are
indexed ``[z, y, x]``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class TraceParameters:
    """Tracing parameters. Lengths are physical, in the voxel size's unit.

    Attributes:
        min_seed_correlation: Correlation a voxel must exceed to seed a line
            (same scale as the correlation field).
        min_continuation_quality: ``S`` a step must exceed to continue a line.
        search_cone_length: Maximum step length.
        direction_coefficient: ``w``; larger values follow curves more easily.
        search_cone_angle: Full aperture of the search cone, degrees.
        min_step_fraction: Minimum step as a fraction of ``search_cone_length``.
        min_distance: Exclusion radius around finished lines.
        min_length: Lines with a shorter curved length are dropped.
    """

    min_seed_correlation: float
    min_continuation_quality: float
    search_cone_length: float
    direction_coefficient: float = 0.3
    search_cone_angle: float = 37.0
    min_step_fraction: float = 0.1
    min_distance: float = 0.0
    min_length: float = 0.0

    def validate(self) -> None:
        msg = ""
        if self.search_cone_length <= 0:
            msg += (
                f"search_cone_length must be positive not {self.search_cone_length}\n"
            )
        if self.direction_coefficient <= 0:
            msg += (
                "direction_coefficient must be positive "
                f"not {self.direction_coefficient}\n"
            )
        if not 0 < self.search_cone_angle < 180:
            msg += (
                "search_cone_angle must be in (0°, 180°) "
                f"not {self.search_cone_angle}\n"
            )
        if not 0 <= self.min_step_fraction < 1:
            msg += f"min_step_fraction must be in [0, 1) not {self.min_step_fraction}\n"
        if self.min_distance < 0:
            msg += f"min_distance must be non-negative not {self.min_distance}\n"
        if self.min_length < 0:
            msg += f"min_length must be non-negative not {self.min_length}\n"
        if msg:
            raise ValueError("Invalid parameter(s) found:\n" + msg)


@dataclass
class TracedLine:
    """One traced centerline.

    Attributes:
        points: ``(N, 3)`` voxel coordinates ``(x, y, z)``, end to end.
        quality: ``(N,)`` continuation quality ``S`` at each point. The seed has
            no incoming step; it gets the mean of its neighbours (as Amira does).
        seed_index: Index of the seed within ``points``.
    """

    points: np.ndarray
    quality: np.ndarray
    seed_index: int

    def length(self, voxel_size: float = 1.0) -> float:
        """Curved (polyline) length, in units of ``voxel_size``."""
        steps = np.diff(self.points, axis=0)
        return float(np.linalg.norm(steps, axis=1).sum() * voxel_size)


def trace_lines(
    correlation: np.ndarray | torch.Tensor,
    orientation_index: np.ndarray | torch.Tensor,
    directions: np.ndarray | torch.Tensor,
    params: TraceParameters,
    voxel_size: float,
    device: str | torch.device = "cpu",
    progress: Callable[[int, int, int], None] | None = None,
) -> list[TracedLine]:
    """Trace centerlines through a correlation field.

    Args:
        correlation: ``(Z, Y, X)`` correlation values (any real dtype).
        orientation_index: ``(Z, Y, X)`` integer index into ``directions`` of
            the best template orientation at each voxel.
        directions: ``(K, 3)`` orientation axes ``(x, y, z)``; need not be
            normalized, sign is ignored.
        params: Tracing parameters, lengths in the unit of ``voxel_size``.
        voxel_size: Isotropic voxel spacing.
        device: Torch device for the per-step candidate evaluation.
        progress: Called as ``progress(seeds_done, seeds_total, n_lines)`` after
            each seed voxel (those above ``min_seed_correlation``, strongest
            first) has been handled, including seeds already covered by an
            earlier line. ``n_lines`` counts the lines kept so far.

    Returns:
        Lines in the order they were traced, excluding those shorter than
        ``params.min_length``.
    """
    params.validate()
    if voxel_size <= 0:
        raise ValueError("voxel_size must be positive")
    device = torch.device(device)
    corr = torch.as_tensor(correlation, dtype=torch.float32, device=device)
    orient = torch.as_tensor(orientation_index, device=device).long()
    dirs = torch.as_tensor(directions, dtype=torch.float32, device=device)
    if corr.ndim != 3 or orient.shape != corr.shape:
        raise ValueError(
            f"correlation {tuple(corr.shape)} and orientation_index "
            f"{tuple(orient.shape)} must be the same 3-D shape"
        )
    if dirs.ndim != 2 or dirs.shape[1] != 3:
        raise ValueError(f"directions must be (K, 3), got {tuple(dirs.shape)}")
    if orient.numel() and (orient.min() < 0 or orient.max() >= len(dirs)):
        raise ValueError("orientation_index has values outside directions")
    dirs = dirs / dirs.norm(dim=1, keepdim=True).clamp_min(1e-12)

    tracer = _Tracer(corr, orient, dirs, params, voxel_size)
    return tracer.run(progress)


class _Tracer:
    def __init__(self, corr, orient, dirs, params, voxel_size):
        self.corr, self.orient, self.dirs, self.params = corr, orient, dirs, params
        self.device = corr.device
        self.shape_xyz = torch.tensor(corr.shape[::-1], device=self.device)
        self.excluded = torch.zeros(corr.shape, dtype=torch.bool, device=self.device)
        self.voxel_size = voxel_size
        self.inv_width2 = 1.0 / (math.pi * params.direction_coefficient) ** 2
        self.cos_half = math.cos(math.radians(params.search_cone_angle / 2))
        self.min_distance = params.min_distance / voxel_size
        self.offsets, self.units = self._cone_offsets()
        # Safety net against cycles: no line can need more steps than this.
        min_step = max(self.offsets.float().norm(dim=1).min().item(), 1.0)
        self.max_steps = int(3 * sum(corr.shape) / min_step) + 10

    def _cone_offsets(self):
        """
        Compute offset and unit vector of each voxel within the step-size shell around a
        point and sort by distance from the center. The search_cone_angle is used to
        filter out offsets in ``_best_step``.

        Returns:
            offsets: ``(M, 3)`` integer offsets of candidate voxels.
            unit_vectors: ``(M, 3)`` offsets scaled to unit length, representing unit
            vectors from the center to each candidate.
        """
        r_max = self.params.search_cone_length / self.voxel_size
        r_min = self.params.min_step_fraction * r_max
        n = int(math.floor(r_max + 1e-6))
        if n < 1:
            raise ValueError(
                "search_cone_length is shorter than one voxel; nothing to step to"
            )
        ax = torch.arange(-n, n + 1, device=self.device)

        # Every integer offset (dx, dy, dz) in the cube [-n, n]^3.
        grid = torch.stack(torch.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
        dist = grid.float().norm(dim=1)
        keep = (dist >= r_min - 1e-6) & (dist <= r_max + 1e-6) & (dist > 0)
        grid, dist = grid[keep], dist[keep]  # filter by distance
        order = torch.argsort(dist, stable=True)
        grid, dist = grid[order], dist[order]  # sort by distance
        unit_vectors = grid.float() / dist[:, None]
        return grid, unit_vectors

    def run(self, progress=None) -> list[TracedLine]:
        threshold = self.params.min_seed_correlation
        flat = self.corr.reshape(-1)
        seeds = torch.nonzero(flat > threshold).squeeze(1)
        seeds = seeds[torch.argsort(flat[seeds], descending=True, stable=True)]
        seeds = seeds.cpu().numpy()
        excluded_flat = self.excluded.reshape(-1)
        nz, ny, nx = self.corr.shape

        lines = []
        for done, s in enumerate(seeds, start=1):
            if not excluded_flat[s]:  # updated in place as lines are marked
                seed = torch.tensor(
                    [s % nx, (s // nx) % ny, s // (nx * ny)], device=self.device
                )
                line = self._trace_from(seed)
                if line is not None:
                    self._mark_excluded(line.points)
                    if line.length(self.voxel_size) >= self.params.min_length:
                        lines.append(line)
            if progress is not None:
                progress(done, len(seeds), len(lines))
        return lines

    def _trace_from(self, seed: torch.Tensor) -> TracedLine | None:
        axis = self.dirs[self.orient[seed[2], seed[1], seed[0]]]
        halves = []
        for sign in (1.0, -1.0):
            halves.append(self._trace_half(seed, sign * axis))
        (fwd_pts, fwd_q), (bwd_pts, bwd_q) = halves
        if not fwd_pts and not bwd_pts:
            return None
        points = bwd_pts[::-1] + [seed.cpu().numpy()] + fwd_pts
        seed_q = float(np.mean(bwd_q[:1] + fwd_q[:1]))  # mean of its neighbours
        quality = bwd_q[::-1] + [seed_q] + fwd_q
        return TracedLine(
            points=np.asarray(points, dtype=float),
            quality=np.asarray(quality, dtype=float),
            seed_index=len(bwd_pts),
        )

    def _trace_half(self, start: torch.Tensor, direction: torch.Tensor):
        points, qualities = [], []
        visited = {tuple(start.tolist())}
        p = start
        for _ in range(self.max_steps):
            step = self._best_step(p, direction)
            if step is None:
                break
            x, s = step
            key = tuple(x.tolist())
            if key in visited:  # guard against cycling; not seen in Amira data
                break
            visited.add(key)
            points.append(x.cpu().numpy())
            qualities.append(s)
            direction = (x - p).float()
            p = x
        return points, qualities

    def _best_step(self, p: torch.Tensor, direction: torch.Tensor):
        a = self.dirs[self.orient[p[2], p[1], p[0]]]
        if torch.dot(a, direction) < 0:
            a = -a
        inside = self.units @ a >= self.cos_half - 1e-6
        cand = p + self.offsets[inside]
        unit = self.units[inside]
        ok = ((cand >= 0) & (cand < self.shape_xyz)).all(dim=1)
        cand, unit = cand[ok], unit[ok]
        if len(cand) == 0:
            return None
        z, y, x = cand[:, 2], cand[:, 1], cand[:, 0]
        free = ~self.excluded[z, y, x]
        cand, unit, z, y, x = cand[free], unit[free], z[free], y[free], x[free]
        if len(cand) == 0:
            return None
        a_c = self.dirs[self.orient[z, y, x]]
        beta = torch.arccos((unit @ a).abs().clamp(max=1.0))
        gamma = torch.arccos((unit * a_c).sum(dim=1).abs().clamp(max=1.0))
        score = self.corr[z, y, x] * torch.exp(-((beta + gamma) ** 2) * self.inv_width2)
        best = int(torch.argmax(score))  # first maximum = nearest candidate
        best_score = float(score[best])
        if best_score <= self.params.min_continuation_quality:
            return None
        return cand[best], best_score

    def _mark_excluded(self, points: np.ndarray) -> None:
        """Exclude voxels within ``min_distance`` of the line's segments."""
        r = self.min_distance
        if r <= 0:
            return
        pts = torch.as_tensor(points, dtype=torch.float32, device=self.device)
        shape = self.shape_xyz
        for a, b in zip(pts[:-1], pts[1:]):
            lo = torch.maximum(
                torch.minimum(a, b) - r, torch.zeros(3, device=self.device)
            )
            hi = torch.minimum(torch.maximum(a, b) + r, (shape - 1).float())
            lo, hi = lo.ceil().long(), hi.floor().long()
            xs = torch.arange(lo[0], hi[0] + 1, device=self.device)
            ys = torch.arange(lo[1], hi[1] + 1, device=self.device)
            zs = torch.arange(lo[2], hi[2] + 1, device=self.device)
            zz, yy, xx = torch.meshgrid(zs, ys, xs, indexing="ij")
            q = torch.stack([xx, yy, zz], dim=-1).float()
            ab = b - a
            t = (((q - a) @ ab) / (ab @ ab).clamp_min(1e-12)).clamp(0, 1)
            d = (q - (a + t[..., None] * ab)).norm(dim=-1)
            region = self.excluded[
                lo[2] : hi[2] + 1, lo[1] : hi[1] + 1, lo[0] : hi[0] + 1
            ]
            region |= d <= r


def lines_to_spatial_graph(
    lines: list[TracedLine],
    origin: np.ndarray,
    voxel_size: float,
    units: str | None = None,
):
    """Convert traced lines (voxel coordinates) to an Amira spatial graph.

    Each line becomes one edge between two new vertices. Point coordinates are
    ``origin + voxel_size · (x, y, z)``.
    """
    from cyltrace.io.amira import SpatialGraph

    if not lines:  # e.g. no voxel above the seed threshold
        return SpatialGraph(
            vertices=np.zeros((0, 3)),
            edges=np.zeros((0, 2), dtype=np.int64),
            num_edge_points=np.zeros(0, dtype=np.int64),
            points=np.zeros((0, 3)),
            edge_attributes={"CurvedLength": np.zeros(0, dtype=np.float32)},
            point_attributes={"ContinuationQuality": np.zeros(0, dtype=np.float32)},
            units=units,
        )

    origin = np.asarray(origin, dtype=float)
    vertices, edges, points, quality, n_points, curved = [], [], [], [], [], []
    for i, line in enumerate(lines):
        physical_coordinates = origin + voxel_size * line.points
        vertices += [physical_coordinates[0], physical_coordinates[-1]]
        edges.append([2 * i, 2 * i + 1])
        points.append(physical_coordinates)
        quality.append(line.quality)
        n_points.append(len(physical_coordinates))
        curved.append(line.length(voxel_size))
    return SpatialGraph(
        vertices=np.asarray(vertices, dtype=float),
        edges=np.asarray(edges, dtype=np.int64),
        num_edge_points=np.asarray(n_points, dtype=np.int64),
        points=np.concatenate(points),
        edge_attributes={"CurvedLength": np.asarray(curved, dtype=np.float32)},
        point_attributes={
            "ContinuationQuality": np.concatenate(quality).astype(np.float32)
        },
        units=units,
    )


def lines_to_label_volume(
    lines: list[TracedLine], shape: tuple[int, int, int]
) -> np.ndarray:
    """Rasterize traced lines into an instance-label volume of centerlines.

    Consecutive vertices are joined by one-voxel-thick, 26-connected lines:
    one voxel per step along the axis of largest change, the other coordinates
    rounded to the nearest voxel. Line ``i`` of ``lines`` (0-based) gets label
    ``i + 1``; background is 0. Where lines share a voxel, the earlier line in
    ``lines`` keeps it (``trace_lines`` returns lines in seed order, strongest
    seed first).

    Args:
        lines: Traced lines; points are voxel indices ``(x, y, z)``.
        shape: ``(Z, Y, X)`` shape of the volume the lines were traced in.

    Returns:
        ``(Z, Y, X)`` uint16 label volume.

    Raises:
        ValueError: More than 65 535 lines (uint16 labels), or a point outside
            ``shape``.
    """
    labels = np.zeros(shape, dtype=np.uint16)
    if len(lines) > np.iinfo(np.uint16).max:
        raise ValueError(f"too many filaments for uint16 labels: {len(lines)} > 65535")
    if not lines:
        return labels
    shape_xyz = np.asarray(shape[::-1])
    flat, owner = [], []
    for i, line in enumerate(lines):
        voxels = _rasterize_polyline(np.rint(line.points).astype(np.int64))
        if ((voxels < 0) | (voxels >= shape_xyz)).any():
            raise ValueError(f"line {i} has points outside the volume {shape}")
        x, y, z = voxels.T
        flat.append(np.ravel_multi_index((z, y, x), shape))
        owner.append(np.full(len(voxels), i + 1, dtype=np.uint16))
    flat, owner = np.concatenate(flat), np.concatenate(owner)
    # np.unique returns each voxel's first occurrence: the earliest line.
    flat, first = np.unique(flat, return_index=True)
    labels.reshape(-1)[flat] = owner[first]
    return labels


def _rasterize_polyline(points: np.ndarray) -> np.ndarray:
    """26-connected voxels ``(x, y, z)`` along a polyline of integer points."""
    if len(points) == 1:
        return points
    voxels = [points[:1]]
    for a, b in zip(points[:-1], points[1:]):
        n = int(np.abs(b - a).max())
        if n == 0:
            continue
        t = np.arange(1, n + 1)[:, None] / n
        # floor(v + 0.5) rounds halves up, unlike np.rint's round-half-even.
        voxels.append(np.floor(a + (b - a) * t + 0.5).astype(np.int64))
    return np.concatenate(voxels)
