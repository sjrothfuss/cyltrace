"""Per-species parameter presets for correlation and tracing.

Values are SJR's standard Amira parameters (Notion: "Running Amira Filament
Tracing", standard actin / MT tracing parameters). Lengths are in nm, as
the command line takes them. Seed and continuation
thresholds are not part of a preset: they depend on the correlation field's
scale and contrast (the CLI defaults them to 80 % / 70 % of its maximum).
"""

from __future__ import annotations

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class SpeciesPreset:
    """Template and tracing defaults for one filament species.

    Attributes:
        length: Cylinder template length, nm.
        outer_radius: Outer cylinder radius, nm.
        inner_radius: Inner radius (hollow cylinder), nm; 0 for solid.
        mask_radius: Radius of the cylindrical correlation mask, nm.
        cone_length: Search cone length (maximum step), nm.
        cone_angle: Full search cone angle, degrees.
        min_step: Minimum step as a fraction of ``cone_length``.
        min_distance: Exclusion radius around traced lines, nm.
        min_length: Minimum line length, nm.
        downsample_to: Voxel size to correlate at, nm, if the input's is
            finer; None to use the input's.
    """

    length: float
    outer_radius: float
    inner_radius: float
    mask_radius: float
    cone_length: float
    cone_angle: float
    min_step: float
    min_distance: float
    min_length: float
    downsample_to: float | None = None

    #: Fields that are lengths (nm) and need converting to the input's units.
    LENGTHS = (
        "length",
        "outer_radius",
        "inner_radius",
        "mask_radius",
        "cone_length",
        "min_distance",
        "min_length",
    )

    def in_units(self, nm_per_unit: float) -> dict[str, float]:
        """The template and tracing fields, with lengths converted from nm to a unit of
        ``nm_per_unit`` nm (e.g. 0.1 for Angstrom)."""
        return {
            f.name: getattr(self, f.name)
            / (nm_per_unit if f.name in self.LENGTHS else 1)
            for f in fields(self)
            if f.name != "downsample_to"
        }


SPECIES_PRESETS = {
    "actin": SpeciesPreset(
        length=42,
        outer_radius=4,
        inner_radius=0,
        mask_radius=8,
        cone_length=100,
        cone_angle=37,
        min_step=0.1,
        min_distance=10,
        min_length=70,
    ),
    "microtubule": SpeciesPreset(
        length=150,
        outer_radius=14,
        inner_radius=8.6,
        mask_radius=19,
        cone_length=150,
        cone_angle=20,
        min_step=0.1,
        min_distance=25,
        min_length=360,
        downsample_to=2.5,
    ),
}
