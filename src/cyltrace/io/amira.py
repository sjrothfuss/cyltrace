"""Read and write AmiraMesh (``.am``) files.

Supports what Amira's Cylinder Correlation / Trace Correlation Lines modules
produce: uniform lattices (correlation and orientation fields, tomograms) and
spatial graphs (traced lines). Binary (little/big endian) and ASCII data
sections are supported; compressed sections (HxZip, HxByteRLE) are not.

Coordinates are returned in the file's own spatial unit, unconverted. Lattice
data is returned with shape ``(z, y, x)`` (x varies fastest on disk), matching
``mrcfile``; spatial graph coordinates are ``(x, y, z)`` triples.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_DATA_MARKER = b"# Data section follows"

# Amira type name -> numpy dtype (without byte order)
_AMIRA_TYPES = {
    "byte": "u1",
    "sbyte": "i1",
    "ushort": "u2",
    "short": "i2",
    "uint": "u4",
    "int": "i4",
    "float": "f4",
    "double": "f8",
}
_NUMPY_TO_AMIRA = {np.dtype(v).str[1:]: k for k, v in _AMIRA_TYPES.items()}

_DEFINE_RE = re.compile(r"^define (\w+)((?: +\d+)+)\s*$", re.M)
_DECLARATION_RE = re.compile(
    r"^(\w+) \{ (\w+)(?:\[(\d+)\])? (\w+) \} @(\d+)(?:\((\w+),\d+\))?\s*$", re.M
)
_TOKEN_RE = re.compile(r'"(?:\\.|[^"\\])*"|[{},\n]|[^\s{},"]+')


# ---------------------------------------------------------------------------
# Generic AmiraMesh container
# ---------------------------------------------------------------------------


@dataclass
class AmiraMesh:
    """Parsed contents of an AmiraMesh file.

    Attributes:
        defines: Element counts per location, e.g. ``{"Lattice": (nx, ny, nz)}``.
        parameters: Nested ``Parameters`` block. Values are str, int, float,
            a list of those, or a nested dict.
        fields: Data arrays keyed by field name. Lattice fields have shape
            ``(nz, ny, nx)`` or ``(nz, ny, nx, n_components)``; other fields
            ``(n,)`` or ``(n, n_components)``.
        locations: Location (``Lattice``, ``VERTEX``, ...) of each field.
    """

    defines: dict[str, tuple[int, ...]]
    parameters: dict
    fields: dict[str, np.ndarray] = field(default_factory=dict)
    locations: dict[str, str] = field(default_factory=dict)


def read_amiramesh(path: str | Path) -> AmiraMesh:
    """Read any AmiraMesh file into an :class:`AmiraMesh`."""
    path = Path(path)
    raw = path.read_bytes()

    first_line = raw[: raw.find(b"\n")].decode("latin-1")
    if not first_line.startswith("# AmiraMesh"):
        raise ValueError(f"{path}: not an AmiraMesh file (first line: {first_line!r})")
    if "BINARY-LITTLE-ENDIAN" in first_line:
        byte_order = "<"
    elif "BINARY" in first_line:
        byte_order = ">"
    elif "ASCII" in first_line:
        byte_order = None
    else:
        raise ValueError(f"{path}: unrecognized AmiraMesh format line {first_line!r}")

    marker = raw.find(_DATA_MARKER)
    if marker < 0:
        raise ValueError(f"{path}: no '{_DATA_MARKER.decode()}' line found")
    # Header text only: data offsets below always refer to the raw bytes.
    header = raw[:marker].decode("latin-1").replace("\r\n", "\n")

    # Sizes in the file's order: Lattice -> (nx, ny, nz); VERTEX, EDGE, ... -> (n,)
    defines = {
        name: tuple(int(n) for n in dims.split())
        for name, dims in _DEFINE_RE.findall(header)
    }
    parameters = _parse_parameters(header)

    declarations = {}
    for location, type_name, n_comp, name, index, encoding in _DECLARATION_RE.findall(
        header
    ):
        if encoding:
            raise NotImplementedError(
                f"{path}: field {name!r} uses {encoding} compression, which is not "
                "supported. Re-save from Amira as uncompressed AmiraMesh."
            )
        if type_name not in _AMIRA_TYPES:
            raise ValueError(
                f"{path}: unsupported data type {type_name!r} for field {name!r}"
            )
        if location not in defines:
            raise ValueError(
                f"{path}: field {name!r} refers to undefined location {location!r}"
            )
        # AmiraMesh.fields is keyed by name, so a second one would replace the first.
        for other_location, _, _, other_name in declarations.values():
            if name == other_name:
                raise ValueError(
                    f"{path}: two fields are named {name!r} (on {other_location} and "
                    f"{location}); rename one in Amira"
                )
        declarations[int(index)] = (location, type_name, int(n_comp or 1), name)

    data_start = raw.index(b"\n", marker) + 1
    if byte_order is None:
        blocks = _split_ascii_blocks(raw[data_start:].decode("latin-1"))
    else:
        blocks = None

    mesh = AmiraMesh(defines=defines, parameters=parameters)
    pos = data_start
    for index in sorted(declarations):
        location, type_name, n_comp, name = declarations[index]
        n_elements = int(np.prod(defines[location]))
        count = n_elements * n_comp
        if byte_order is None:
            if index not in blocks:
                raise ValueError(f"{path}: data block @{index} ({name!r}) missing")
            values = np.array(blocks[index].split(), dtype=_AMIRA_TYPES[type_name])
        else:
            values, pos = _read_binary_block(
                raw, pos, index, byte_order + _AMIRA_TYPES[type_name], count, path
            )
        if values.size != count:
            raise ValueError(
                f"{path}: field {name!r} has {values.size} values, expected {count}"
            )

        if location == "Lattice":
            shape = tuple(reversed(defines[location]))  # (nx, ny, nz) -> (z, y, x)
        else:
            shape = (n_elements,)
        if n_comp > 1:
            shape = shape + (n_comp,)  # (z, y, x, c) or (n, c)
        mesh.fields[name] = values.reshape(shape)
        mesh.locations[name] = location
    return mesh


def _read_binary_block(raw, pos, index, dtype, count, path):
    # Blocks are '@<index>\n' + raw bytes, separated by whitespace; read by
    # size rather than searching, since the binary payload may contain '@'.
    while raw[pos : pos + 1] in (b"\n", b"\r", b" ", b"\t"):
        pos += 1
    line_end = raw.index(b"\n", pos)
    label = raw[pos:line_end].strip()
    if label != f"@{index}".encode():
        raise ValueError(f"{path}: expected data block @{index}, found {label[:20]!r}")
    pos = line_end + 1
    n_bytes = count * np.dtype(dtype).itemsize
    if pos + n_bytes > len(raw):
        raise ValueError(f"{path}: data block @{index} is truncated")
    values = np.frombuffer(raw, dtype=dtype, count=count, offset=pos)
    return values.astype(values.dtype.newbyteorder("=")), pos + n_bytes


def _split_ascii_blocks(text: str) -> dict[int, str]:
    parts = re.split(r"^@(\d+)\s*$", text, flags=re.M)
    # parts = [preamble, idx1, body1, idx2, body2, ...]
    return {int(parts[i]): parts[i + 1] for i in range(1, len(parts), 2)}


def _parse_parameters(header: str) -> dict:
    match = re.search(r"^Parameters\s*\{", header, re.M)
    if match is None:
        return {}
    tokens = _TOKEN_RE.findall(header[match.end() :])
    params, _ = _parse_block(tokens, 0)
    return params


def _parse_block(tokens: list[str], i: int) -> tuple[dict, int]:
    """Parse tokens after an opening '{' up to its matching '}'."""
    out = {}
    while i < len(tokens):
        tok = tokens[i]
        if tok == "}":
            return out, i + 1
        if tok in (",", "\n"):
            i += 1
            continue
        key = tok
        i += 1
        if i < len(tokens) and tokens[i] == "{":
            out[key], i = _parse_block(tokens, i + 1)
            continue
        values = []
        while i < len(tokens) and tokens[i] not in (",", "\n", "}"):
            values.append(_parse_atom(tokens[i]))
            i += 1
        out[key] = values[0] if len(values) == 1 else values
    raise ValueError("Unterminated Parameters block in AmiraMesh header")


def _parse_atom(token: str):
    if token.startswith('"'):
        return re.sub(r"\\(.)", r"\1", token[1:-1])
    for convert in (int, float):
        try:
            return convert(token)
        except ValueError:
            pass
    return token


def _amira_type(dtype: np.dtype) -> str:
    try:
        return _NUMPY_TO_AMIRA[np.dtype(dtype).str[1:]]
    except KeyError:
        raise ValueError(
            f"dtype {np.dtype(dtype)} has no AmiraMesh equivalent; "
            f"use one of {sorted(set(_NUMPY_TO_AMIRA))}"
        ) from None


def _units_block(units: str | None) -> str:
    return f'    Units {{\n        Coordinates "{units}"\n    }}\n' if units else ""


# ---------------------------------------------------------------------------
# Uniform lattices
# ---------------------------------------------------------------------------


@dataclass
class AmiraLattice:
    """A uniform-coordinate scalar or vector field.

    Attributes:
        data: Array of shape ``(nz, ny, nx)`` or ``(nz, ny, nx, n_components)``.
        bounding_box: ``(xmin, xmax, ymin, ymax, zmin, zmax)`` — positions of
            the first and last voxel centres, in ``units``.
        units: Spatial unit string from the file (e.g. ``"nm"``), or None.
            Taken from the file as-is; it may be wrong (see data/README.md).
    """

    data: np.ndarray
    bounding_box: tuple[float, float, float, float, float, float]
    units: str | None = None

    @property
    def shape_xyz(self) -> tuple[int, int, int]:
        nz, ny, nx = self.data.shape[:3]  # (z, y, x) or (z, y, x, c)
        return nx, ny, nz

    @property
    def origin(self) -> np.ndarray:
        """Centre of voxel (0, 0, 0) as ``(x, y, z)``, in ``units``."""
        return np.asarray(self.bounding_box[0::2], dtype=float)  # mins: (x, y, z)

    @property
    def voxel_size(self) -> np.ndarray:
        """Voxel spacing as ``(x, y, z)``, in ``units``. Needs ≥ 2 voxels per axis."""
        n = np.asarray(self.shape_xyz)  # (nx, ny, nz)
        if (n < 2).any():
            raise ValueError(
                f"voxel size undefined for lattice of shape {tuple(n)} (x, y, z)"
            )
        bbox = np.asarray(self.bounding_box, dtype=float)
        return (bbox[1::2] - bbox[0::2]) / (n - 1)  # (max - min) / gaps: (x, y, z)


def read_lattice(path: str | Path, field_name: str | None = None) -> AmiraLattice:
    """Read a uniform lattice from an AmiraMesh file.

    Args:
        path: ``.am`` file.
        field_name: Lattice field to return; required only if the file holds
            more than one.
    """
    mesh = read_amiramesh(path)
    lattice_fields = [n for n, loc in mesh.locations.items() if loc == "Lattice"]
    if not lattice_fields:
        raise ValueError(f"{path}: no Lattice field found")
    if field_name is None:
        if len(lattice_fields) > 1:
            raise ValueError(
                f"{path}: several Lattice fields {lattice_fields}; pass field_name"
            )
        field_name = lattice_fields[0]
    elif field_name not in lattice_fields:
        raise ValueError(
            f"{path}: no Lattice field {field_name!r}; found {lattice_fields}"
        )

    coord_type = mesh.parameters.get("CoordType", "uniform")
    if coord_type != "uniform":
        raise NotImplementedError(
            f"{path}: CoordType {coord_type!r} not supported (only 'uniform')"
        )
    bbox = mesh.parameters.get("BoundingBox")
    if not isinstance(bbox, list) or len(bbox) != 6:
        raise ValueError(f"{path}: missing or malformed BoundingBox: {bbox!r}")

    units = mesh.parameters.get("Units", {}).get("Coordinates")
    return AmiraLattice(
        data=mesh.fields[field_name],
        bounding_box=tuple(float(v) for v in bbox),
        units=units,
    )


def write_lattice(path: str | Path, lattice: AmiraLattice) -> None:
    """Write a uniform lattice as binary little-endian AmiraMesh."""
    data = np.asarray(lattice.data)
    if data.ndim not in (3, 4):
        raise ValueError(
            f"lattice data must be (z, y, x) or (z, y, x, c), got shape {data.shape}"
        )
    if len(lattice.bounding_box) != 6:
        raise ValueError(
            f"bounding_box must have 6 values, got {lattice.bounding_box!r}"
        )
    type_name = _amira_type(data.dtype)
    n_comp = data.shape[3] if data.ndim == 4 else 1
    type_decl = f"{type_name}[{n_comp}]" if n_comp > 1 else type_name
    nz, ny, nx = data.shape[:3]  # (z, y, x) or (z, y, x, c)
    bbox = " ".join(f"{v:.9g}" for v in lattice.bounding_box)

    header = (
        "# AmiraMesh BINARY-LITTLE-ENDIAN 3.0\n\n\n"
        f"define Lattice {nx} {ny} {nz}\n\n"
        "Parameters {\n"
        + _units_block(lattice.units)
        + f'    Content "{nx}x{ny}x{nz} {type_decl}, uniform coordinates",\n'
        f"    BoundingBox {bbox},\n"
        '    CoordType "uniform"\n'
        "}\n\n"
        f"Lattice {{ {type_decl} Data }} @1\n\n"
        "# Data section follows\n@1\n"
    )
    # C order of (z, y, x[, c]): x varies fastest on disk, as Amira expects.
    payload = np.ascontiguousarray(data, dtype=data.dtype.newbyteorder("<")).tobytes()
    Path(path).write_bytes(header.encode("latin-1") + payload + b"\n")


# ---------------------------------------------------------------------------
# Spatial graphs
# ---------------------------------------------------------------------------

_GRAPH_CORE_FIELDS = {
    "VertexCoordinates",
    "EdgeConnectivity",
    "NumEdgePoints",
    "EdgePointCoordinates",
}


@dataclass
class SpatialGraph:
    """An Amira spatial graph (HxSpatialGraph): polylines joined at vertices.

    Each edge is a polyline whose first and last points coincide with its two
    vertices. Points of all edges are stored consecutively in ``points``.

    Attributes:
        vertices: ``(V, 3)`` float, ``(x, y, z)`` in ``units``.
        edges: ``(E, 2)`` int, vertex indices of each edge's start and end.
        num_edge_points: ``(E,)`` int, number of points in each edge.
        points: ``(P, 3)`` float, ``(x, y, z)`` in ``units``; P = sum(num_edge_points).
        vertex_attributes, edge_attributes, point_attributes: Extra per-element
            arrays keyed by Amira field name (e.g. ``ContinuationQuality``).
        units: Spatial unit string from the file, or None.
    """

    vertices: np.ndarray
    edges: np.ndarray
    num_edge_points: np.ndarray
    points: np.ndarray
    vertex_attributes: dict[str, np.ndarray] = field(default_factory=dict)
    edge_attributes: dict[str, np.ndarray] = field(default_factory=dict)
    point_attributes: dict[str, np.ndarray] = field(default_factory=dict)
    units: str | None = None

    @property
    def edge_offsets(self) -> np.ndarray:
        """Index into ``points`` of each edge's first point, plus a final end index."""
        return np.concatenate([[0], np.cumsum(self.num_edge_points)])

    def edge_points(self, edge: int) -> np.ndarray:
        """``(n, 3)`` points of one edge, from its start vertex to its end vertex."""
        start, stop = self.edge_offsets[edge : edge + 2]
        return self.points[start:stop]

    def validate(self) -> None:
        """Check array shapes and cross-references; raise ValueError if inconsistent."""
        n_v, n_e, n_p = len(self.vertices), len(self.edges), len(self.points)
        if self.vertices.shape != (n_v, 3) or self.points.shape != (n_p, 3):
            raise ValueError("vertices and points must have shape (n, 3)")
        if self.edges.shape != (n_e, 2) or self.num_edge_points.shape != (n_e,):
            raise ValueError("edges must be (E, 2) and num_edge_points (E,)")
        if n_e and (self.edges.min() < 0 or self.edges.max() >= n_v):
            raise ValueError("edges reference vertex indices out of range")
        if n_e and self.num_edge_points.min() < 2:
            raise ValueError(
                "every edge needs at least 2 points (its two end vertices)"
            )
        total = int(self.num_edge_points.sum())
        if total != n_p:
            raise ValueError(
                f"num_edge_points sums to {total}, but there are {n_p} points"
            )
        for kind, attrs, n in (
            ("vertex", self.vertex_attributes, n_v),
            ("edge", self.edge_attributes, n_e),
            ("point", self.point_attributes, n_p),
        ):
            for name, values in attrs.items():
                if len(values) != n:
                    raise ValueError(
                        f"{kind} attribute {name!r} has {len(values)} values, "
                        f"expected {n}"
                    )


def read_spatial_graph(path: str | Path) -> SpatialGraph:
    """Read an Amira spatial graph (e.g. Trace Correlation Lines output)."""
    mesh = read_amiramesh(path)
    content = mesh.parameters.get("ContentType")
    if content != "HxSpatialGraph":
        raise ValueError(
            f"{path}: ContentType is {content!r}, expected 'HxSpatialGraph'"
        )
    # Checked here, not in validate(): without them there is no graph to validate.
    missing = _GRAPH_CORE_FIELDS - mesh.fields.keys()
    if missing:
        raise ValueError(f"{path}: spatial graph missing fields {sorted(missing)}")

    attrs = {"VERTEX": {}, "EDGE": {}, "POINT": {}}
    for name, location in mesh.locations.items():
        if name not in _GRAPH_CORE_FIELDS and location in attrs:
            attrs[location][name] = mesh.fields[name]

    graph = SpatialGraph(
        vertices=mesh.fields["VertexCoordinates"].astype(float),  # (V, xyz)
        edges=mesh.fields["EdgeConnectivity"].astype(np.int64),  # (E, start end)
        num_edge_points=mesh.fields["NumEdgePoints"].astype(np.int64),  # (E,)
        points=mesh.fields["EdgePointCoordinates"].astype(float),  # (P, xyz)
        vertex_attributes=attrs["VERTEX"],
        edge_attributes=attrs["EDGE"],
        point_attributes=attrs["POINT"],
        units=mesh.parameters.get("Units", {}).get("Coordinates"),
    )
    graph.validate()
    return graph


def write_spatial_graph(path: str | Path, graph: SpatialGraph) -> None:
    """Write a spatial graph as ASCII AmiraMesh, readable by Amira.

    Coordinates are written as float32 and indices as int32 (Amira's types);
    attributes keep their dtype if Amira supports it.
    """
    graph.validate()
    sections = [
        ("VERTEX", "VertexCoordinates", np.asarray(graph.vertices, dtype=np.float32)),
        ("EDGE", "EdgeConnectivity", np.asarray(graph.edges, dtype=np.int32)),
        ("EDGE", "NumEdgePoints", np.asarray(graph.num_edge_points, dtype=np.int32)),
        ("POINT", "EdgePointCoordinates", np.asarray(graph.points, dtype=np.float32)),
    ]
    for location, attrs in (
        ("VERTEX", graph.vertex_attributes),
        ("EDGE", graph.edge_attributes),
        ("POINT", graph.point_attributes),
    ):
        for name, values in attrs.items():
            if name in _GRAPH_CORE_FIELDS:
                raise ValueError(f"attribute name {name!r} is reserved")
            if any(name == other for _, other, _ in sections):
                raise ValueError(
                    f"attribute name {name!r} is used twice; names must be unique "
                    "across vertices, edges and points"
                )
            sections.append((location, name, np.asarray(values)))

    lines = [
        "# AmiraMesh 3D ASCII 3.0\n\n",
        f"define VERTEX {len(graph.vertices)}",
        f"define EDGE {len(graph.edges)}",
        f"define POINT {len(graph.points)}\n",
        "Parameters {",
        _units_block(graph.units).rstrip("\n"),
        '    ContentType "HxSpatialGraph"',
        "}\n",
    ]
    lines = [line for line in lines if line]
    for index, (location, name, values) in enumerate(sections, start=1):
        type_name = _amira_type(values.dtype)
        n_comp = values.shape[1] if values.ndim == 2 else 1
        type_decl = f"{type_name}[{n_comp}]" if n_comp > 1 else type_name
        lines.append(f"{location} {{ {type_decl} {name} }} @{index}")
    lines.append("\n# Data section follows")

    for index, (_, _, values) in enumerate(sections, start=1):
        lines.append(f"@{index}")
        fmt = "%.9g" if values.dtype.kind == "f" else "%d"
        # One row per element; reshape(len, -1) would fail on an empty array.
        rows = values if values.ndim == 2 else values[:, None]
        lines.extend(" ".join(fmt % v for v in row) for row in rows)
        lines.append("")

    text = "\n".join(lines) + "\n"
    Path(path).write_text(text, encoding="latin-1", newline="\n")


# ---------------------------------------------------------------------------
# Orientation field encoding
# ---------------------------------------------------------------------------


def decode_orientation_codes(codes: np.ndarray) -> np.ndarray:
    """Decode Amira Cylinder Correlation ``ushort`` orientation codes.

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
    return np.stack(
        [np.cos(lo) * np.cos(hi), np.cos(lo) * np.sin(hi), -np.sin(lo)], axis=-1
    )


def orientation_code_table() -> np.ndarray:
    """``(65536, 3)`` unit axes for every possible ushort orientation code."""
    return decode_orientation_codes(np.arange(0x10000))
