import mrcfile
import numpy as np
import pytest

from cyltrace.io.amira import (
    AmiraLattice,
    SpatialGraph,
    read_amiramesh,
    read_label,
    read_lattice,
    read_spatial_graph,
    write_lattice,
    write_spatial_graph,
)

# (dataset dir, file stem, (nx, ny, nz), voxel size in file units,
#  (vertices, edges, points))
REFERENCE_DATASETS = [
    (
        "microtubules_tutorial",
        "MicrotubuleExample",
        (200, 200, 160),
        11.78,
        (30, 15, 270),
    ),
    ("synapse_mts_p12", "0615D166YP12_bin2.rec", (204, 405, 117), 2.5, (14, 7, 134)),
]


def _small_graph():
    vertices = np.array([[0, 0, 0], [3, 0, 0], [0, 5, 1.5]], dtype=float)
    points = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [2, 0, 0],
            [3, 0, 0],  # edge 0
            [0, 0, 0],
            [0, 2.5, 0.75],
            [0, 5, 1.5],
        ],  # edge 1
        dtype=float,
    )
    return SpatialGraph(
        vertices=vertices,
        edges=np.array([[0, 1], [0, 2]]),
        num_edge_points=np.array([4, 3]),
        points=points,
        edge_attributes={"CurvedLength": np.array([3.0, 5.4], dtype=np.float32)},
        point_attributes={"ContinuationQuality": np.arange(7, dtype=np.float32) * 10.5},
        units="nm",
    )


# --- synthetic round trips -------------------------------------------------


@pytest.mark.parametrize(
    "dtype", [np.uint8, np.int8, np.uint16, np.int16, np.int32, np.float32, np.float64]
)
def test_lattice_round_trip(tmp_path, dtype):
    rng = np.random.default_rng(0)
    data = (rng.random((3, 4, 5)) * 120).astype(dtype)  # (z, y, x), non-cubic
    lattice = AmiraLattice(data=data, bounding_box=(10, 14, 20, 26, 30, 34), units="nm")
    write_lattice(tmp_path / "vol.am", lattice)

    back = read_lattice(tmp_path / "vol.am")
    assert back.data.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(back.data, data)
    assert back.bounding_box == (10, 14, 20, 26, 30, 34)
    assert back.units == "nm"
    assert back.shape_xyz == (5, 4, 3)
    np.testing.assert_allclose(back.voxel_size, [1.0, 2.0, 2.0])
    np.testing.assert_allclose(back.origin, [10, 20, 30])


def test_lattice_label(tmp_path):
    lattice = AmiraLattice(np.zeros((2, 2, 2), np.uint8), (0, 1, 0, 1, 0, 1), "nm")
    write_lattice(tmp_path / "plain.am", lattice)
    assert read_label(tmp_path / "plain.am") is None
    label = r'a "quoted" {label}, with a \ and 1.5x'
    write_lattice(tmp_path / "label.am", lattice, label)
    assert read_label(tmp_path / "label.am") == label
    back = read_lattice(tmp_path / "label.am")
    assert back.bounding_box == lattice.bounding_box and back.units == "nm"


def test_vector_lattice_round_trip(tmp_path):
    data = np.arange(2 * 3 * 4 * 3, dtype=np.float32).reshape(2, 3, 4, 3)
    write_lattice(
        tmp_path / "vec.am", AmiraLattice(data=data, bounding_box=(0, 3, 0, 2, 0, 1))
    )
    back = read_lattice(tmp_path / "vec.am")
    np.testing.assert_array_equal(back.data, data)
    assert back.units is None


def test_write_lattice_rejects_unsupported_dtype(tmp_path):
    data = np.zeros((2, 2, 2), dtype=np.int64)
    with pytest.raises(ValueError, match="no AmiraMesh equivalent"):
        write_lattice(
            tmp_path / "bad.am",
            AmiraLattice(data=data, bounding_box=(0, 1, 0, 1, 0, 1)),
        )


def test_spatial_graph_round_trip(tmp_path):
    graph = _small_graph()
    write_spatial_graph(tmp_path / "graph.am", graph)
    back = read_spatial_graph(tmp_path / "graph.am")

    np.testing.assert_allclose(back.vertices, graph.vertices)
    np.testing.assert_array_equal(back.edges, graph.edges)
    np.testing.assert_array_equal(back.num_edge_points, graph.num_edge_points)
    np.testing.assert_allclose(back.points, graph.points)
    np.testing.assert_allclose(
        back.edge_attributes["CurvedLength"], [3.0, 5.4], rtol=1e-6
    )
    np.testing.assert_allclose(
        back.point_attributes["ContinuationQuality"], np.arange(7) * 10.5
    )
    assert back.units == "nm"
    np.testing.assert_allclose(back.edge_points(1), graph.points[4:])


def test_spatial_graph_validation():
    graph = _small_graph()
    graph.num_edge_points = np.array([4, 4])
    with pytest.raises(ValueError, match="sums to 8"):
        graph.validate()


# --- parser details --------------------------------------------------------


def test_read_ascii_lattice(tmp_path):
    text = (
        "# AmiraMesh 3D ASCII 3.0\n\n"
        "define Lattice 2 1 1\n\n"
        'Parameters {\n    BoundingBox 0 1 0 0 0 0,\n    CoordType "uniform"\n}\n\n'
        "Lattice { ushort Data } @1\n\n"
        "# Data section follows\n@1\n7\n65535\n\n"
    )
    (tmp_path / "a.am").write_text(text)
    mesh = read_amiramesh(tmp_path / "a.am")
    np.testing.assert_array_equal(mesh.fields["Data"], [[[7, 65535]]])
    assert mesh.fields["Data"].dtype == np.uint16


def test_read_big_endian_binary(tmp_path):
    header = (
        "# AmiraMesh BINARY 2.1\n\ndefine Lattice 3 1 1\n\n"
        "Parameters {\n    BoundingBox 0 2 0 0 0 0\n}\n\n"
        "Lattice { short Data } @1\n\n# Data section follows\n@1\n"
    )
    payload = np.array([1, -2, 300], dtype=">i2").tobytes()
    (tmp_path / "be.am").write_bytes(header.encode() + payload + b"\n")
    np.testing.assert_array_equal(
        read_lattice(tmp_path / "be.am").data.ravel(), [1, -2, 300]
    )


def test_parameters_nested_and_quoted(tmp_path):
    text = (
        "# AmiraMesh 3D ASCII 3.0\n\ndefine Lattice 1 1 1\n\n"
        "Parameters {\n"
        '    Units {\n        Coordinates "nm"\n    }\n'
        '    Log "a {brace} and \\"quote\\"\nspanning lines",\n'
        "    BoundingBox 1 1 2 2 3 3,\n"
        '    CoordType "uniform"\n}\n\n'
        "Lattice { byte Data } @1\n\n# Data section follows\n@1\n5\n"
    )
    (tmp_path / "p.am").write_text(text)
    params = read_amiramesh(tmp_path / "p.am").parameters
    assert params["Units"] == {"Coordinates": "nm"}
    assert params["Log"] == 'a {brace} and "quote"\nspanning lines'
    assert params["BoundingBox"] == [1, 1, 2, 2, 3, 3]


def test_crlf_header_with_binary_data(tmp_path):
    # Explicit bytes, so this covers Windows line endings on every OS.
    header = (
        "# AmiraMesh BINARY-LITTLE-ENDIAN 3.0\n\ndefine Lattice 6 1 1\n\n"
        'Parameters {\n    Log "two\nlines",\n    BoundingBox 0 5 0 0 0 0\n}\n\n'
        "Lattice { byte Data } @1\n\n# Data section follows\n@1\n"
    ).replace("\n", "\r\n")
    payload = b"\r\n\x01\r\n\x02"  # CRLF bytes in the data must survive
    (tmp_path / "crlf.am").write_bytes(header.encode() + payload + b"\r\n")
    mesh = read_amiramesh(tmp_path / "crlf.am")
    assert mesh.parameters["Log"] == "two\nlines"
    assert mesh.parameters["BoundingBox"] == [0, 5, 0, 0, 0, 0]
    assert mesh.fields["Data"].tobytes() == payload


def test_compressed_data_rejected(tmp_path):
    text = (
        "# AmiraMesh BINARY-LITTLE-ENDIAN 3.0\n\ndefine Lattice 2 2 2\n\n"
        "Parameters {\n    BoundingBox 0 1 0 1 0 1\n}\n\n"
        "Lattice { byte Data } @1(HxZip,12)\n\n# Data section follows\n@1\n"
    )
    (tmp_path / "z.am").write_bytes(text.encode() + b"\x00" * 12 + b"\n")
    with pytest.raises(NotImplementedError, match="HxZip"):
        read_amiramesh(tmp_path / "z.am")


def test_duplicate_field_names_rejected(tmp_path):
    graph = _small_graph()
    graph.vertex_attributes = {"Label": np.array([1, 2, 3], dtype=np.int32)}
    graph.edge_attributes = {"Label": np.array([4, 5], dtype=np.int32)}
    with pytest.raises(ValueError, match="'Label' is used twice"):
        write_spatial_graph(tmp_path / "dup.am", graph)

    # A file from another program: rename one field in the text we write.
    graph.edge_attributes = {"Other": graph.edge_attributes["Label"]}
    write_spatial_graph(tmp_path / "dup.am", graph)
    text = (tmp_path / "dup.am").read_text().replace("int Other", "int Label")
    (tmp_path / "dup.am").write_text(text)
    with pytest.raises(ValueError, match="'Label' \\(on VERTEX and EDGE\\)"):
        read_spatial_graph(tmp_path / "dup.am")


def test_not_amiramesh(tmp_path):
    (tmp_path / "x.am").write_text("# HyperSurface 0.1 ASCII\n")
    with pytest.raises(ValueError, match="not an AmiraMesh file"):
        read_amiramesh(tmp_path / "x.am")


# --- Amira reference data (skipped when data/ is absent) -------------------


@pytest.mark.filterwarnings(
    "ignore:Map ID string not found", "ignore:Unrecognised machine stamp"
)
@pytest.mark.parametrize("dataset, stem, shape_xyz, voxel, _counts", REFERENCE_DATASETS)
def test_reference_fields(amira_reference, dataset, stem, shape_xyz, voxel, _counts):
    d = amira_reference / dataset
    corr = read_lattice(d / f"{stem}.CorrelationField.am")
    orient = read_lattice(d / f"{stem}.OrientationField.am")
    tomo = read_lattice(d / "input.am")

    for lattice in (corr, orient, tomo):
        assert lattice.shape_xyz == shape_xyz
        np.testing.assert_allclose(lattice.voxel_size, voxel, rtol=1e-5)
        assert lattice.bounding_box == corr.bounding_box
    assert corr.data.dtype == np.uint8
    assert orient.data.dtype == np.uint16
    assert tomo.data.dtype == np.uint8

    # Amira writes unsigned bytes into a mode-0 (signed) MRC; the voxel order
    # must match mrcfile's (z, y, x) exactly.
    with mrcfile.open(d / "input.mrc", permissive=True) as mrc:
        np.testing.assert_array_equal(tomo.data, mrc.data.view(np.uint8))


@pytest.mark.parametrize("dataset, stem, _shape, _voxel, counts", REFERENCE_DATASETS)
def test_reference_spatial_graph(
    amira_reference, dataset, stem, _shape, _voxel, counts
):
    graph = read_spatial_graph(
        amira_reference / dataset / f"{stem}.CorrelationLines.am"
    )
    assert (len(graph.vertices), len(graph.edges), len(graph.points)) == counts
    assert "ContinuationQuality" in graph.point_attributes
    assert {
        "CurvedLength",
        "OrientationTheta",
        "OrientationPhi",
    } <= graph.edge_attributes.keys()

    # Each edge's polyline starts and ends on its vertices.
    for e, (v0, v1) in enumerate(graph.edges):
        pts = graph.edge_points(e)
        np.testing.assert_allclose(pts[0], graph.vertices[v0], atol=1e-3)
        np.testing.assert_allclose(pts[-1], graph.vertices[v1], atol=1e-3)


@pytest.mark.parametrize("dataset, stem, _shape, _voxel, _counts", REFERENCE_DATASETS)
def test_reference_spatial_graph_rewrite(
    amira_reference, tmp_path, dataset, stem, _shape, _voxel, _counts
):
    graph = read_spatial_graph(
        amira_reference / dataset / f"{stem}.CorrelationLines.am"
    )
    write_spatial_graph(tmp_path / "copy.am", graph)
    back = read_spatial_graph(tmp_path / "copy.am")
    np.testing.assert_array_equal(back.points, graph.points)
    np.testing.assert_array_equal(back.edges, graph.edges)
    for name, values in graph.point_attributes.items():
        np.testing.assert_array_equal(back.point_attributes[name], values)
