import numpy as np
import pytest

from cyltrace.cli import main
from cyltrace.io.amira import AmiraLattice, read_spatial_graph, write_lattice


def _write_fields(tmp_path, orientation_dtype=np.uint16):
    z, y, _ = np.indices((30, 40, 80))
    corr = (100 * np.exp(-((y - 20) ** 2 + (z - 15) ** 2) / 4.5)).astype(np.uint8)
    # Code 0 decodes to the +x axis.
    orient = np.zeros(corr.shape, dtype=orientation_dtype)
    bbox = (100, 100 + 79 * 2.0, 0, 39 * 2.0, 0, 29 * 2.0)
    write_lattice(tmp_path / "c.am", AmiraLattice(corr, bbox, "nm"))
    write_lattice(tmp_path / "o.am", AmiraLattice(orient, bbox, "nm"))


def _args(tmp_path, *extra):
    return [
        "trace",
        "--correlation", str(tmp_path / "c.am"),
        "--orientation", str(tmp_path / "o.am"),
        "-o", str(tmp_path / "lines.am"),
        "--min-seed", "60", "--min-continuation", "40", "--cone-length", "20",
        *extra,
    ]  # fmt: skip


def test_trace_command_writes_spatial_graph(tmp_path, capsys):
    _write_fields(tmp_path)
    assert main(_args(tmp_path, "--min-distance", "8")) == 0
    graph = read_spatial_graph(tmp_path / "lines.am")
    assert len(graph.edges) == 1
    assert graph.units == "nm"
    pts = graph.edge_points(0)
    np.testing.assert_allclose(pts[:, 1], 40.0)  # y index 20 * 2 nm
    np.testing.assert_allclose(pts[:, 2], 30.0)
    assert "Traced 1 lines" in capsys.readouterr().err


def test_trace_command_rejects_float_orientation(tmp_path):
    _write_fields(tmp_path, orientation_dtype=np.float32)
    with pytest.raises(SystemExit, match="ushort"):
        main(_args(tmp_path))
