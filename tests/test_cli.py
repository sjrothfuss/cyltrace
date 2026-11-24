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


def test_trace_command_writes_empty_graph_when_no_lines(tmp_path, capsys):
    _write_fields(tmp_path)
    args = _args(tmp_path)
    args[args.index("--min-seed") + 1] = "200"  # above the field maximum (100)
    assert main(args) == 0
    graph = read_spatial_graph(tmp_path / "lines.am")
    assert graph.vertices.shape == (0, 3)
    assert graph.edges.shape == (0, 2)
    assert graph.points.shape == (0, 3)
    assert graph.units == "nm"
    assert set(graph.edge_attributes) == {"CurvedLength"}
    assert set(graph.point_attributes) == {"ContinuationQuality"}
    assert "Traced 0 lines" in capsys.readouterr().err


def test_trace_command_writes_label_volume(tmp_path, capsys):
    import mrcfile

    _write_fields(tmp_path)
    vol = tmp_path / "labels.mrc"
    assert main(_args(tmp_path, "--min-distance", "8", "--label-volume", str(vol))) == 0
    assert str(vol) in capsys.readouterr().err
    with mrcfile.open(vol) as mrc:
        labels = mrc.data.copy()
        voxel = mrc.voxel_size
        origin = mrc.header.origin
    assert labels.dtype == np.uint16 and labels.shape == (30, 40, 80)
    assert float(voxel.x) == pytest.approx(20.0)  # 2 nm in Angstrom
    assert float(origin.x) == pytest.approx(1000.0)  # 100 nm, centre of voxel 0
    assert set(np.unique(labels)) == {0, 1}
    # Label 1 = edge 0 of the graph: its points' voxels are labelled.
    pts = read_spatial_graph(tmp_path / "lines.am").edge_points(0)
    idx = np.rint((pts - [100, 0, 0]) / 2.0).astype(int)
    assert np.all(labels[idx[:, 2], idx[:, 1], idx[:, 0]] == 1)
    assert np.count_nonzero(labels) == np.ptp(idx[:, 0]) + 1  # one voxel per x


def test_trace_command_label_volume_without_lines(tmp_path):
    import mrcfile

    _write_fields(tmp_path)
    args = _args(tmp_path, "--label-volume", str(tmp_path / "labels.mrc"))
    args[args.index("--min-seed") + 1] = "200"
    assert main(args) == 0
    with mrcfile.open(tmp_path / "labels.mrc") as mrc:
        assert not mrc.data.any()


def test_trace_command_rejects_float_orientation(tmp_path):
    _write_fields(tmp_path, orientation_dtype=np.float32)
    with pytest.raises(SystemExit, match="ushort"):
        main(_args(tmp_path))


# --- correlate ------------------------------------------------------------------


def _tube_mrc(path, dtype=np.float32):
    import mrcfile

    z, y, x = np.indices((32, 40, 48))
    rho = np.sqrt((y - 19.5) ** 2 + (z - 15.5) ** 2)
    vol = ((rho >= 2) & (rho <= 4)).astype(dtype) * (100 if dtype != np.float32 else 1)
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(vol)
        mrc.voxel_size = 10.0  # Angstrom
    return vol


def _correlate_args(tmp_path, src, *extra):
    return [
        "correlate", str(src), "-o", str(tmp_path / "out"),
        "--length", "160", "--outer-radius", "40", "--inner-radius", "20",
        "--mask-radius", "60", "--angular-sampling", "15", *extra,
    ]  # fmt: skip


def test_correlate_then_trace(tmp_path, capsys):
    _tube_mrc(tmp_path / "tomo.mrc")
    assert main(_correlate_args(tmp_path, tmp_path / "tomo.mrc")) == 0
    from cyltrace.io.amira import read_lattice

    cc = read_lattice(tmp_path / "out.CorrelationField.am")
    codes = read_lattice(tmp_path / "out.OrientationField.am")
    assert cc.data.dtype == np.uint8 and codes.data.dtype == np.uint16
    np.testing.assert_allclose(cc.voxel_size, 10.0)
    assert cc.data[16, 20, 24] > 0.5 * 255
    assert main(
        [
            "trace",
            "--correlation", str(tmp_path / "out.CorrelationField.am"),
            "--orientation", str(tmp_path / "out.OrientationField.am"),
            "-o", str(tmp_path / "lines.am"),
            "--min-seed", "150", "--min-continuation", "100",
            "--cone-length", "80", "--min-distance", "60",
        ]
    ) == 0  # fmt: skip
    graph = read_spatial_graph(tmp_path / "lines.am")
    assert len(graph.edges) == 1
    pts = graph.edge_points(0)
    assert np.ptp(pts[:, 0]) > 200  # runs along x, in Angstrom


def test_correlate_wedge_and_float_output(tmp_path):
    _tube_mrc(tmp_path / "tomo.mrc")
    tlt = tmp_path / "a.tlt"
    tlt.write_text("\n".join(str(a) for a in range(-60, 61, 3)))
    args = _correlate_args(
        tmp_path, tmp_path / "tomo.mrc", "--wedge", "slices", "--tilt-angles",
        str(tlt), "--float",
    )  # fmt: skip
    assert main(args) == 0
    from cyltrace.io.amira import read_lattice

    cc = read_lattice(tmp_path / "out.CorrelationField.am").data
    assert cc.dtype == np.float32 and cc.max() <= 1.0


def test_correlate_argument_errors(tmp_path):
    _tube_mrc(tmp_path / "bytes.mrc", dtype=np.int8)
    with pytest.raises(SystemExit, match="mrc-bytes"):
        main(_correlate_args(tmp_path, tmp_path / "bytes.mrc"))
    _tube_mrc(tmp_path / "tomo.mrc")
    with pytest.raises(SystemExit, match="tilt-angles"):
        main(_correlate_args(tmp_path, tmp_path / "tomo.mrc", "--wedge", "slices"))


def _mask_mrc(path, data):
    import mrcfile

    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(data)


def test_correlate_mask_zeroes_masked_region(tmp_path, capsys):
    vol = _tube_mrc(tmp_path / "tomo.mrc")
    mask = np.zeros(vol.shape, np.float32)
    mask[:, :, 30:] = 10.0  # threshold at the middle of [0, 10]
    _mask_mrc(tmp_path / "mask.mrc", mask)
    args = _correlate_args(
        tmp_path, tmp_path / "tomo.mrc", "--mask", str(tmp_path / "mask.mrc"),
        "--float",
    )  # fmt: skip
    assert main(args) == 0
    assert "37.5% of voxels excluded" in capsys.readouterr().err
    from cyltrace.io.amira import read_lattice

    cc = read_lattice(tmp_path / "out.CorrelationField.am").data
    assert np.all(cc[:, :, 30:] == 0)
    assert cc[16, 20, 20] > 0.5


def test_correlate_mask_errors(tmp_path):
    vol = _tube_mrc(tmp_path / "tomo.mrc")
    _mask_mrc(tmp_path / "small.mrc", np.zeros((4, 4, 4), np.float32))
    with pytest.raises(SystemExit, match="mask shape"):
        main(_correlate_args(tmp_path, tmp_path / "tomo.mrc", "--mask",
                             str(tmp_path / "small.mrc")))  # fmt: skip
    # Byte masks: 0/1 reads the same signed or unsigned; 0/255 does not.
    # (mrcfile writes uint8 as mode 6, so write int8 to get mode 0.)
    byte_mask = np.zeros(vol.shape, np.int8)
    byte_mask[:, :, 30:] = -1  # 255 read unsigned
    _mask_mrc(tmp_path / "bytes.mrc", byte_mask)
    with pytest.raises(SystemExit, match="mrc-bytes"):
        main(_correlate_args(tmp_path, tmp_path / "tomo.mrc", "--mask",
                             str(tmp_path / "bytes.mrc")))  # fmt: skip
    from cyltrace.io.amira import read_lattice

    cc_path = tmp_path / "out.CorrelationField.am"
    assert main(_correlate_args(tmp_path, tmp_path / "tomo.mrc", "--mask",
                                str(tmp_path / "bytes.mrc"), "--mrc-bytes",
                                "unsigned")) == 0  # fmt: skip
    assert not read_lattice(cc_path).data[:, :, 30:].any()
    _mask_mrc(tmp_path / "binary.mrc", (byte_mask != 0).astype(np.int8))
    assert main(_correlate_args(tmp_path, tmp_path / "tomo.mrc", "--mask",
                                str(tmp_path / "binary.mrc"))) == 0  # fmt: skip
    assert not read_lattice(cc_path).data[:, :, 30:].any()


TILTS = np.arange(-52.0, 46.0, 4.0)


def _wedged_noise_mrc(path, tilt_axis="y", elevation=3.0):
    """128³ white noise sampled through a slice-wise wedge at TILTS."""
    import mrcfile
    import torch

    from cyltrace.wedge import MissingWedge, wedge_weights

    g = torch.Generator().manual_seed(0)
    noise = torch.randn((128, 128, 128), generator=g)
    wedge = MissingWedge(tuple(TILTS), tilt_axis, "slices", elevation)
    w = wedge_weights(wedge, noise.shape)
    vol = torch.fft.irfftn(torch.fft.rfftn(noise) * w, s=noise.shape).numpy()
    with mrcfile.new(path) as mrc:
        mrc.set_data(vol.astype(np.float32))
        mrc.voxel_size = 10.0


def test_wedge_command_writes_tilt_angles(tmp_path, capsys):
    tilts = TILTS
    _wedged_noise_mrc(tmp_path / "tomo.mrc")
    out = tmp_path / "est.tlt"
    assert main(["wedge", str(tmp_path / "tomo.mrc"), "-o", str(out)]) == 0
    text = capsys.readouterr().out
    assert "tilt axis:       y" in text and "--axis-elevation 3" in text
    found = np.loadtxt(out)
    assert np.abs(found[:, None] - tilts[None]).min(1).max() < 0.5

    # The estimate feeds correlate's wedge options.
    _tube_mrc(tmp_path / "small.mrc")
    args = _correlate_args(
        tmp_path, tmp_path / "small.mrc", "--wedge", "slices", "--tilt-angles",
        str(out), "--axis-elevation", "3",
    )  # fmt: skip
    assert main(args) == 0


def test_correlate_estimates_wedge(tmp_path, capsys):
    _wedged_noise_mrc(tmp_path / "raw.mrc", tilt_axis="x", elevation=-2.0)
    _tube_mrc(tmp_path / "small.mrc")
    args = _correlate_args(
        tmp_path, tmp_path / "small.mrc", "--wedge", "estimate",
        "--estimate-from", str(tmp_path / "raw.mrc"),
    )  # fmt: skip
    assert main(args) == 0
    err = capsys.readouterr().err
    assert "axis x" in err and "tilts resolved" in err
    assert "wedge: slices" in err and "elevation -2" in err


def test_correlate_estimate_excludes_wedge_options(tmp_path):
    _tube_mrc(tmp_path / "tomo.mrc")
    src = tmp_path / "tomo.mrc"
    for extra in (
        ["--tilt-axis", "y"],
        ["--tilt-angles", "a.tlt"],
        ["--tilt-range", "-60", "60"],
        ["--axis-elevation", "0"],
    ):
        with pytest.raises(SystemExit, match="drop " + extra[0]):
            main(_correlate_args(tmp_path, src, "--wedge", "estimate", *extra))
    with pytest.raises(SystemExit, match="needs --wedge estimate"):
        main(_correlate_args(tmp_path, src, "--estimate-from", str(src)))
