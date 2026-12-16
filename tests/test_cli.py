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
        "-o", str(tmp_path / "lines"),
        "--min-seed", "60", "--min-continuation", "40", "--cone-length", "20",
        *extra,
    ]  # fmt: skip


def _no_seed_args(tmp_path, *extra):
    args = _args(tmp_path, *extra)
    args[args.index("--min-seed") + 1] = "200"  # above the field maximum (100)
    return args


def _read_star(path):
    import starfile

    tables = starfile.read(path)
    assert set(tables) == {"optics", "particles"}
    return tables["optics"], tables["particles"]


def test_trace_command_writes_star_and_mask(tmp_path, capsys):
    import mrcfile

    _write_fields(tmp_path)
    assert main(_args(tmp_path, "--min-distance", "8", "--amira")) == 0
    err = capsys.readouterr().err
    assert "Traced 1 lines" in err and "lines_CorrelationLines.star" in err
    optics, pts = _read_star(tmp_path / "lines_CorrelationLines.star")
    assert optics["rlnImagePixelSize"].tolist() == [20.0]  # 2 nm in Angstrom
    assert (pts["rlnHelicalTubeID"] == 1).all()
    assert (pts["rlnOpticsGroup"] == 1).all()
    np.testing.assert_allclose(pts["rlnCoordinateY"], 20.0)  # voxels
    np.testing.assert_allclose(pts["rlnCoordinateZ"], 15.0)
    track = pts["rlnHelicalTrackLengthAngst"].to_numpy()
    assert track[0] == 0 and (np.diff(track) > 0).all()
    # The star file and the .am graph hold the same line.
    graph = read_spatial_graph(tmp_path / "lines_CorrelationLines.am")
    assert len(graph.edges) == 1 and graph.units == "nm"
    gpts = graph.edge_points(0)
    xyz = pts[["rlnCoordinateX", "rlnCoordinateY", "rlnCoordinateZ"]].to_numpy()
    np.testing.assert_allclose(gpts, [100, 0, 0] + 2.0 * xyz)
    assert track[-1] == pytest.approx(10 * graph.edge_attributes["CurvedLength"][0])
    np.testing.assert_allclose(
        pts["cylContinuationQuality"], graph.point_attributes["ContinuationQuality"]
    )
    # The mask: label 1 on the line's voxels, on the field's grid, in Angstrom.
    with mrcfile.open(tmp_path / "lines_CorrelationLines.mrc") as mrc:
        labels = mrc.data.copy()
        voxel, origin = mrc.voxel_size, mrc.header.origin
    assert labels.dtype == np.uint16 and labels.shape == (30, 40, 80)
    assert float(voxel.x) == pytest.approx(20.0)
    assert float(origin.x) == pytest.approx(1000.0)  # 100 nm, centre of voxel 0
    assert set(np.unique(labels)) == {0, 1}
    idx = np.rint(xyz).astype(int)
    assert np.all(labels[idx[:, 2], idx[:, 1], idx[:, 0]] == 1)
    assert np.count_nonzero(labels) == np.ptp(idx[:, 0]) + 1  # one voxel per x


def test_trace_command_writes_no_amira_by_default(tmp_path):
    _write_fields(tmp_path)
    assert main(_args(tmp_path, "--min-distance", "8")) == 0
    assert sorted(p.name for p in tmp_path.glob("lines*")) == [
        "lines_CorrelationLines.mrc",
        "lines_CorrelationLines.star",
    ]


def test_trace_command_empty_outputs_and_warning_when_no_lines(tmp_path, capsys):
    import mrcfile

    _write_fields(tmp_path)
    assert main(_no_seed_args(tmp_path, "--amira")) == 0
    err = capsys.readouterr().err
    assert "Traced 0 lines" in err
    assert "warning: no lines were traced" in err
    assert "--min-seed (200; correlation maximum 100)" in err
    optics, pts = _read_star(tmp_path / "lines_CorrelationLines.star")
    assert optics["rlnImagePixelSize"].tolist() == [20.0]
    assert len(pts) == 0 and "rlnHelicalTubeID" in pts.columns
    with mrcfile.open(tmp_path / "lines_CorrelationLines.mrc") as mrc:
        assert mrc.data.shape == (30, 40, 80) and not mrc.data.any()
    graph = read_spatial_graph(tmp_path / "lines_CorrelationLines.am")
    assert graph.edges.shape == (0, 2) and graph.units == "nm"
    assert set(graph.edge_attributes) == {"CurvedLength"}
    assert set(graph.point_attributes) == {"ContinuationQuality"}


def test_trace_command_too_many_filaments_keeps_star_and_graph(tmp_path, monkeypatch):
    import cyltrace.cli

    def overflow(lines, shape):
        raise ValueError("too many filaments for uint16 labels: 70000 > 65535")

    monkeypatch.setattr(cyltrace.cli, "lines_to_label_volume", overflow)
    _write_fields(tmp_path)
    with pytest.raises(SystemExit, match="too many filaments") as err:
        main(_args(tmp_path, "--min-distance", "8", "--amira"))
    assert "lines_CorrelationLines.star" in str(err.value)
    assert (tmp_path / "lines_CorrelationLines.star").exists()
    assert (tmp_path / "lines_CorrelationLines.am").exists()
    assert not (tmp_path / "lines_CorrelationLines.mrc").exists()


def test_trace_command_rejects_float_orientation(tmp_path):
    _write_fields(tmp_path, orientation_dtype=np.float32)
    with pytest.raises(SystemExit, match="ushort"):
        main(_args(tmp_path))


# --- correlate ------------------------------------------------------------------


def _tube_mrc(path, dtype=np.float32, voxel_size=10.0):
    # voxel_size in Angstrom; None leaves the header without one.
    import mrcfile

    z, y, x = np.indices((32, 40, 48))
    rho = np.sqrt((y - 19.5) ** 2 + (z - 15.5) ** 2)
    vol = ((rho >= 2) & (rho <= 4)).astype(dtype) * (100 if dtype != np.float32 else 1)
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(vol)
        if voxel_size is not None:
            mrc.voxel_size = voxel_size  # Angstrom
    return vol


def _correlate_args(tmp_path, src, *extra, wedge="none"):
    # wedge "none" by default: the synthetic tubes have no missing wedge.
    # Lengths in nm (1 nm voxels by default).
    return [
        "correlate", str(src), "-o", str(tmp_path / "out"),
        "--length", "16", "--outer-radius", "4", "--inner-radius", "2",
        "--mask-radius", "6", "--angular-sampling", "15",
        *(["--wedge", wedge] if wedge else []), *extra,
    ]  # fmt: skip


def test_correlate_then_trace(tmp_path, capsys):
    _tube_mrc(tmp_path / "tomo.mrc")
    assert main(_correlate_args(tmp_path, tmp_path / "tomo.mrc")) == 0
    from cyltrace.io.mrc import read_mrc_lattice

    # By default: MRC fields only, no Amira files.
    assert not list(tmp_path.glob("*.am"))
    cc = read_mrc_lattice(tmp_path / "out_CorrelationField.mrc")
    codes = read_mrc_lattice(tmp_path / "out_OrientationField.mrc")
    # MRC has no unsigned byte: the byte-scale CC (0-255) is stored as uint16.
    assert cc.data.dtype == np.uint16 and cc.data.max() <= 255
    assert codes.data.dtype == np.uint16
    np.testing.assert_allclose(cc.voxel_size, 10.0)
    assert cc.data[16, 20, 24] > 0.5 * 255
    assert main(
        [
            "trace",
            "--correlation", str(tmp_path / "out_CorrelationField.mrc"),
            "--orientation", str(tmp_path / "out_OrientationField.mrc"),
            "--min-seed", "150", "--min-continuation", "100",
            "--cone-length", "8", "--min-distance", "6",
        ]
    ) == 0  # fmt: skip
    # Default prefix: the correlation path without _CorrelationField.mrc.
    _, pts = _read_star(tmp_path / "out_CorrelationLines.star")
    assert pts["rlnHelicalTubeID"].nunique() == 1
    assert np.ptp(pts["rlnCoordinateX"]) > 20  # runs along x, in voxels
    assert (tmp_path / "out_CorrelationLines.mrc").exists()
    assert not list(tmp_path.glob("*.am"))


def test_correlate_amira_flag_also_writes_matching_am_fields(tmp_path, capsys):
    from cyltrace.io.amira import read_lattice
    from cyltrace.io.mrc import read_mrc_lattice

    _tube_mrc(tmp_path / "tomo.mrc")
    assert main(_correlate_args(tmp_path, tmp_path / "tomo.mrc", "--amira")) == 0
    assert "out_CorrelationField.am" in capsys.readouterr().err
    for name, dtype in (
        ("CorrelationField", np.uint8),
        ("OrientationField", np.uint16),
    ):
        am = read_lattice(tmp_path / f"out_{name}.am")
        mrc = read_mrc_lattice(tmp_path / f"out_{name}.mrc")
        assert am.data.dtype == dtype
        np.testing.assert_array_equal(am.data, mrc.data)
        assert am.units == "nm"  # the .mrc is in Angstrom
        np.testing.assert_allclose(10 * am.voxel_size, mrc.voxel_size)


def test_correlate_with_slice_wedge(tmp_path):
    _tube_mrc(tmp_path / "tomo.mrc")
    tlt = tmp_path / "a.tlt"
    tlt.write_text("\n".join(str(a) for a in range(-60, 61, 3)))
    args = _correlate_args(
        tmp_path, tmp_path / "tomo.mrc", "--wedge", "slices", "--tilt-angles",
        str(tlt),
    )  # fmt: skip
    assert main(args) == 0
    from cyltrace.io.mrc import read_mrc_lattice

    cc = read_mrc_lattice(tmp_path / "out_CorrelationField.mrc").data
    assert cc.dtype == np.uint16 and 0.5 * 255 < cc.max() <= 255  # 255 x CC


def test_correlate_reads_byte_mrcs_without_a_sign_option(tmp_path, capsys):
    _tube_mrc(tmp_path / "bytes.mrc", dtype=np.int8)  # mode 0, values 0/100
    assert main(_correlate_args(tmp_path, tmp_path / "bytes.mrc")) == 0
    assert (
        "bytes.mrc: byte MRC, read as unsigned (header minimum/maximum)"
        in capsys.readouterr().err
    )
    with pytest.raises(SystemExit):  # the option is gone
        main(_correlate_args(tmp_path, tmp_path / "bytes.mrc", "--mrc-bytes", "signed"))


def test_correlate_argument_errors(tmp_path):
    _tube_mrc(tmp_path / "tomo.mrc")
    with pytest.raises(SystemExit, match="tilt-angles"):
        main(_correlate_args(tmp_path, tmp_path / "tomo.mrc", "--wedge", "slices"))


def test_correlate_min_std_zeroes_low_variance_regions(tmp_path):
    from cyltrace.io.mrc import read_mrc_lattice

    _tube_mrc(tmp_path / "tomo.mrc")  # 0/1 values: local std is at most 0.5
    args = _correlate_args(tmp_path, tmp_path / "tomo.mrc", "--min-std", "1")
    assert main(args) == 0
    cc = read_mrc_lattice(tmp_path / "out_CorrelationField.mrc").data
    assert not cc.any()
    with pytest.raises(SystemExit):  # renamed to --min-std
        main(_correlate_args(tmp_path, tmp_path / "tomo.mrc", "--threshold", "1"))


def test_help_groups_options(capsys):
    with pytest.raises(SystemExit):
        main(["run", "--help"])
    out = capsys.readouterr().out
    titles = ["options:", "template:", "missing wedge:", "tracing:", "advanced:"]
    positions = [out.index(f"\n{t}\n") for t in titles]
    assert positions == sorted(positions)
    options = out[positions[0] : positions[1]]
    advanced = out[positions[-1] :]
    for flag in ("--contrast", "--mask", "--device", "--species", "--angpix"):
        assert flag in options
    for flag in (
        "--amira", "--angular-sampling", "--min-std", "--tile-size",
        "--min-angle-to-z", "--min-step", "--direction-coefficient",
    ):  # fmt: skip
        assert flag in advanced
    assert "--float" not in out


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
    )  # fmt: skip
    assert main(args) == 0
    assert "37.5% of voxels excluded" in capsys.readouterr().err
    from cyltrace.io.mrc import read_mrc_lattice

    cc = read_mrc_lattice(tmp_path / "out_CorrelationField.mrc").data
    assert np.all(cc[:, :, 30:] == 0)
    assert cc[16, 20, 20] > 0.5 * 255


def test_correlate_mask_errors(tmp_path):
    vol = _tube_mrc(tmp_path / "tomo.mrc")
    _mask_mrc(tmp_path / "small.mrc", np.zeros((4, 4, 4), np.float32))
    with pytest.raises(SystemExit, match="mask shape"):
        main(_correlate_args(tmp_path, tmp_path / "tomo.mrc", "--mask",
                             str(tmp_path / "small.mrc")))  # fmt: skip
    # Byte masks exclude nonzero voxels, so 0/255 works whichever way its sign
    # is read (as signed it is 0/-1). mrcfile writes int8 as mode 0.
    byte_mask = np.zeros(vol.shape, np.int8)
    byte_mask[:, :, 30:] = -1  # 255 read unsigned
    _mask_mrc(tmp_path / "bytes.mrc", byte_mask)
    from cyltrace.io.mrc import read_mrc_lattice as read_lattice

    cc_path = tmp_path / "out_CorrelationField.mrc"
    assert main(_correlate_args(tmp_path, tmp_path / "tomo.mrc", "--mask",
                                str(tmp_path / "bytes.mrc"))) == 0  # fmt: skip
    assert not read_lattice(cc_path).data[:, :, 30:].any()
    assert read_lattice(cc_path).data[16, 20, 20] > 0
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


# --- defaults, devices, species presets, run ---------------------------------


def test_device_parsing(monkeypatch):
    import torch

    from cyltrace.cli import _devices

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert _devices(None) == ["cuda:0", "cuda:1"]  # default: all GPUs
    assert _devices("1") == ["cuda:1"]
    assert _devices("1,0,1") == ["cuda:1", "cuda:0"]
    assert _devices("-1") == ["cpu"]
    with pytest.raises(SystemExit, match="can't find GPU 7, try changing"):
        _devices("0,7")
    with pytest.raises(SystemExit, match="cannot be combined"):
        _devices("-1,0")
    with pytest.raises(SystemExit, match="GPU indices"):
        _devices("cuda:0")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    assert _devices(None) == ["cpu"]  # no GPU: CPU


def test_trace_defaults_output_and_thresholds(tmp_path, capsys):
    _write_fields(tmp_path)  # c.am: peak 100
    args = [
        "trace", "--correlation", str(tmp_path / "c.am"),
        "--orientation", str(tmp_path / "o.am"), "--cone-length", "20",
        "--min-distance", "8", "--device", "-1",
    ]  # fmt: skip
    assert main(args) == 0
    err = capsys.readouterr().err
    assert "--min-seed not given; using 80% of the correlation maximum (100)" in err
    assert "--min-continuation not given; using 70%" in err
    _, pts = _read_star(tmp_path / "c_CorrelationLines.star")  # default prefix
    assert pts["rlnHelicalTubeID"].nunique() == 1
    assert (tmp_path / "c_CorrelationLines.mrc").exists()


def test_trace_species_preset_and_override(tmp_path, capsys):
    _write_fields(tmp_path)  # units nm, voxel 2 nm
    base = [
        "trace", "--correlation", str(tmp_path / "c.am"),
        "--orientation", str(tmp_path / "o.am"), "-o", str(tmp_path / "l"),
    ]  # fmt: skip
    with pytest.raises(SystemExit, match="--cone-length required"):
        main(base)
    assert main([*base, "--species", "actin", "--min-distance", "5"]) == 0
    err = capsys.readouterr().err
    # Preset values in nm (the input's units); the explicit option is not listed.
    assert "actin preset (nm): cone length 100, cone angle 37, min step 0.1" in err
    assert "min distance" not in err.split("actin preset")[1].splitlines()[0]
    _, pts = _read_star(tmp_path / "l_CorrelationLines.star")
    assert pts["rlnHelicalTubeID"].nunique() == 1


def test_correlate_wedge_default(tmp_path, capsys):
    _tube_mrc(tmp_path / "tomo.mrc")
    tlt = tmp_path / "a.tlt"
    tlt.write_text("\n".join(str(a) for a in range(-60, 61, 3)))
    src = tmp_path / "tomo.mrc"
    assert (
        main(_correlate_args(tmp_path, src, "--tilt-angles", str(tlt), wedge=None)) == 0
    )
    assert "wedge: slices" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="--tilt-axis needs --tilt-angles"):
        main(_correlate_args(tmp_path, src, "--tilt-axis", "x", wedge=None))
    # No wedge in the synthetic tube: the default estimate fails, with a hint.
    with pytest.raises(SystemExit, match="pass --wedge none"):
        main(_correlate_args(tmp_path, src, wedge=None))


def test_correlate_requires_template_or_species(tmp_path):
    _tube_mrc(tmp_path / "tomo.mrc")
    with pytest.raises(
        SystemExit, match="--length, --outer-radius, --mask-radius required"
    ):
        main(["correlate", str(tmp_path / "tomo.mrc"), "--wedge", "none"])


def test_run_microtubule_preset_with_defaults(tmp_path, capsys):
    # 6 nm voxels make the microtubule preset fit the small synthetic volume.
    _tube_mrc(tmp_path / "tomo.mrc", voxel_size=60.0)
    args = [
        "run", str(tmp_path / "tomo.mrc"), "--species", "microtubule",
        "--wedge", "none", "--angular-sampling", "15", "--device", "-1",
        "--amira",
        "--min-length", "100",  # the preset's 360 nm exceeds the 288 nm tube
    ]  # fmt: skip
    assert main(args) == 0
    err = capsys.readouterr().err
    assert (
        "microtubule preset (nm): length 150, outer radius 14, "
        "mask radius 19, inner radius 8.6" in err
    )
    trace_preset = (
        "microtubule preset (nm): cone length 150, cone angle 20, "
        "min step 0.1, min distance 25\n"  # min length overridden
    )
    assert trace_preset in err
    assert "--min-seed not given" in err
    for ext in ("mrc", "am"):  # --amira adds the .am versions of the fields
        for name in ("CorrelationField", "OrientationField"):
            assert (tmp_path / f"tomo_{name}.{ext}").exists()  # default prefix
    for ext in ("mrc", "star", "am"):
        assert (tmp_path / f"tomo_CorrelationLines.{ext}").exists()
    graph = read_spatial_graph(tmp_path / "tomo_CorrelationLines.am")
    assert len(graph.edges) >= 1
    _, pts = _read_star(tmp_path / "tomo_CorrelationLines.star")
    assert pts["rlnHelicalTubeID"].nunique() == len(graph.edges)


def test_run_on_nm_am_input(tmp_path):
    vol = _tube_mrc(tmp_path / "ref.mrc")
    bbox = (0, 47.0, 0, 39.0, 0, 31.0)  # 1 nm voxels
    write_lattice(tmp_path / "tomo.am", AmiraLattice(vol, bbox, "nm"))
    args = [
        "run", str(tmp_path / "tomo.am"), "--wedge", "none", "--device", "-1",
        "--length", "16", "--outer-radius", "4", "--inner-radius", "2",
        "--mask-radius", "6", "--angular-sampling", "15",
        "--cone-length", "8", "--min-distance", "6",
    ]  # fmt: skip
    assert main(args) == 0
    optics, pts = _read_star(tmp_path / "tomo_CorrelationLines.star")
    assert optics["rlnImagePixelSize"].tolist() == [10.0]  # 1 nm in Angstrom
    assert len(pts) > 0
    assert np.ptp(pts["rlnCoordinateX"]) > 20  # a long line along x, in voxels


# --- pixel size: header checks and --angpix ------------------------------------


def _header(path):
    import mrcfile

    with mrcfile.open(path) as mrc:
        return float(mrc.voxel_size.x), float(mrc.header.origin.x), int(mrc.header.mode)


def _run_args(src, *extra):
    return [
        "run", str(src), "--wedge", "none", "--device", "-1",
        "--length", "16", "--outer-radius", "4", "--inner-radius", "2",
        "--mask-radius", "6", "--angular-sampling", "15",
        "--cone-length", "8", "--min-distance", "6", *extra,
    ]  # fmt: skip


def test_angpix_corrects_a_mislabeled_header(tmp_path, capsys):
    import mrcfile

    # True pixel size 10 A, header 10x too large (like the Amira tutorial data).
    _tube_mrc(tmp_path / "tomo.mrc", voxel_size=100.0)
    with mrcfile.open(tmp_path / "tomo.mrc", mode="r+") as mrc:
        mrc.header.origin = (500.0, 0.0, 0.0)  # voxel 0 at x = 5 voxels
    with pytest.raises(SystemExit, match="shorter than one voxel"):
        main(_run_args(tmp_path / "tomo.mrc"))
    err = capsys.readouterr().err
    # Without --angpix the lengths are too short at 100 A: warnings, then the
    # tracer refuses the 8 nm cone.
    assert "warning: --outer-radius 4 nm is 0.4 voxels at 100 A per voxel" in err
    assert "warning: --cone-length 8 nm is 0.8 voxels" in err
    assert "pixel size 100 A (header)" in err

    assert main(_run_args(tmp_path / "tomo.mrc", "--angpix", "10", "--amira")) == 0
    err = capsys.readouterr().err
    assert "pixel size 10 A (--angpix)" in err and "warning" not in err
    # Every output carries the corrected pixel size; the origin stays at 5 voxels.
    for name, mode in (
        ("CorrelationField", 6),  # byte-scale CC as uint16
        ("OrientationField", 6),
        ("CorrelationLines", 6),
    ):
        assert _header(tmp_path / f"tomo_{name}.mrc") == (10.0, 50.0, mode)
        assert mrcfile.validate(str(tmp_path / f"tomo_{name}.mrc"))
    optics, pts = _read_star(tmp_path / "tomo_CorrelationLines.star")
    assert optics["rlnImagePixelSize"].tolist() == [10.0]
    assert np.ptp(pts["rlnCoordinateX"]) > 20
    graph = read_spatial_graph(tmp_path / "tomo_CorrelationLines.am")
    assert graph.units == "nm"
    # Tracing the written fields needs no override: their headers are right.
    assert main(["trace", "--correlation", str(tmp_path / "tomo_CorrelationField.mrc"),
                 "--orientation", str(tmp_path / "tomo_OrientationField.mrc"),
                 "-o", str(tmp_path / "again"), "--min-seed", "150",
                 "--min-continuation", "100", "--cone-length", "8"]) == 0  # fmt: skip
    assert _read_star(tmp_path / "again_CorrelationLines.star")[0][
        "rlnImagePixelSize"
    ].tolist() == [10.0]


def test_missing_or_default_pixel_size(tmp_path, capsys):
    _tube_mrc(tmp_path / "none.mrc", voxel_size=None)
    with pytest.raises(SystemExit, match="no pixel size in its header; pass --angpix"):
        main(_correlate_args(tmp_path, tmp_path / "none.mrc"))
    assert main(_correlate_args(tmp_path, tmp_path / "none.mrc", "--angpix", "10")) == 0
    assert _header(tmp_path / "out_CorrelationField.mrc")[0] == 10.0
    capsys.readouterr()
    _tube_mrc(tmp_path / "one.mrc", voxel_size=1.0)
    main(_correlate_args(tmp_path, tmp_path / "one.mrc", "--length", "1.6",
                         "--outer-radius", "0.4", "--inner-radius", "0.2",
                         "--mask-radius", "0.6"))  # fmt: skip
    assert "pixel size of exactly 1 Angstrom" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="--angpix must be positive"):
        main(_correlate_args(tmp_path, tmp_path / "one.mrc", "--angpix", "0"))


def test_template_wider_than_the_thinnest_axis_is_an_error(tmp_path):
    _tube_mrc(tmp_path / "tomo.mrc")  # (z, y, x) = (32, 40, 48), 1 nm voxels
    for radius in ("--outer-radius", "--mask-radius"):
        with pytest.raises(
            SystemExit,
            match=f"{radius} 17 nm gives a 34-voxel diameter, wider "
            r"than the volume's smallest axis \(z: 32 voxels",
        ):
            main(_correlate_args(tmp_path, tmp_path / "tomo.mrc", radius, "17"))
    # Radii that fit, but a template box (length 40 nm, mask radius 6 nm:
    # 2 * ceil(hypot(20, 6)) + 3 = 45 voxels) that does not.
    with pytest.raises(SystemExit, match=r"needs a 45-voxel box .*\(z: 32 voxels"):
        main(_correlate_args(tmp_path, tmp_path / "tomo.mrc", "--length", "40"))


def test_am_with_unknown_units_needs_angpix(tmp_path):
    vol = _tube_mrc(tmp_path / "ref.mrc")
    bbox = (0, 47.0, 0, 39.0, 0, 31.0)
    write_lattice(tmp_path / "tomo.am", AmiraLattice(vol, bbox, None))
    with pytest.raises(SystemExit, match="unknown length unit None; pass --angpix"):
        main(_run_args(tmp_path / "tomo.am"))
    assert main(_run_args(tmp_path / "tomo.am", "--angpix", "10")) == 0
    optics, _ = _read_star(tmp_path / "tomo_CorrelationLines.star")
    assert optics["rlnImagePixelSize"].tolist() == [10.0]


class _Stream:
    def __init__(self, tty):
        self.tty, self.text = tty, ""

    def isatty(self):
        return self.tty

    def write(self, text):
        self.text += text

    def flush(self):
        pass


def test_trace_reporter_prints_every_second_for_ten_seconds_then_every_ten():
    from cyltrace.cli import _trace_reporter

    now = [100.0]
    stream = _Stream(tty=False)
    report, finish = _trace_reporter(stream, clock=lambda: now[0])
    shown = []
    for t in (0.4, 1.0, 1.5, 2.1, 9.9, 10.5, 15.0, 20.4, 20.6, 30.5, 31.0):
        now[0] = 100.0 + t
        before = len(stream.text)
        report(7, 1000, 3)
        if len(stream.text) > before:
            shown.append(t)
    finish()
    # 1 s apart while under 10 s in; afterwards 10 s apart (10.5 is too soon
    # after the message at 9.9, 20.6 too soon after 20.4).
    assert shown == [1.0, 2.1, 9.9, 20.4, 30.5]
    assert stream.text.splitlines()[0] == (
        "Traced 3 lines so far (7 of 1,000 seed voxels checked, 1 s)"
    )
    assert "\r" not in stream.text  # plain lines when not a terminal


def test_trace_reporter_rewrites_in_place_on_a_terminal_and_clears():
    from cyltrace.cli import _trace_reporter

    now = [0.0]
    stream = _Stream(tty=True)
    report, finish = _trace_reporter(stream, clock=lambda: now[0])
    now[0] = 2.0
    report(5, 10, 1)
    assert stream.text.startswith("\r\x1b[K") and "\n" not in stream.text
    finish()
    assert stream.text.endswith("\r\x1b[K")
    quiet = _Stream(tty=True)
    _, finish = _trace_reporter(quiet, clock=lambda: 0.0)
    finish()
    assert quiet.text == ""  # nothing shown, nothing to clear
