import numpy as np
import pytest
import starfile

from cyltrace.io.star import lines_to_star_tables, write_lines_star
from cyltrace.trace import TracedLine


def _lines():
    a = TracedLine(
        points=np.array([[0.0, 0, 0], [3, 4, 0], [3, 4, 12]]),
        quality=np.array([0.5, 0.6, 0.7]),
        seed_index=1,
    )
    b = TracedLine(
        points=np.array([[10.5, 10, 10], [10.5, 10, 12]]),
        quality=np.array([0.9, 0.8]),
        seed_index=0,
    )
    return [a, b]


def test_tables_have_one_row_per_point_in_line_order():
    t = lines_to_star_tables(_lines(), pixel_size=2.0)
    assert t["optics"].to_dict("list") == {
        "rlnOpticsGroup": [1],
        "rlnImagePixelSize": [2.0],
    }
    p = t["particles"]
    assert list(p.columns) == [
        "rlnOpticsGroup",
        "rlnHelicalTubeID",
        "rlnCoordinateX",
        "rlnCoordinateY",
        "rlnCoordinateZ",
        "rlnHelicalTrackLengthAngst",
        "cylContinuationQuality",
    ]
    assert p["rlnHelicalTubeID"].tolist() == [1, 1, 1, 2, 2]
    assert p["rlnOpticsGroup"].tolist() == [1] * 5
    assert p["rlnCoordinateX"].tolist() == [0.0, 3, 3, 10.5, 10.5]  # sub-voxel kept
    # steps of 5 and 12 voxels at 2 A/voxel; each tube restarts at 0
    assert p["rlnHelicalTrackLengthAngst"].tolist() == [0.0, 10, 34, 0, 4]
    assert p["cylContinuationQuality"].tolist() == [0.5, 0.6, 0.7, 0.9, 0.8]


def test_round_trip_through_file(tmp_path):
    write_lines_star(tmp_path / "l.star", _lines(), 2.0)
    back = starfile.read(tmp_path / "l.star")
    assert set(back) == {"optics", "particles"}
    assert back["optics"]["rlnImagePixelSize"].iloc[0] == 2.0
    assert len(back["particles"]) == 5
    assert back["particles"]["rlnHelicalTubeID"].tolist() == [1, 1, 1, 2, 2]


def test_no_lines_writes_optics_and_empty_particles(tmp_path):
    write_lines_star(tmp_path / "l.star", [], 2.0)
    text = (tmp_path / "l.star").read_text()
    assert "data_optics" in text and "rlnImagePixelSize" in text
    assert "rlnHelicalTubeID" in text  # header kept, no rows
    t = lines_to_star_tables([], 2.0)["particles"]
    assert len(t) == 0 and "rlnCoordinateZ" in t.columns


def test_bad_pixel_size():
    with pytest.raises(ValueError, match="pixel_size"):
        lines_to_star_tables(_lines(), 0.0)
