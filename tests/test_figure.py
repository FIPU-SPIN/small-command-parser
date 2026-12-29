import numpy as np

from compare import TEACHER
from figure import draw, points
from quantize import formats
from sizes import MODELS
from test_sizes import MB, scored  # noqa: F401  (fixture)


def test_points_hold_every_file_from_large_to_small(scored):  # noqa: F811
    p = points(scored, "tune")
    assert list(p) == MODELS
    assert [x["format"] for x in p[TEACHER]] == ["16-bit", *formats(TEACHER)]
    assert [x["mb"] for x in p["0.8b-B"]] == list(MB["0.8b"])
    for x in p["2b-A"]:
        assert x["lo"] <= x["mean"] <= x["hi"] and len(x["tiers"]) == 4
        assert np.isclose(np.mean(x["tiers"]), x["mean"])  # tiers have the same number of commands


def test_draw_writes_an_image(scored, tmp_path):  # noqa: F811
    out = tmp_path / "f.png"
    draw(points(scored, "tune"), out)
    assert out.read_bytes()[:4] == b"\x89PNG"
