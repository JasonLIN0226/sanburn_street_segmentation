"""Same-batch evidence preservation for the optional lower-token reader."""

import base64
import io
from copy import deepcopy
from itertools import product
from random import Random

import numpy as np
import pytest
from PIL import Image

from streetops.agent import VisionAgent, policy
from streetops.config import Settings
from streetops.contracts import tiles
from streetops.geometry_memory import SectionBatch, _survey_image, shared_windows
from streetops.provider import pixels
from streetops.sketch import TaggedSketch


def present(group, x, y):
    return any(a <= x < c and b <= y < d for a, b, c, d in (t["box"] for t in group))


def test_preserve_every_cell_in_each_independent_read():
    # Coverage is constant between consecutive edges. Exhaust that partition,
    # including the seams and single-pixel slivers, without allocating a raster.
    rng = Random(128)
    sizes = [(1, 1), (2303, 2299), (2305, 2305), (3200, 4000), (4417, 6337)]
    sizes += [(rng.randint(100, 8000), rng.randint(100, 8000)) for _ in range(70)]
    saved = 0
    for size in sizes:
        windows = tiles(*size)
        for i in range(0, len(windows), 4):
            old = windows[i : i + 4]
            before = deepcopy(old)
            new = shared_windows(old)
            assert old == before and len(new) == len(old)
            for t, u in zip(old, new, strict=True):
                assert t["id"] == u["id"] and t["sides"] == u["sides"]
                assert t["box"][:2] == u["box"][:2]
                for a in (0, 1):
                    cut = t["box"][a + 2] - u["box"][a + 2]
                    assert 0 <= cut <= 1152 and cut % 288 == 0
                    saved += cut
            xs, ys = [{p for t in old + new for p in t["box"][a::2]} for a in (0, 1)]
            for x, y in product(xs, ys):
                assert present(new, x, y) == present(old, x, y)
    assert saved > 0


def test_unchanged_sampling_and_jpeg_pixels_on_both_axes():
    source = Image.fromarray(
        np.random.default_rng(10).integers(0, 256, (2304, 2304, 3), dtype=np.uint8)
    )
    windows = tiles(3100, 3900)
    old = windows[0]
    assert shared_windows([old]) == [old]
    new = shared_windows(windows)[0]
    assert new["box"] == [0, 0, 1152, 2016]
    cropped = _survey_image(source, old, new)
    assert cropped.size == (800, 1400)
    baseline = source.copy()
    baseline.thumbnail((1600, 1600), Image.Resampling.LANCZOS)

    def decoded(im):
        encoded = pixels(im, {})[1]["image_url"].split(",", 1)[1]
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB"))

    assert np.array_equal(decoded(baseline)[:1400, :800], decoded(cropped))


def test_no_independent_trim_and_same_tool_contract(tmp_path):
    cfg = dict(memory="efficient_geometry", guard="bank_alignment", street_policy="evidence")
    Settings(tmp_path, **cfg)
    for bad in ({"trim_overlap": True}, {"compact": False}, {"guard": "off"}):
        with pytest.raises(ValueError):
            Settings(tmp_path, **(cfg | bad))
    image = Image.new("RGB", (1024, 900))
    with pytest.raises(ValueError):
        VisionAgent(image, None, None, None, trim_overlap=True, **cfg)
    agent = VisionAgent(image, None, None, None, **cfg)
    guide, declared, allowed, tools = agent.instructions("sections", ["record_source_batch"])
    assert guide.startswith(policy("sections", "evidence").rsplit("\n\n", 1)[0])
    assert declared == ["record_source_batch", "view_source_details", "submit_roads"]
    assert allowed == ["record_source_batch"] and tools["record_source_batch"][0] is SectionBatch
    assert tools["submit_roads"][0] is TaggedSketch
    assert "infer_from" not in guide and "fixed_from" not in guide


def test_compare_views_by_new_evidence_with_a_fixed_pixel_budget():
    from scripts.review_windows import plans

    def cue(x, y, score, check="cross_section", action="add"):
        return dict(action=action, at=[x, y], score=score, check=check)

    points = [
        cue(1550, 1800, 10, "open_question"),
        cue(2150, 1800, 9),
        cue(5400, 1700, 8),
        cue(5500, 3350, 7),
        cue(1400, 2900, 6, "protected_interior", "remove"),
    ]
    entry = dict(candidates=len(points), shortlist=points)
    original = deepcopy(entry)
    data = plans(entry, (7200, 5400))
    assert entry == original
    assert plans(dict(entry, shortlist=points[::-1]), (7200, 5400)) == data
    assert data["remove"]["original"] == data["remove"]["cluster"] == data["remove"]["ranked"]
    for key, expected in (("original", 2), ("ranked", 3), ("cluster", 4)):
        first, second = data["add"][key]
        assert first == data["add"]["original"][0]
        assert second[2] - second[0] == second[3] - second[1] == 2560
        assert (
            sum(
                any(left <= x < r and t <= y < b for left, t, r, b in (first, second))
                for x, y in (r["at"] for r in points if r["action"] == "add")
            )
            == expected
        )


def test_refuse_incomplete_retrieval_or_unusable_evidence():
    from scripts.review_windows import plans

    point = dict(action="remove", check="ink_overlap", score=1, at=[350, 480])
    for p in (
        dict(candidates=2, shortlist=[point]),
        dict(candidates=1, shortlist=[dict(point, score=float("nan"))]),
        dict(candidates=1, shortlist=[dict(point, at=[1100, 0])]),
    ):
        with pytest.raises(ValueError):
            plans(p, (1000, 2000))
    one = plans(dict(candidates=1, shortlist=[point]), (1000, 2000))
    assert all(not v for v in one["add"].values())
    assert all(v == [[0, 0, 1000, 1792]] for v in one["remove"].values())
