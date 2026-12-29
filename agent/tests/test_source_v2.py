"""Source-only workflow. All images and tool responses are synthetic."""

import base64
import json
from io import BytesIO

import pytest
from PIL import Image

from streetops.agent import VisionAgent
from streetops.config import Settings
from streetops.provider import ProviderFailure
from streetops.source_v2 import TOOLS


def answer(name, **data):
    return {"name": name, "arguments": data}


def note(key):
    return dict(tile_id=key, roads=[], observation="Clear.", nonroad="Field.", edge="Open.")


class Reader:
    def __init__(self, *steps):
        self.steps = iter(steps)
        self.seen = []

    def call(self, step, instructions, content, tools, max_tokens, *, allowed):
        assert tuple(t["name"] for t in tools) == TOOLS
        views = []
        for before, part in zip(content[:-1], content[1:], strict=True):
            if part["type"] == "input_image":
                assert part["detail"] == "high"
                data = base64.b64decode(part["image_url"].split(",")[1])
                with Image.open(BytesIO(data)) as photo:
                    meta = json.loads(before["text"])
                    assert photo.format == "PNG"
                    assert list(photo.size) == meta["display_wh"]
                    assert max(photo.size) <= 1600
                    views.append(meta)
        self.seen.append((step, allowed, views))
        if allowed == ["record_source_batch"]:
            batch = [note(t["id"]) for t in views if "id" in t]
            return answer("record_source_batch", observations=batch[-(len(batch) % 4 or 4) :])
        return next(self.steps)


def make(reader, width=180, **kwargs):
    return VisionAgent(
        Image.new("RGB", (width, 120), "white"), reader, lambda *args: None, lambda: None, **kwargs
    )


def empty():
    return answer("submit_roads", roads=[], aliases=[], exclusions=[], dismissed=[], unresolved=[])


def inspect(box):
    return answer("view_source_details", regions=[dict(question="Boundary?", box=box)])


def test_complete_sheet_then_native_detail():
    box = [8641, 15, 10741, 111]
    r = Reader(inspect(box), empty())
    agent = make(r, width=10900)
    inv, mask, _, _, qa = agent.run("initial", "source_v2")
    assert qa is None and not mask.any() and len(inv["tiles"]) == 6
    assert [len(s[2]) for s in r.seen] == [5, 7, 7, 8]
    assert r.seen[0][2][0]["native_wh"] == [10900, 120]
    assert [
        {k: v for k, v in view.items() if k != "display_wh"} for view in r.seen[1][2][1:]
    ] == agent.tiles
    detail = r.seen[-1][2][-1]
    assert detail["box"] == box and detail["display_wh"][0] == 1600
    with pytest.raises(ValueError, match="fresh sheet"):
        agent.run("initial", "source_v2")


def test_duplicate_detail_rejected_then_repaired():
    crop = inspect([0, 0, 30, 60])
    r = Reader(crop, crop, empty())
    make(r).run("initial", "source_v2")
    assert [s[0] for s in r.seen] == ["sheet.0.0", "sheet.1.0", "sheet.2.0", "sheet.2.1"]
    assert len(r.seen[-1][2]) == 3


def test_outside_crop_cannot_be_padded():
    bad = inspect([10, -1, 77, 121])
    r = Reader(bad, bad)
    with pytest.raises(ProviderFailure, match="Two invalid"):
        make(r).run("initial", "source_v2")
    assert [len(s[2]) for s in r.seen] == [2, 2, 2]


def test_only_initial_untrimmed_unmodified(monkeypatch):
    monkeypatch.delenv("STREETOPS_SOURCE_FIRST", raising=False)
    assert not Settings.load().source_first
    monkeypatch.setenv("STREETOPS_SOURCE_FIRST", "1")
    assert Settings.load().source_first
    for mode, options in [
        ("max", {}),
        ("initial", dict(trim_overlap=True)),
        ("initial", dict(guard="geometry", street_policy="evidence")),
    ]:
        with pytest.raises(ValueError, match="standalone"):
            make(Reader(), **options).run(mode, "source_v2")
