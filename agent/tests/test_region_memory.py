"""Procedural scans only. Exercise geometry without network calls or map labels."""

from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pytest
from PIL import Image, ImageDraw

from streetops.agent import VisionAgent
from streetops.config import Settings
from streetops.contracts import Observation, check_plan, tiles
from streetops.perception import Survey, Unsuitable, _barrier_cuts, survey
from streetops.ranked_review import RankedGeometryMemory
from streetops.region_memory import Change, RegionMemory, _change, _project, resolve, windows
from streetops.render import render

OPTIONS = dict(memory="region_geometry", guard="bank_alignment", street_policy="evidence")


def _grid(theta=0, marks=True, wider=0, side=2400):
    img = Image.new("RGB", (side, side), (225, 219, 204))
    draw = ImageDraw.Draw(img)
    expected = Image.new("L", img.size)
    truth = ImageDraw.Draw(expected)
    dark = (32, 29, 25)
    for i in range(1, 6):
        for j in range(1, 6):
            x, y = i * 300, j * 300
            x1 = x + 215
            y1 = y + 215
            if wider and i == 2 and j == 2:
                x1 -= wider
            box = x, y, x1, y1
            draw.rectangle(box, fill=(219, 155, 163), outline=dark, width=7)
            for k in range(1, 4):
                draw.line((x + k * 50, y, x + k * 50, y1), fill=dark, width=2)
    for i in range(1, 5):
        mid = i * 300 + 257
        truth.rectangle((345, mid - 42, 1660, mid + 42), fill=255)
        truth.rectangle((mid - 42, 345, mid + 42, 1660), fill=255)
        if marks:
            for j in range(325, 1700, 50):
                draw.line((mid, j, mid, j + 25), fill=dark, width=3)
                draw.line((j, mid, j + 25, mid), fill=dark, width=3)
    if wider:
        truth.rectangle((815 - wider, 600, 815, 815), fill=255)
    roi = Image.new("L", img.size)
    ImageDraw.Draw(roi).rectangle((375, 375, 1635, 1635), fill=255)
    return (
        img.rotate(theta, Image.Resampling.BICUBIC, fillcolor=(225, 219, 204)),
        np.asarray(expected.rotate(theta)) != 0,
        np.asarray(roi.rotate(theta)) != 0,
    )


@pytest.mark.parametrize("angle", [0, 15, 33, 45, 64, 86])
def test_rotated_network_islands_and_widening(angle):
    image, expected, roi = _grid(angle, wider=90)
    q = survey(image)
    regions = list(q.regions())
    assert not np.any(q.core & (q.ids > 0)) and not np.any((q.ids > 0) & q.paint)
    assert all(
        0 <= x < image.width and 0 <= y < image.height for x, y in (r["at"] for r in regions)
    )
    boxes = windows(q, regions)
    assert len(boxes) == len(set(boxes)) <= 11
    selection = _choice([r["id"] for r in regions])
    plan, _, checks, _ = resolve(q, regions, boxes, selection)
    assert checks["remove"] == [[image.width - 1, image.height - 1]]
    notes = [
        Observation(tile_id=d["id"], observation="test", edge="test", nonroad="ink", roads=[])
        for d in tiles(*image.size)
    ]
    mask = render(image, check_plan(plan, notes, image.size), trace_banks=True)[0] != 0
    assert (expected & ~mask & roi).sum() < 0.04 * (expected & roi).sum()
    assert not np.any(mask & roi & (cv.distanceTransform(np.uint8(~expected), cv.DIST_L2, 5) > 15))
    assert cv.connectedComponents(np.uint8(mask & roi), connectivity=4)[0] == 2


def _choice(ids):
    return dict(
        keep=ids,
        unsure=[],
        full_survey=False,
        changes=[],
        missing=[[0, 0]],
        excess=[[1000, 1000]],
        evidence="Printed banks and corners",
    )


def _scene():
    core = np.zeros((200, 200), np.uint8)
    core[90:110, 10:180] = 1
    ids = np.zeros_like(core)
    ids[110:170, 70:89] = 1
    paper = np.ones_like(core)
    paper[50] = 0
    return Survey(
        (400, 400), core, ids, paper, np.zeros_like(core), np.int32([[[100, 89], [100, 110]]]), 0.9
    )


def test_partition_cuts_only_through_pending_regions():
    wall = np.zeros((300, 300), np.uint8)
    wall[150, 60:190] = 1
    options = np.zeros_like(wall)
    options[80:210, 80:210] = 1
    options[wall > 0] = 0
    assert cv.connectedComponents(options)[0] == 2
    split = _barrier_cuts(wall, options, 300)
    assert (split <= options).all()
    assert cv.connectedComponents(split)[0] == 3


def test_local_view_round_trip_and_limits():
    assert _project([0, 0], (273, 136, 932, 992)) == [273, 136]
    assert _project([1000, 1000], (273, 136, 932, 992)) == [931, 991]
    with pytest.raises(ValueError, match="Outside"):
        _project([1001, 0], (0, 0, 1, 1))


@pytest.mark.parametrize(
    "update",
    [
        dict(keep=[-1]),
        dict(keep=[2]),
        dict(keep=[1, 1]),
        dict(unsure=[1]),
        dict(full_survey=True),
        dict(excess=[[0, 1001]]),
        dict(missing=[]),
    ],
)
def test_invalid_choice_fails_closed(update):
    q = _scene()
    with pytest.raises(ValueError):
        resolve(q, list(q.regions()), [(0, 0, 400, 400)], _choice([1]) | update)


def test_cut_cannot_sever_and_add_cannot_jump_a_wall():
    q = _scene()
    boxes = [(0, 0, 400, 400)]

    def patch(y0, y1, action):
        return Change(
            view=0,
            action=action,
            evidence="test",
            polygon=[[300, y0], [350, y0], [350, y1], [300, y1]],
        )

    before = q.mask([])
    with pytest.raises(ValueError, match="Cuts"):
        _change(q, before, boxes, patch(400, 600, "remove"))
    with pytest.raises(ValueError, match="Disconnected"):
        _change(q, before, boxes, patch(160, 230, "add"))
    added = _change(q, before, boxes, patch(170, 490, "add"))
    assert not added[:51].any() and added[70, 64]
    assert not np.shares_memory(added, q.core)
    assert not before[:90].any()


def test_one_bad_patch_cannot_invalidate_a_valid_region():
    q = _scene()
    args = _choice([1])
    args["changes"].append(
        dict(
            view=0,
            action="remove",
            polygon=[[300, 400], [350, 400], [350, 600], [300, 600]],
            evidence="crosses network",
        )
    )
    plan, _, _, outcomes = resolve(q, list(q.regions()), [(0, 0, 400, 400)], args)
    assert outcomes == ["Cuts stable street topology"] and plan.unresolved
    assert plan.roads


@pytest.mark.parametrize("color", ["black", "white"])
def test_no_street_evidence_takes_full_read_without_an_extra_model_call(color, monkeypatch):
    image = Image.new("RGB", (2070, 2120), color)
    log = []
    agent = VisionAgent(image, None, lambda k, *a: log.append(k), lambda: None, **OPTIONS)
    monkeypatch.setattr(RankedGeometryMemory, "trace", lambda self, agent: "complete")
    assert agent.compact() == "complete"
    assert type(agent.geometry) is RankedGeometryMemory
    assert "perception_fallback" in log and "observed" not in log


def test_opt_in_and_small_scan():
    with pytest.raises(Unsuitable):
        survey(Image.new("RGB", (500, 800)))
    assert Settings.load(**OPTIONS).compact
    with pytest.raises(ValueError):
        Settings.load(**OPTIONS, trim_overlap=True)
    with pytest.raises(ValueError):
        Settings.load(memory="region_geometry", guard="off")


def test_geometry_stays_local_and_bad_receipt_cannot_enter_memory(monkeypatch):
    import streetops.region_memory as rm

    events = []

    def ask(step, guide, content, tools, budget):
        assert step == "perception.0" and tools[0]["name"] == "resolve_regions"
        assert "polygon" not in content[0]["text"] and "candidate_ids" in content[0]["text"]
        return dict(name="resolve_regions", arguments=_choice([39]))

    agent = VisionAgent(
        Image.new("RGB", (400, 400)),
        SimpleNamespace(call=ask),
        lambda kind, *args: events.append(kind),
        lambda: None,
        **OPTIONS,
    )
    monkeypatch.setattr(rm, "survey", lambda *args: _scene())
    monkeypatch.setattr(RankedGeometryMemory, "trace", lambda self, agent: "complete")
    assert RegionMemory().trace(agent) == "complete"
    assert not agent.notes
    assert events == ["stage", "perception", "perception_fallback"]


def test_first_draft_is_bound_to_the_region_geometry(monkeypatch):
    import streetops.perception as perception
    import streetops.region_memory as rm
    from scripts.draft_gate import first_mask

    events = []
    calls = []

    def ask(step, guide, content, tools, budget):
        result = dict(name="resolve_regions", arguments=_choice([1]))
        if step == "geometry_review.0":
            result = dict(
                name="review_geometry",
                arguments=dict(missing="check", excess="check", add=[], remove=[], unresolved=[]),
            )
        calls.append(dict(result=result, step=step, state="done"))
        return result

    image = Image.new("RGB", (400, 400), "white")
    agent = VisionAgent(
        image,
        SimpleNamespace(call=ask),
        lambda kind, data, *args: events.append(dict(kind=kind, data=data)),
        lambda: None,
        **OPTIONS,
    )
    monkeypatch.setattr(rm, "survey", lambda *args: _scene())
    monkeypatch.setattr(perception, "survey", lambda *args: _scene())
    assert agent.compact()["roads"]
    mask = first_mask(calls, events, "region_geometry", image.size, source=image)
    assert mask[205, 180] and mask[245, 155]
    assert [c["step"] for c in calls] == ["perception.0", "geometry_review.0"]
    with pytest.raises(ValueError, match="original source"):
        first_mask(calls, events, "region_geometry", image.size)
    next(e["data"] for e in events if e["kind"] == "perception")["geometry"] = []
    with pytest.raises(ValueError, match="Changed local geometry"):
        first_mask(calls, events, "region_geometry", image.size, source=image)
