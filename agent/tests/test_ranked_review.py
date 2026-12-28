"""Cost, retrieval and independent geometric checks on synthetic, unlabeled inputs."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from streetops.config import Settings
from streetops.contracts import Plan, Road
from streetops.geometry_memory import Section
from streetops.provider import ProviderFailure
from streetops.ranked_review import (
    LocatedPatch,
    RankedGeometryMemory,
    _display,
    _locate,
    _map,
    _rank,
    _select,
    _verify_delta,
)
from streetops.render import render
from streetops.store import Limit


def test_rank_by_area_and_source_diversity_not_lexicographic_priority():
    paint = np.zeros((640, 800), np.uint8)
    paint[260:340, 160:200] = 1
    risks = [
        ((4, 560), "add", [2200, 400], "cross_section"),
        ((4, 390), "add", [2400, 440], "cross_section"),
        ((1, 270000), "add", [990, 950], "open_question"),
        ((1, 230000), "add", [1900, 1750], "open_question"),
        ((1, 300000), "add", [3, 700], "open_question"),
        ((3, 5000), "remove", [2350, 1800], "ink_overlap"),
        ((4, 1), "remove", [720, 1110], "protected_interior"),
        ((4, 1), "remove", [1200, 1650], "protected_interior"),
    ]

    def choices(r, d):
        return [v["at"] for v in _select(list(_rank(r, (3200, 2560), 180, paint)), d)]

    assert choices(risks, "add") == [[990, 950], [2200, 400]]
    assert choices(risks[::-1], "add") == choices(risks, "add")
    assert choices(risks, "remove") == [[2350, 1800], [720, 1110]]
    assert choices(risks[:2], "add") == [[2200, 400]]
    assert choices(risks[:2], "remove") == []
    assert choices(risks[2:4], "add") == [[990, 950], [1900, 1750]]


def test_offset_crop_round_trip_including_last_pixel():
    box = [310, 471, 1819, 2302]
    w, h = _display(box)
    assert _map([0, 0], box, native=True) == box[:2]
    assert _map([w - 1, h - 1], box, native=True) == [1818, 2301]
    for point in [[876, 501], [997, 1640], [311, 2300]]:
        local = _map(point, box, native=False)
        assert (
            max(abs(a - b) for a, b in zip(point, _map(local, box, native=True), strict=True)) <= 1
        )
    for invalid in ([w, 0], [-1, 0], [0, h], [0, -1]):
        with pytest.raises(ValueError, match="local view"):
            _map(invalid, box, native=True)
    patch = LocatedPatch(
        target=2, name="A", evidence="ink", at=[300, 300], polygon=rect(100, 100, 111, 110)
    )
    with pytest.raises(ValueError, match="outside proposed"):
        _locate(patch, dict(box=box), 1)


def rect(x, y, a, b):
    return [[x, y], [a, y], [a, b], [x, b]]


def test_guard_rechecks_rendered_difference_and_deep_paint():
    target = dict(action="add", at=[200, 200], box=[40, 40, 400, 400])
    old = np.zeros((120, 120), np.uint8)
    new = old.copy()
    new[21:87, 18:89] = 1
    tint = old.copy()
    _verify_delta(target, old, new, old, tint)
    with pytest.raises(ValueError, match="visible change"):
        _verify_delta(target, old, new, new * 255, tint)
    tint[30:42, 30:42] = 1
    assert tint.sum() < 0.04 * new.sum()
    with pytest.raises(ValueError, match="Deep colored"):
        _verify_delta(target, old, new, old, tint)
    new[2, 20] = 1
    with pytest.raises(ValueError, match="escapes"):
        _verify_delta(target, old, new, old, tint)


def trial(case):
    size = (2000, 1300)
    source = Image.new("RGB", size, "ivory")
    draw = ImageDraw.Draw(source)
    draw.rectangle([0, 560, 1999, 800], outline="black", width=3)
    draw.rectangle([1430, 490, 1600, 650], fill="coral", outline="black", width=3)
    draw.rectangle([350, 240, 510, 610], outline="black", width=3)
    draw.rectangle([745, 245, 890, 596], outline="black", width=3)
    road = Road(
        id="through",
        name="Road",
        polygon=rect(0, 560, 1999, 800),
        obstacles=[],
        exits=[],
        evidence="banks",
        continuation="to edge",
        radius=0,
        fixed_edges=[],
    )
    plan = Plan(roads=[road], exclusions=[], aliases=[], dismissed=[], unresolved=[])
    preview = render(
        source, {"roads": [road.model_dump()], "exclusions": [], "unresolved": []}, trace_banks=True
    )[0]
    events = {}
    memory = RankedGeometryMemory()
    memory.sections = [(Section(road_id="gap", a=[90, 300], b=[210, 300]), 2)]
    memory.protected.add((1500, 635))
    if case == "protected":
        memory.protected.add((410, 380))

    def call(step, guide, content, tools, cap):
        assert step == "geometry_review.0" and cap <= 4096
        assert [tool["name"] for tool in tools] == ["review_geometry"]
        assert "sheet.0" not in guide
        assert sum(c["type"] == "input_image" for c in content) == 5
        targets = json.loads(content[0]["text"])["targets"]
        assert [r["action"] for r in targets] == ["add", "remove"]
        assert all("box" not in r and "score" not in r for r in targets)
        if case == "budget":
            raise Limit
        if case == "unsettled":
            raise ProviderFailure
        if case == "bad_tool":
            return {"name": "inspect_discrepancy"}

        def patch(t, at, ring):
            box = [0, 0, 2000, 1300] if t == 1 else [208, 0, 2000, 1300]

            def local(p):
                return _map(p, box, native=False)

            return dict(
                target=t,
                name="Change",
                evidence="Two printed banks",
                at=local(at),
                polygon=[local(p) for p in ring],
            )

        a = patch(1, [440, 410], rect(350, 240, 510, 610))
        b = patch(1, [820, 353], rect(745, 245, 890, 596))
        deletion = patch(2, [1520, 610], rect(1430, 540, 1600, 650))
        if case == "escape":
            a["at"][0] = 1200
        if case == "disconnect":
            a = patch(1, [430, 315], rect(350, 240, 510, 400))
        if case == "bad_target":
            a["target"] = 4
        if case == "reverse":
            deletion["target"] = 1
        if case == "sever":
            deletion = patch(2, [1500, 605], rect(1430, 490, 1600, 838))
        if case == "readonly":
            return dict(
                name="review_geometry",
                arguments=dict(missing="OK", excess="Look", add=[], remove=[], unresolved=[2]),
            )
        return dict(
            name="review_geometry",
            arguments=dict(
                missing="Two gaps",
                excess="Walled block",
                add=[a, b, b] if case == "third" else [a, b],
                remove=[deletion],
                unresolved=[4] if case == "unknown" else [],
            ),
        )

    agent = SimpleNamespace(
        source=source,
        log=lambda k, v: events.update({k: v}),
        check=lambda: None,
        guard_alerts=[],
        gateway=SimpleNamespace(call=call),
    )
    revised = memory.review(agent, plan, preview, lambda p: None)
    assert len(plan.roads) == 1 and not plan.exclusions
    current = render(
        source,
        {
            "roads": [r.model_dump() for r in revised.roads],
            "exclusions": [e.model_dump() for e in revised.exclusions],
            "unresolved": [],
        },
        trace_banks=True,
    )[0]
    return events, current, preview, agent.guard_alerts


def test_relocate_split_gap_and_remove_in_one_call():
    events, mask, preview, _ = trial("ok")
    outcome = events["geometry_review"]
    assert all(s["outcome"] == "accepted" for s in outcome["patches"])
    assert outcome["patches"][0]["distance"] > 120
    assert mask[350, 410] and mask[355, 820] and not mask[610, 1520] and mask[747, 1520]
    assert not preview[350, 410] and preview[610, 1520]


@pytest.mark.parametrize("case", ["escape", "disconnect", "protected", "third", "sever"])
def test_unsafe_proposal_does_not_cancel_valid_sibling(case):
    events, mask, _, _ = trial(case)
    patches = events["geometry_review"]["patches"]
    assert patches[1]["outcome"] == "accepted" and mask[355, 820]
    assert [t["slot"] for t in patches if t["outcome"] == "rejected"] == [
        3 if case in {"third", "sever"} else 1
    ]


@pytest.mark.parametrize(
    "case", ["budget", "bad_tool", "bad_target", "unknown", "reverse", "readonly"]
)
def test_preserve_exact_draft_and_report_skips(case):
    events, mask, preview, alerts = trial(case)
    assert np.array_equal(preview, mask)
    assert ("degraded" in events) == (case != "readonly")
    assert bool(alerts) == (case == "readonly")


def test_no_automatic_retry_for_unknown_charge(tmp_path):
    with pytest.raises(ProviderFailure):
        trial("unsettled")
    with pytest.raises(ValueError):
        Settings(tmp_path, memory="ranked_geometry")
