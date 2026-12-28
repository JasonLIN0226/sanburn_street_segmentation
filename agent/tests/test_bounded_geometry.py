"""The search budget, the vote and the physical change are distinct checks."""

import json
from copy import deepcopy
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from scripts.check_review_support import NEGATIVE, POSITIVE, dilution, scene
from streetops.agent import VisionAgent, policy
from streetops.config import Settings
from streetops.contracts import Plan, Road
from streetops.focus import STEP, _unexplained
from streetops.geometry_memory import Section
from streetops.ranked_review import (
    RankedGeometryMemory,
    _bounded,
    _broaden,
    _give_room,
    _map,
    _nominations,
    _presentations,
    _retains,
)
from streetops.render import _gray, render
from streetops.review_support import _check_paper, _longest, check_addition


def test_same_precursor_and_distinct_review_settings(tmp_path):
    options = dict(memory="bounded_geometry", guard="bank_alignment", street_policy="evidence")
    assert Settings(tmp_path, **options).compact
    assert Settings(tmp_path).memory == "sheet"
    assert policy("bounded_geometry", "evidence") == policy("bank_geometry", "evidence")
    with pytest.raises(ValueError, match="untrimmed"):
        Settings(tmp_path, **options, trim_overlap=True)
    with pytest.raises(ValueError, match="compact"):
        Settings(tmp_path, **options, compact=False)
    with pytest.raises(ValueError, match="full survey"):
        VisionAgent(None, None, None, None, **options, trim_overlap=True)


def test_a_wider_uncertainty_box_does_not_erase_a_real_pocket():
    counts = dilution()
    assert set(t[0] for t in counts.values()) == {0, 1}
    assert all(t[1] == 1 for t in counts.values())


@pytest.mark.parametrize("case", ["colored", "tiny", "remote", "empty", "no_box"])
def test_alternate_candidates_keep_distance_area_and_ink_checks(case):
    grid = np.zeros((650, 650), np.uint8)
    if case != "empty":
        grid[300:400, 100:300] = 1
    box = [130, 284, 260, 395]
    if case == "tiny":
        box[1] = 298
    if case == "remote":
        box = [0, 0, 90, 80]
    issue = SimpleNamespace(box=None if case == "no_box" else [v * STEP for v in box])
    spare = []
    paint = np.ones_like(grid) if case == "colored" else np.zeros_like(grid)
    assert not list(_unexplained(grid, paint, [issue], reserve=spare))
    assert not spare


def risk(x, y, score, kind="open_question"):
    action = "remove" if kind in {"ink_overlap", "protected_interior"} else "add"
    return dict(at=[x, y], action=action, score=score, check=kind)


def test_keep_risk_context_not_just_one_pixel():
    size = (5000, 4000)
    ranked = [risk(2200, 2000, 20, "ink_overlap"), risk(3080, 2000, 12, "protected_interior")]
    initial = _nominations(ranked, size)[:1]
    after = _give_room(initial, ranked, size, 120)
    assert initial[0]["box"][2] < 3201
    assert after[0]["box"][2] == 3201
    assert _retains(initial, after, ranked, 120)
    assert not _retains(after, initial, ranked, 120)
    assert not _retains(after, [], ranked, 120)
    assert not _retains(after, [dict(after[0], action="add")], ranked, 120)


def test_only_a_redundant_view_can_be_displaced():
    size = (8300, 6300)
    base = [
        risk(2300, 2400, 400),
        risk(3200, 2500, 300, "cross_section"),
        risk(6800, 5000, 600, "ink_overlap"),
    ]
    larger = [risk(6100, 1100, 3500)]
    selected = _nominations(base, size)
    changed = _bounded(selected, base, larger, size, 200)
    assert changed[0]["at"] == larger[0]["at"]
    assert _retains(selected, changed, base, 100)
    assert changed[2:] == selected[2:]
    base[0] = risk(1250, 2400, 400)
    fixed = _nominations(base, size)
    assert _bounded(fixed, base, larger, size, 200) == fixed
    assert not _bounded([], [], larger, size, 200)


def test_placement_fuzz_keeps_views_context_and_hints():
    rng = Random(490)
    for _ in range(120):
        size = (rng.randint(550, 8500), rng.randint(800, 9400))

        def sample(kind, size=size):
            return risk(*(rng.randrange(limit) for limit in size), rng.randrange(1, 10000), kind)

        choices = ("ink_overlap", "protected_interior", "cross_section", "open_question")
        baseline = [sample(rng.choice(choices)) for _ in range(rng.randint(0, 20))]
        extra = [sample("open_question") for _ in range(rng.randint(1, 4))]
        old = _broaden(_nominations(baseline, size), baseline, size)[0]
        saved = deepcopy(old)
        width = rng.randrange(8, 430)
        new = _bounded(old, baseline, extra, size, width)
        assert saved == old
        assert _presentations(old) == _presentations(new)
        assert _retains(old, new, baseline, (width + 1) // 2)
        for index, t in enumerate(new, 1):
            a, b, c, d = t["box"]
            x, y = t["at"]
            assert (
                t["target"] == index and 0 <= a <= x < c <= size[0] and 0 <= b <= y < d <= size[1]
            )


@pytest.mark.parametrize("kind", POSITIVE + NEGATIVE)
def test_known_scan_topologies(kind):
    for seed in (0, 1, 78):
        old, change, ink = scene(kind, seed)
        if kind in POSITIVE:
            _check_paper(old, change, ink, 10, [])
        else:
            with pytest.raises(ValueError):
                _check_paper(old, change, ink, 10, [])


def test_contiguous_run_measured_across_first_pixel():
    for seq, expected in [([0, 1, 1, 0], 2), ([1, 0, 1, 1], 3), ([1, 1, 1], 3), ([0, 0], 0)]:
        assert _longest(np.array(seq, bool)) == expected


def test_unrelated_component_cannot_borrow_a_frontage():
    valid = scene("street_gap", 60)
    wrong = scene("blank", 60)
    union = [np.hstack(pair) for pair in zip(valid, wrong, strict=True)]
    with pytest.raises(ValueError, match="frontage"):
        _check_paper(*union, 10, [])
    with pytest.raises(ValueError, match="material"):
        _check_paper(*(np.zeros((20, 20), np.uint8) for _ in range(3)), 10, [])


def rect(x, y, w, h):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def make_road(name, polygon, radius=0):
    return Road(
        id=name,
        name=name,
        polygon=polygon,
        radius=radius,
        evidence="ink",
        continuation="course",
        exits=[],
        obstacles=[],
        fixed_edges=[],
    )


def sample_plan():
    frame = Image.new("RGB", (1760, 1180), "ivory")
    draw = ImageDraw.Draw(frame)
    for y in (500, 700):
        draw.line([0, y, 1759, y], fill="black", width=5)
    roads = [make_road("west", rect(0, 500, 700, 200)), make_road("east", rect(948, 500, 811, 200))]
    plan = Plan(roads=roads, exclusions=[], unresolved=[], aliases=[], dismissed=[])
    preview = render(frame, plan.model_dump(), trace_banks=True)[0]
    return frame, plan, preview


def test_snap_cannot_overrun_protection_or_crop_or_reopen_cut():
    frame, first, preview = sample_plan()
    draft = first.model_copy(deep=True)
    draft.roads.append(make_road("gap", rect(680, 506, 290, 194), 10))
    gray = _gray(frame)
    item = dict(box=[0, 0, *frame.size])
    with pytest.raises(ValueError, match="protected"):
        check_addition(gray, preview, first, draft, item, [(822, 504)], [])
    with pytest.raises(ValueError, match="leaves the view"):
        check_addition(gray, preview, first, draft, dict(box=[0, 506, 1760, 1200]), [], [])
    cut = SimpleNamespace(exclusions=["prior"])
    with pytest.raises(ValueError, match="previous exclusion"):
        check_addition(gray, preview, cut, draft, item, [], [])


@pytest.mark.parametrize("wall", [True, False])
def test_full_geometry_vote_needs_paper_access(wall):
    frame, first, preview = sample_plan()
    if wall:
        draw = ImageDraw.Draw(frame)
        for x in (700, 948):
            draw.line([x, 480, x, 720], fill="black", width=6)
    events = {}
    requests = []

    def vote(step, guide, parts, tools, limit):
        assert step == "geometry_review.0" and "open mouth" in guide and limit == 4096
        assert [tool["name"] for tool in tools] == ["review_geometry"]
        head = json.loads(parts[0]["text"])
        assert len(head["targets"]) == 1 and head["targets"][0]["action"] == "add"
        assert "score" not in head and sum(t["type"] == "input_image" for t in parts) == 3
        requests.append(step)

        def point(xy):
            return _map(xy, [0, 0, *frame.size], native=False)

        patch = dict(
            target=1,
            name="recess",
            at=point([804, 563]),
            evidence="facing banks",
            polygon=[point(p) for p in rect(650, 500, 370, 200)],
        )
        return dict(
            name="review_geometry",
            arguments=dict(missing="gap", excess="none", add=[patch], remove=[], unresolved=[]),
        )

    memory = RankedGeometryMemory()
    memory.sections.append((Section(road_id="west", a=[812, 500], b=[812, 700]), 2))
    agent = VisionAgent(
        frame,
        SimpleNamespace(call=vote),
        lambda key, data: events.update({key: data}),
        lambda: None,
        memory="bounded_geometry",
        guard="bank_alignment",
        street_policy="evidence",
    )
    saved = preview.copy()
    answer = memory.review(agent, first, preview, lambda p: None)
    decision = events["geometry_review"]["patches"][0]
    assert decision["outcome"] == ("rejected" if wall else "accepted"), decision
    assert len(answer.roads) == (2 if wall else 3)
    assert len(first.roads) == 2 and np.array_equal(saved, preview)
    assert len(requests) == 1 and events["geometry_review"]["excess_checked"]
    assert bool(decision["support"]) is (not wall)
