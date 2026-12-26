"""Exercise the grouped tool and the source-only checks without any real map."""

import pytest
from jsonschema import Draft202012Validator
from PIL import Image, ImageDraw
from pydantic import ValidationError

from scripts.a03.agent import policy
from scripts.a03.exits import review_extensions
from streetops.contracts import Issue, Observation, check_plan, function_tool, tiles
from streetops.render import render
from streetops.sketch import Sketch


def drawing(*, turn=0, shift=0, reverse=False, scale=1, margin=400, support=120, marks=""):
    start = 80 + support
    end = start + margin
    width, height = end + 24, 240
    side = ("east", "south", "west", "north")[turn]

    def transform(x, y):
        x, y = ((x, y), (height - y, x), (width - x, height - y), (y, width - x))[turn]
        return [x * scale, y * scale]

    size = (width * scale, height * scale)
    image = Image.new("RGB", size[::-1] if turn % 2 else size, "white")
    pen = ImageDraw.Draw(image)
    for y in (80, 160):
        if marks != "no-approach":
            pen.line([transform(80, y), transform(start, y)], "black", width=3)
        if marks == "ink" and y == 80:
            pen.line([transform(start, y), transform(end, y)], "black", width=3)
    if marks == "printed":
        pen.line([transform(start, 120), transform(end, 120)], "black", width=15 * scale)
    pts = [
        transform(80, 80),
        transform(start, 80),
        transform(end, 80),
        transform(end, 160),
        transform(start, 160),
        transform(80, 160),
    ]
    ring = list(reversed(pts)) if reverse else pts
    marked = [{"fixed_from": v} if 1 <= i <= 3 else v for i, v in enumerate(ring)]
    raw = dict(
        id="spur",
        name="Unverified road",
        evidence="Approach",
        continuation="Paper",
        polygon=marked[shift:] + marked[:shift],
        radius=4,
        obstacles=[],
        exits=[dict(id="tip", side=side, evidence="Margin", endpoints=pts[2:4])],
    )
    sketch = Sketch.model_validate(
        dict(roads=[raw], exclusions=[], unresolved=[], aliases=[], dismissed=[])
    )
    return image, sketch


@pytest.mark.parametrize("turn", range(4))
@pytest.mark.parametrize("shift", range(6))
@pytest.mark.parametrize("reverse,scale", [(False, 1), (True, 2)])
def test_hold_long_unprinted_exit_and_keep_a_reviewable_simple_polygon(turn, shift, reverse, scale):
    image, sketch = drawing(turn=turn, shift=shift, reverse=reverse, scale=scale)
    raw = sketch.to_plan()
    before = raw.model_dump()
    plan, n = review_extensions(image, raw)
    assert raw.model_dump() == before
    assert n == 1
    assert review_extensions(image, plan) == (plan, 0)
    road = plan.roads[0]
    assert len(road.polygon) == 4 and len(road.fixed_edges) == 1 and not road.exits
    i = road.fixed_edges[0]
    a, b = road.polygon[i], road.polygon[(i + 1) % 4]
    assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == 80 * scale
    notes = [
        Observation(
            tile_id=t["id"], roads=["spur"], observation="Road", nonroad="Paper", edge="Exit"
        )
        for t in tiles(*image.size)
    ]
    inv = check_plan(plan, notes, image.size)
    assert len(inv["unresolved"]) == 1
    issue = inv["unresolved"][0]
    assert "Proposed endpoints" in issue["evidence"]
    x, y, r, s = issue["box"]
    for u, v in raw.roads[0].exits[0].endpoints:
        assert x <= u < r and y <= v < s
    if not turn and not reverse and not shift:
        mask, flags, _ = render(image, inv)
        assert mask[120, 120] and not mask[120, 440]
        assert any(f["box"] == issue["box"] and f["kind"] == "uncertain" for f in flags)


@pytest.mark.parametrize(
    "changes",
    [
        dict(margin=230),
        dict(support=220),
        dict(marks="ink"),
        dict(marks="printed"),
        dict(marks="no-approach"),
    ],
)
def test_supported_short_or_ambiguous_projections_keep_the_proposal(changes):
    image, sketch = drawing(**changes)
    plan = sketch.to_plan()
    assert review_extensions(image, plan) == (plan, 0)


@pytest.mark.parametrize(
    "case",
    [
        "null",
        "panel",
        "other_side",
        "inside",
        "unknown",
        "not_fixed",
        "no_tip",
        "multi",
        "shared",
        "cut",
        "full",
    ],
)
def test_only_consider_an_isolated_identified_cap(case):
    im, s = drawing()
    p = s.to_plan()
    road = p.roads[0]
    tip = road.exits[0]
    if case == "null":
        tip.endpoints = None
    if case == "panel":
        tip.side = "panel"
    if case == "other_side":
        tip.side = "west"
    if case == "inside":
        im = Image.new("RGB", (1500, 240), "white")
    if case == "unknown":
        tip.endpoints[0] = [614, 99]
    if case == "not_fixed":
        road.fixed_edges.remove(1)
    if case == "no_tip":
        road.fixed_edges.append(4)
    if case == "multi":
        road.polygon.insert(3, [612, 118])
    if case == "shared":
        road.exits.append(tip.model_copy(update={"id": "second"}))
    if case == "cut":
        road.polygon.insert(6, [310, 125])
    if case == "full":
        p.unresolved = [Issue(id=f"x{i}", box=None, evidence="Review") for i in range(200)]
    assert review_extensions(im, p) == (p, 0)


def test_fixed_markers_survive_an_insert_and_a_closing_segment():
    _, s = drawing(shift=2)
    road = s.roads[0]
    assert s.to_plan().roads[0].fixed_edges == [0, 1, 5]
    road.polygon.insert(4, [95, 80])
    assert s.to_plan().roads[0].fixed_edges == [0, 1, 6]
    assert "fixed_edges" not in s.model_dump_json()
    assert "fixed_from" in policy("grouped") and "fixed_from" not in policy("compact")
    schema = function_tool("submit_roads", Sketch, "Draw")["parameters"]
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(s.model_dump())
    assert all(model["additionalProperties"] is False for model in schema["$defs"].values())


@pytest.mark.parametrize(
    "bad", [[42, 71, 0], [True, 2], {"fixed_from": [8]}, {"fixed_from": [1, 2], "edge": 5}]
)
def test_malformed_starts_and_extraneous_indices_fail_closed(bad):
    _, s = drawing()
    obj = s.model_dump()
    obj["roads"][0]["polygon"][1] = bad
    with pytest.raises(ValidationError):
        Sketch.model_validate(obj)
    obj = s.model_dump()
    obj["roads"][0]["fixed_edges"] = [94]
    with pytest.raises(ValidationError):
        Sketch.model_validate(obj)


def test_offline_check_does_not_change_an_archived_draft(tmp_path):
    import json

    from scripts.audit_projections import inspect_projection

    image, sketch = drawing()
    notes = [
        Observation(
            tile_id=t["id"], roads=["spur"], observation="A road", edge="An exit", nonroad="Paper"
        )
        for t in tiles(*image.size)
    ]
    inventory = check_plan(sketch.to_plan(), notes, image.size)
    scan = tmp_path / "source.png"
    image.save(scan)
    proposal = tmp_path / "inventory.json"
    proposal.write_text(json.dumps(inventory))
    before = [f.read_bytes() for f in (scan, proposal)]
    metrics = inspect_projection(scan, proposal)
    assert metrics["held"] == metrics["issues_added"] == len(metrics["review_boxes"]) == 1
    assert metrics["markers_round_trip"] and not metrics["plan_unchanged"]
    assert before == [f.read_bytes() for f in (scan, proposal)]


def _directed(vertices, fixed):
    return [
        (a, b, i in fixed)
        for i, a in enumerate(vertices)
        if a != (b := vertices[(i + 1) % len(vertices)])
    ]


@pytest.mark.parametrize("marked_before", [True, False])
@pytest.mark.parametrize("marked_after", [True, False])
@pytest.mark.parametrize("shift", range(6))
def test_normalize_cyclic_repeats_without_changing_any_real_edge(
    shift, marked_before, marked_after
):
    _, s = drawing()
    raw = s.model_dump()
    a, b, c, d = [0, 0], [500, 0], [500, 500], [0, 500]
    points = [a, b, b, b, c, d]
    flags = [True, marked_before, not marked_before, marked_after, False, True]
    points = points[shift:] + points[:shift]
    flags = flags[shift:] + flags[:shift]
    fixed = {i for i, v in enumerate(flags) if v}
    raw["roads"][0]["polygon"] = [
        {"fixed_from": v} if i in fixed else v for i, v in enumerate(points)
    ]
    raw["exclusions"] = [dict(polygon=[a, b, b, c, d, a], radius=1, evidence="A yard")]
    parsed = Sketch.model_validate(raw)
    plan = parsed.to_plan()
    assert parsed.model_dump() == raw
    road = plan.roads[0]
    assert len(road.polygon) == 4 and plan.exclusions[0].polygon == [a, b, c, d]
    assert _directed(points, fixed) == _directed(road.polygon, road.fixed_edges)


def test_zero_edge_normalization_keeps_revisited_corners_and_rejects_collapsed_roads():
    image, s = drawing()
    a, b, c, d = [0, 0], [130, 80], [240, 50], [310, 230]
    s.roads[0].polygon = [a, b, c, b, d]
    assert s.to_plan().roads[0].polygon == [a, b, c, b, d]
    notes = [
        Observation(
            tile_id=t["id"], roads=["spur"], observation="Evidence", edge="One tip", nonroad="Paper"
        )
        for t in tiles(*image.size)
    ]
    for polygon in ([a, a, a], [a, b, b, a], [a, a, b, b]):
        s.roads[0].polygon = polygon
        with pytest.raises(ValueError, match="Fewer than three"):
            check_plan(s.to_plan(), notes, image.size)


@pytest.mark.parametrize("turn", range(4))
@pytest.mark.parametrize("shift", range(6))
def test_isolated_unsupported_projection_uses_both_printed_approaches(turn, shift):
    image, sketch = drawing(margin=230, turn=turn, shift=shift)
    raw = sketch.to_plan()
    before = raw.model_dump()
    assert review_extensions(image, raw) == (raw, 0)
    revised, n = review_extensions(image, raw, check_isolated=True)
    assert raw.model_dump() == before
    assert n == 1 and not revised.roads[0].exits
    assert "Isolated side: True" in revised.unresolved[0].evidence
    assert "Proposed endpoints" in revised.unresolved[0].evidence
    assert review_extensions(image, revised, check_isolated=True) == (revised, 0)


@pytest.mark.parametrize(
    "settings",
    [
        dict(margin=180),
        dict(margin=150),
        dict(margin=230, marks="ink"),
        dict(margin=230, marks="printed"),
        dict(margin=230, marks="no-approach"),
    ],
)
def test_isolated_hold_still_needs_blank_paper_and_two_short_banks(settings):
    im, s = drawing(**settings)
    p = s.to_plan()
    assert review_extensions(im, p, check_isolated=True) == (p, 0)


@pytest.mark.parametrize("reverse", [False, True])
def test_second_road_on_same_side_prevents_weak_hold_in_either_order(reverse):
    im, sketch = drawing(margin=230)
    plan = sketch.to_plan()
    independent = plan.roads[0].model_copy(deep=True)
    independent.id = "second"
    independent.polygon = [[x, y - 65] for x, y in independent.polygon]
    independent.exits[0].endpoints = independent.polygon[2:4]
    plan.roads.insert(int(reverse), independent)
    assert review_extensions(im, plan, check_isolated=True) == (plan, 0)


@pytest.mark.parametrize("turn", range(4))
@pytest.mark.parametrize("reverse", [False, True])
def test_live_check_stops_at_tips_even_after_a_long_straight_approach(turn, reverse):
    from scripts.a03.agent import refine_draft

    im, sketch = drawing(turn=turn, reverse=reverse, support=470, margin=120)
    plan = sketch.to_plan()
    # Reproduce the earlier length heuristic for the audit only.
    assert review_extensions(im, plan, check_isolated=True) == (plan, 0)
    revised, aligned, held, proposals = refine_draft(im, plan, [])
    assert (aligned, held, proposals) == (0, 1, 0)
    assert "last printed" in revised.unresolved[0].evidence
    assert not revised.roads[0].exits
    assert len(revised.roads[0].polygon) == 4
    assert review_extensions(im, revised, evidence_first=True) == (revised, 0)


@pytest.mark.parametrize(
    "marks,margin", [("ink", 90), ("no-approach", 250), ("printed", 130), ("", 12)]
)
def test_live_check_keeps_nonblank_or_indeterminate_segments(marks, margin):
    im, sketch = drawing(marks=marks, margin=margin)
    plan = sketch.to_plan()
    assert review_extensions(im, plan, evidence_first=True) == (plan, 0)
