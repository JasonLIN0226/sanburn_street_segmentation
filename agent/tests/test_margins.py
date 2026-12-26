"""Synthetic street mouths with known paper edges, printed banks, and counterexamples."""

import pytest
from PIL import Image, ImageDraw

from scripts.a03.margins import propose_margins
from streetops.contracts import Exclusion, Exit, Issue, Observation, Plan, Road, check_plan, tiles
from streetops.render import render


def opening(
    *, turn=0, shift=0, scale=1, reverse=False, long=False, frame=True, ink="both", flanks=0
):
    w, h = (1000 if long else 610), 500
    x = 490
    far = w - 26
    side = ("east", "south", "west", "north")[turn]

    def point(u, v):
        u, v = ((u, v), (h - v, u), (w - u, h - v), (v, w - u))[turn]
        return [u * scale, v * scale]

    size = w * scale, h * scale
    image = Image.new("RGB", size[::-1] if turn % 2 else size, "white")
    pen = ImageDraw.Draw(image)
    if frame:
        pen.line([point(far, 2), point(far, h - 2)], fill="black", width=4 * scale)
    for y in (200, 280):
        if ink == "single" and y == 280:
            continue
        pen.line([point(100, y), point(x, y)], fill="black", width=3 * scale)
    if ink == "fence":
        pen.line([point(x + 46, 191), point(x + 46, 286)], fill="black", width=1)
    if ink == "terminal":
        pen.line([point(x, 200), point(x, 280)], fill="black", width=2)
    pts = [point(100, 200), point(x, 200), point(x, 280), point(100, 280)]
    if reverse:
        pts.reverse()
    road = Road(
        id="lane",
        name="Test",
        polygon=pts[shift:] + pts[:shift],
        radius=4,
        evidence="two banks",
        continuation="check opening",
        fixed_edges=[(3 - shift) % 4, (1 - shift) % 4],
        exits=[],
        obstacles=[],
    )
    roads = [road]
    for i in range(flanks):
        y = (50, 390)[i]
        ribbon = road.model_copy(deep=True)
        ribbon.id = f"flank-{i}"
        ribbon.polygon = [point(80, y), point(far, y), point(far, y + 50), point(80, y + 50)]
        ribbon.exits = [
            Exit(id=f"end-{i}", side=side, endpoints=ribbon.polygon[1:3], evidence="edge")
        ]
        roads.append(ribbon)
    x0, y0 = point(x, 200)
    x1, y1 = point(x, 280)
    issue = Issue(
        id="end",
        evidence="Open margin",
        box=[min(x0, x1) - 20, min(y0, y1) - 20, max(x0, x1) + 20, max(y0, y1) + 20],
    )
    plan = Plan(roads=roads, aliases=[], dismissed=[], unresolved=[issue], exclusions=[])
    return image, plan, side


@pytest.mark.parametrize("turn", range(4))
@pytest.mark.parametrize("shift", range(4))
@pytest.mark.parametrize("scale,reverse", [(1, False), (2, True)])
def test_preserves_starts_and_marks_both_extensions_and_the_cap(turn, shift, scale, reverse):
    image, raw, side = opening(turn=turn, shift=shift, scale=scale, reverse=reverse)
    before = raw.model_dump()
    plan, count = propose_margins(image, raw)
    assert count == 1 and raw.model_dump() == before
    assert propose_margins(image, plan) == (plan, 0)
    road = plan.roads[0]
    assert len(road.polygon) == 6 and len(road.exits) == 1
    assert road.exits[0].side == side
    ends = road.exits[0].endpoints
    assert len(road.fixed_edges) == len(set(road.fixed_edges)) == 4
    for u, v in enumerate(raw.roads[0].polygon):
        assert (road.polygon.index(v) in road.fixed_edges) == (u in raw.roads[0].fixed_edges)
    assert all(road.polygon.index(p) in road.fixed_edges for p in ends)
    assert all(abs(v[turn % 2] - (584 if turn < 2 else 26) * scale) <= 6 for v in ends)
    assert len(plan.unresolved) == 1 and "Provisional" in plan.unresolved[0].evidence
    x, y, r, s = plan.unresolved[0].box
    assert all(x <= u < r and y <= v < s for u, v in ends)
    notes = [
        Observation(
            tile_id=t["id"], roads=["lane"], observation="A road", edge="Unclear", nonroad="Paper"
        )
        for t in tiles(*image.size)
    ]
    inv = check_plan(plan, notes, image.size)
    if turn == shift == 0 and scale == 1:
        mask, alerts, _ = render(image, inv)
        assert mask[240, 537] and not mask[240, 602]
        assert any(v["kind"] == "uncertain" and v["box"] == plan.unresolved[0].box for v in alerts)


@pytest.mark.parametrize("flanks", [0, 1, 2])
def test_distant_gaps_need_two_distinct_flanking_streets(flanks):
    im, plan, _ = opening(long=True, flanks=flanks)
    assert propose_margins(im, plan)[1] == int(flanks == 2)
    if flanks == 2:
        a, b = plan.roads[1:]
        a.exits.extend(b.exits)
        a.polygon.extend(b.polygon)
        plan.roads.pop()
        assert propose_margins(im, plan) == (plan, 0)


@pytest.mark.parametrize(
    "change", [dict(frame=False), dict(ink="single"), dict(ink="fence"), dict(ink="terminal")]
)
def test_no_completion_without_a_clear_margin_and_printed_evidence(change):
    im, p, _ = opening(**change)
    assert propose_margins(im, p) == (p, 0)


@pytest.mark.parametrize(
    "issue",
    [
        "no_box",
        "wrong_box",
        "exclusion",
        "other_road",
        "diverge",
        "explicit",
        "no_uncertainty",
        "held",
    ],
)
def test_no_overwrite_without_independent_evidence(issue):
    im, p, _ = opening()
    obstacle = Exclusion(polygon=[[513, 210], [544, 230], [515, 250]], radius=2, evidence="gap")
    if issue == "no_box":
        p.unresolved[0].box = None
    if issue == "wrong_box":
        p.unresolved[0].box = [200, 50, 430, 290]
    if issue == "exclusion":
        p.exclusions = [obstacle]
    if issue == "other_road":
        other = p.roads[0].model_copy(deep=True)
        other.id = "other"
        other.polygon = obstacle.polygon
        other.fixed_edges = []
        p.roads.append(other)
    if issue == "diverge":
        p.roads[0].polygon[0][1] = 30
    if issue == "explicit":
        p.roads[0].exits = [
            Exit(id="done", side="panel", endpoints=[[490, 200], [490, 280]], evidence="prior")
        ]
    if issue == "no_uncertainty":
        p.unresolved = []
    assert propose_margins(im, p, pending=0 if issue == "held" else None) == (p, 0)


def test_audit_can_reproduce_provisional_boxes_without_exposing_text_or_geometry(tmp_path):
    import json

    from scripts.audit_projections import inspect_projection

    image, plan, _ = opening()
    notes = [
        Observation(
            tile_id=t["id"], roads=["lane"], observation="A road", edge="Unclear", nonroad="Paper"
        )
        for t in tiles(*image.size)
    ]
    image.save(tmp_path / "source.png")
    path = tmp_path / "inventory.json"
    path.write_text(json.dumps(check_plan(plan, notes, image.size)))
    original = path.read_bytes()
    assert inspect_projection(tmp_path / "source.png", path)["plan_unchanged"]
    result = inspect_projection(tmp_path / "source.png", path, propose=True)
    assert result["provisional"] == len(result["proposal_boxes"]) == 1
    assert not result["plan_unchanged"] and result["held"] == 0
    assert "Test" not in json.dumps(result)
    assert path.read_bytes() == original


def test_protected_roads_cannot_have_a_held_or_repositioned_cap_extended_again():
    im, raw, _ = opening()
    assert propose_margins(im, raw)[1] == 1
    assert propose_margins(im, raw, protected=frozenset({raw.roads[0].id})) == (raw, 0)


@pytest.mark.parametrize("turn", range(4))
@pytest.mark.parametrize("long,flanks", [(True, 2), (False, 0)])
def test_live_margin_review_never_extends_the_mask(turn, long, flanks):
    from scripts.a03.agent import refine_draft

    image, raw, _ = opening(turn=turn, long=long, flanks=flanks)
    before = raw.model_dump()
    reviewed, aligned, held, flagged = refine_draft(image, raw, [])
    assert (aligned, held, flagged) == (0, 0, 1)
    assert raw.model_dump() == before
    assert reviewed.roads == raw.roads
    assert reviewed.unresolved[0].evidence == raw.unresolved[0].evidence
    assert reviewed.unresolved[0].box != raw.unresolved[0].box
    assert not reviewed.roads[0].exits
