"""Source continuity, genuine ends, and keeping inference separate from ink."""

import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from scripts.a03.agent import VisionAgent, policy, refine_draft
from scripts.a03.terminals import verify_terminals
from streetops.contracts import Observation, check_plan, load_inventory
from streetops.render import render
from streetops.sketch import Sketch


def marked(points, basis, exits=()):
    entries = []
    for i, pt in enumerate(points):
        tag = basis.get(i)
        entries.append(
            pt
            if tag is None
            else {"fixed_from": pt}
            if tag == "cap"
            else {"infer_from": pt, "via": tag}
        )
    road = dict(
        id="p",
        name="Street",
        evidence="Visible approach banks",
        continuation="Reaches the observed crossing",
        polygon=entries,
        obstacles=[],
        radius=6,
        exits=list(exits),
    )
    return Sketch.model_validate(
        dict(roads=[road], exclusions=[], aliases=[], dismissed=[], unresolved=[])
    )


def notes():
    return [
        Observation(
            tile_id="x0_y0",
            roads=["p"],
            observation="Visible at [40,100]",
            nonroad="Other",
            edge="Cut",
        )
    ]


def proposed(turn=0, reverse=False, shift=0, kind="ordinary"):
    frame = 560
    hi = 210
    raw = np.full((331, 601), 218, np.uint8)
    if kind == "dark":
        raw = np.clip(np.random.default_rng(12).normal(150, 4, raw.shape), 0, 255).astype(np.uint8)
    if kind == "fold":
        for y in range(len(raw)):
            raw[y, frame + int((y - 155) * 0.13) :] = 67
    elif kind not in ("missing", "cut"):
        raw[:, frame:] = 67
    raw[98:103, 60:428] = 25
    raw[208:213, 60:447] = 25
    if kind == "terminal":
        for y in range(100, 211):
            j = 427 + round((y - 100) * 19 / 110)
            raw[y, j : j + 2] = 31
    if kind == "fence":
        raw[100:211, 494:497] = 20
    if kind == "unrelated":
        raw[98:103, :440] = 218
    if kind == "cut":
        frame = 600
    x1 = frame - 7 if kind == "fold" else frame
    x2 = frame + 7 if kind == "fold" else frame
    if kind == "past":
        x1 = x2 = 598
    if kind == "splay":
        hi = 289
    base = [[60, 100], [427, 100], [x1, 100], [x2, hi], [446, 210], [60, 210]]

    def point(a, b):
        return [[a, b], [b, 600 - a], [600 - a, 330 - b], [330 - b, a]][turn]

    pts = [point(*q) for q in base]
    if reverse:
        pts.reverse()
    tags = {1: "frame", 2: "cap", 3: "frame", 5: "cap"}
    end = dict(
        id="out",
        evidence="Walls lead to paper",
        side=["east", "north", "west", "south"][turn],
        endpoints=pts[2:4],
    )
    model = marked(
        pts[shift:] + pts[:shift], {(i - shift) % 6: tag for i, tag in tags.items()}, [end]
    )
    return Image.fromarray(np.rot90(raw, turn)).convert("RGB"), model.to_plan()


@pytest.mark.parametrize("turn", range(4))
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("shift", [0, 1, 4, 5])
def test_only_proposed_extensions_cross_verified_paper(turn, reverse, shift):
    image, plan = proposed(turn, reverse, shift)
    before = check_plan(plan, notes(), image.size)
    revised, aligned, held, count = refine_draft(image, plan, notes())
    assert (aligned, held, count) == (0, 0, 0)
    assert before == check_plan(revised, notes(), image.size) == load_inventory(before, image.size)
    assert len(before["roads"][0]["inferred_edges"]) == 2
    assert verify_terminals(image, revised) == (plan, 0)
    assert check_plan(plan, notes(), image.size) == before
    mask, _, roads = render(image, before, trace_banks=True)
    assert np.rot90(mask, -turn)[150, 531]
    assert {v["via"] for v in roads[0]["inferences"]} == {"frame"}


@pytest.mark.parametrize("kind", ["dark", "fold"])
def test_dark_paper_or_slanted_frame_still_supports_a_link(kind):
    image, plan = proposed(kind=kind)
    assert refine_draft(image, plan, notes())[2] == 0


@pytest.mark.parametrize(
    "kind", ["missing", "terminal", "fence", "unrelated", "past", "splay", "cut"]
)
def test_a_declared_exit_cannot_override_a_veto(kind):
    image, plan = proposed(kind=kind)
    revised, _, held, _ = refine_draft(image, plan, notes())
    assert held == 1 and not revised.roads[0].exits
    inv = check_plan(revised, notes(), image.size)
    assert "inferred_edges" not in inv["roads"][0]
    assert len(inv["unresolved"]) == 1 and len(plan.roads[0].polygon) == 6
    mask, _, _ = render(image, inv)
    assert not mask[150, 520] and mask[150, 300]


@pytest.mark.parametrize("via", ["junction", "width"])
def test_inferred_width_does_not_collapse_to_a_taper(via):
    im = Image.new("RGB", (500, 760), "white")
    draw = ImageDraw.Draw(im)
    draw.line([100, 100, 100, 420], "black", width=3)
    draw.line([230, 100, 230, 500], "black", width=3)
    verts = [[100, 100], [100, 420], [100, 500], [230, 500], [230, 100]]
    model = marked(verts, {1: via, 2: "cap", 4: "cap"})
    # A duplicate start must keep the marker for the non-empty outgoing edge.
    model.roads[0].polygon.insert(1, [100, 420])
    plan = model.to_plan()
    agent = VisionAgent(im, None, lambda *_: None, lambda: None)
    agent.notes = notes()
    inv = agent.traced_inventory(plan)
    assert inv["roads"][0]["polygon"] == verts
    assert inv["roads"][0]["inferred_edges"] == [{"index": 1, "via": via}]
    assert load_inventory(inv, im.size) == inv
    assert render(im, inv)[0][480, 125]
    control = marked(verts, {1: "cap", 2: "cap", 4: "cap"}).to_plan()
    assert verify_terminals(im, control)[1] == 1


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        [{"index": True, "via": "width"}],
        [{"index": 0, "via": "junction"}],
        [{"index": 9, "via": "width"}],
        [{"index": 1, "via": "arbitrary"}],
        [{"index": 1, "via": "width"}] * 2,
    ],
)
def test_inventory_markers_validate_and_never_override_printed_edges(bad):
    image, plan = proposed()
    inv = check_plan(plan, notes(), image.size)
    inv["roads"][0]["inferred_edges"] = bad
    with pytest.raises(ValueError):
        load_inventory(inv, image.size)


def test_audit_markers_survive_offline_read_only_inspection(tmp_path):
    from scripts.audit_projections import inspect_projection

    im, plan = proposed()
    source = tmp_path / "scan.png"
    path = tmp_path / "inv.json"
    im.save(source)
    path.write_text(json.dumps(check_plan(plan, notes(), im.size)))
    assert inspect_projection(source, path, current=True)["plan_unchanged"]


def test_context_guidance_applies_in_each_mode():
    for route in ("compact", "plan", "grouped"):
        guide = policy(route)
        for term in (
            "ALWAYS outranks",
            "measured widths",
            "A break in ink",
            "far side",
            "pinch",
            "confirmed sheet exit",
            "FREE END",
        ):
            assert term in guide
    assert "infer_from" in policy("grouped")
    assert "infer_from" not in policy("plan")


def test_repeated_directed_fixed_span_cannot_copy_an_inference():
    ring = [[0, 0], [10, 0], [0, 10], [0, 0], [10, 0], [40, 10]]
    with pytest.raises(ValueError, match="distinct fixed start"):
        marked(ring, {0: "junction", 3: "cap"}).to_plan()
