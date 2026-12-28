"""Unlabelled geometry, native view reuse and fixed-budget retrieval invariants."""

import json
import math
from copy import deepcopy
from random import Random

import numpy as np
import pytest
from PIL import Image, ImageDraw

from streetops.agent import VisionAgent, policy
from streetops.bank_pairs import bank_evidence, measure_pair, plan_advice
from streetops.config import Settings
from streetops.continuation import Parent
from streetops.contracts import Details, prior_detail
from streetops.geometry_memory import GeometryMemory, Section, SectionBatch
from streetops.provider import text
from streetops.ranked_review import _broaden, _select
from streetops.sketch import TaggedSketch


def scene(angle=0, pen=5, error=4, case="plain"):
    canvas = Image.new("RGB", (640, 640), (232, 221, 208))
    draw = ImageDraw.Draw(canvas)
    theta = math.radians(angle)
    normal = np.array([math.cos(theta), math.sin(theta)])
    axis = np.array([-normal[1], normal[0]])

    def pt(x, y=0):
        return tuple(np.rint(320 + normal * x + axis * y).astype(int).tolist())

    def line(x, lo=-180, hi=180, delta=0):
        draw.line((pt(x, lo), pt(x + delta, hi)), fill="black", width=pen)

    if case == "tint":
        draw.polygon([pt(-86, -135), pt(-86, 135), pt(86, 135), pt(86, -135)], fill="salmon")
    if case == "competing":
        line(-74)
    if case == "rail":
        line(0)
    if case == "broken":
        line(-90, -180, -26)
        line(-90, 26)
    elif case == "dash":
        for i in range(-180, 160, 23):
            line(-90, i, i + 13)
    elif case != "single":
        line(-90)
    line(90)
    obs = Section(road_id="test", a=list(pt(-90 + error)), b=list(pt(90 - error)))
    return canvas, obs, normal


@pytest.mark.parametrize("angle", [0, 17, 45, 78, 90, 121, 160])
@pytest.mark.parametrize("pen", [3, 9])
def test_solid_stroke_midpoint_is_not_a_competing_edge(angle, pen):
    image, s, n = scene(angle, pen)
    pair = measure_pair(image, s)
    assert pair and pair == measure_pair(image, Section(road_id="rev", a=s.b, b=s.a))
    for line in pair:
        distance = (np.asarray(line) - 320) @ n
        assert max(abs(abs(distance) - 90)) <= 2.2
        assert distance.prod() > 0 and math.dist(*line) >= 150


@pytest.mark.parametrize("case", ["single", "competing", "rail", "dash", "broken", "tint"])
def test_ambiguous_pair_never_enters_plan(case):
    im, s, _ = scene(case=case, error=1)
    assert measure_pair(im, s) is None
    record = bank_evidence(im, [(s, 2)], lambda: None)
    assert not record["runs"] and "native_ink" not in plan_advice(record)


def test_clipping_dedup_and_nonbinding_advice():
    im, s, _ = scene()
    dup = Section(road_id=s.road_id, a=s.b, b=s.a)
    invalid = Section(road_id="edge", a=[7, 1], b=[70, 1])
    assert measure_pair(im, invalid) is None
    record = bank_evidence(im, [(s, 2), (dup, 2), (invalid, 0)], lambda: None)
    assert record["tested"] == 2 and record["paired"] == 1 and len(record["runs"]) == 1
    assert plan_advice(record)["native_ink"] == record["runs"]


def test_all_survey_pixels_original_instructions_and_compressed_geometry(tmp_path):
    opts = dict(memory="bank_geometry", street_policy="evidence", guard="bank_alignment")
    Settings(tmp_path, **opts)
    for bad in (dict(trim_overlap=True), dict(compact=False), dict(guard="off")):
        with pytest.raises(ValueError):
            Settings(tmp_path, **(opts | bad))
    im, _, _ = scene()
    with pytest.raises(ValueError):
        VisionAgent(im, None, None, None, **opts, trim_overlap=True)
    agent = VisionAgent(im, None, None, None, **opts)
    guide, _, _, tools = agent.instructions("sections", ["record_source_batch"])
    assert guide.startswith(policy("sections", "evidence").rsplit("\n\n", 1)[0])
    assert (
        tools["record_source_batch"][0] is SectionBatch and tools["submit_roads"][0] is TaggedSketch
    )
    assert "efficient_geometry" not in guide and "OUTGOING" in guide


def select(points, size):
    items = []
    for action in ("add", "remove"):
        for r in _select(points, action):
            GeometryMemory.nominate(items, size, action, r["at"], r["check"])
            items[-1]["score"] = r["score"]
    return items


def test_alternative_changes_hint_and_box_together_without_mixing_permissions():
    rows = [
        dict(at=[x, 1800], score=20 - i, action=a, check="cross_section")
        for i, (x, a) in enumerate(
            [(1500, "add"), (2100, "add"), (4650, "add"), (5400, "remove"), (7040, "remove")]
        )
    ]
    size = (7800, 5800)
    old = select(rows, size)
    new, report = _broaden(old, rows, size)
    assert old[0] == new[0] and old[2:] == new[2:]
    assert new[1]["at"] == [4650, 1800] and new[1]["target"] == 2
    assert new[1]["box"] == [3370, 520, 5930, 3080]
    assert report[0]["before"] == 2 and report[0]["after"] == 3
    assert old == select(rows, size)


def test_no_lost_risk_or_extra_panel_under_permutation_and_clipping():
    rng = Random(217)
    for _ in range(180):
        size = rng.randint(160, 9000), rng.randint(160, 9000)
        rows = [
            dict(
                action=rng.choice(["add", "remove"]),
                at=[rng.randrange(d) for d in size],
                check=rng.choice(["ink_overlap", "open_question", "cross_section"]),
                score=rng.randrange(9),
            )
            for _ in range(rng.randrange(31))
        ]
        old = select(rows, size)
        new, stats = _broaden(old, rows, size)
        assert _broaden(old, rows[::-1], size) == (new, stats)

        def shapes(group):
            return sorted((x - a, y - b) for a, b, x, y in {tuple(t["box"]) for t in group})

        assert shapes(old) == shapes(new)
        for action in ("add", "remove"):

            def covered(group, action=action, rows=rows):
                pixels = [r["box"] for r in group if r["action"] == action]
                return {
                    i
                    for i, r in enumerate(rows)
                    if r["action"] == action
                    for x, y in [r["at"]]
                    if any(a <= x < u and b <= y < v for a, b, u, v in pixels)
                }

            assert covered(old) <= covered(new)
        for source, target in zip(old, new, strict=True):
            assert (source["target"], source["action"]) == (target["target"], target["action"])
            a, b, c, d = target["box"]
            x, y = target["at"]
            assert a <= x < c and b <= y < d


def test_reuse_requires_a_single_parent_and_prior_native_pixels():
    assert prior_detail([20, 10, 160, 90], [(0, 0, 100, 100), (100, 0, 200, 100)]) is None
    assert prior_detail([20, 10, 90, 90], [(0, 0, 160, 120), (0, 0, 100, 100)]) == [0, 0, 100, 100]


@pytest.mark.parametrize("include_new", [True, False])
def test_socket_binds_reused_regions_to_both_request_and_prefix(include_new):
    prev = [20, 20, 250, 190]
    content = [text(dict(box=prev, native=True)), dict(type="input_image", detail="high")]
    body = dict(
        model="m",
        reasoning={},
        tools=[],
        parallel_tool_calls=False,
        input=[dict(role="developer"), dict(content=content)],
    )
    first = dict(box=[20, 21, 250, 188], question="Curve")
    other = dict(box=[0, 50, 40, 140], question="Mouth")
    views = Details(regions=[first, other] if include_new else [first])
    call = dict(name="view_source_details", arguments=views.model_dump_json(), call_id="c")

    def parent():
        return Parent.capture(body, {"id": "p"}, call, dict(input_tokens=200, output_tokens=10))

    p = parent()
    thumb = deepcopy(body)
    thumb["input"][1]["content"][0] = text(dict(box=prev, native=False))
    fake = Parent.capture(thumb, {"id": "p"}, call, dict(input_tokens=200, output_tokens=10))
    reuse = dict(index=0, inside=prev, **first)
    content.append(text(dict(reuse_native=[reuse], detail_rounds_remaining=1)))
    if include_new:
        content.extend([text(dict(other, native=True)), dict(type="input_image", detail="high")])
    payload, _ = p.followup(body)
    assert payload["input"][0]["output"] == content[2:]
    thumb["input"][1]["content"].extend(content[2:])
    with pytest.raises(ValueError):
        fake.followup(thumb)
    for change in (
        dict(index=9),
        dict(box=None),
        dict(inside=[0, 0, 1000, 1000]),
        dict(box=[19, 20, 250, 190]),
        dict(question="Changed"),
    ):
        content[2] = text(dict(reuse_native=[reuse | change], detail_rounds_remaining=1))
        with pytest.raises(ValueError):
            p.followup(body)


def test_plan_only_context_retains_full_tiles_and_resolves_a_contained_detail(monkeypatch):
    from streetops.ranked_review import RankedGeometryMemory

    im = Image.new("RGB", (9400, 240), "ivory")
    events = []
    agent = VisionAgent(
        im,
        None,
        lambda name, data, *a: events.append((name, data)),
        lambda: None,
        memory="bank_geometry",
        street_policy="evidence",
        guard="bank_alignment",
    )
    assert len(agent.tiles) == 5
    ctx = []

    def call(step, role, parts, tools, cap, validate):
        assert role == "sections"
        if step in ("sheet.0", "sheet.1"):
            group = agent.tiles[0:4] if step == "sheet.0" else agent.tiles[4:]
            return validate(
                SectionBatch(
                    observations=[
                        dict(
                            tile_id=t["id"],
                            roads=[],
                            sections=[],
                            protected=[],
                            observation="No streets.",
                            nonroad="Empty",
                            edge="Blank",
                        )
                        for t in group
                    ]
                )
            )
        if step == "sheet.2":
            assert "detail_use" in json.loads(parts[-1]["text"])
            req = [[120, 10, 520, 220]]
        elif step == "sheet.3":
            req = [[130, 12, 410, 210], [480, 10, 880, 215]]
        else:
            assert step == "sheet.4"
            ctx.extend(parts)
            return "stop"
        return validate(Details(regions=[dict(box=b, question="Check") for b in req]))

    agent.call = call
    monkeypatch.setattr(RankedGeometryMemory, "finish", lambda self, a, plan, v: plan)
    assert agent.compact() == "stop"
    assert sum(p["type"] == "input_image" for p in ctx) == 1 + len(agent.tiles) + 2
    assert json.loads(ctx[-3]["text"])["reuse_native"][0]["inside"] == [120, 10, 520, 220]
    assert json.loads(ctx[-2]["text"])["box"] == [480, 10, 880, 215]
    assert len([e for e in events if e[0] == "native_reuse"]) == 1
    assert len(agent.requested) == 2
