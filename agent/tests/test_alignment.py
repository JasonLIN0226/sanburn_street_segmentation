"""Source-only recovery of a coordinate shift, including conservative refusals."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from scripts.a03.alignment import _only_blank_change, _simple_change, align_tips
from streetops.contracts import Alias, Exclusion, Exit, Issue, Observation, Plan, Road, check_plan


def drawing(turn=0, start=0, *, shift=100, double=False, weak=False):
    def rotate(x, y):
        return [[x, y], [1200 - y, x], [1200 - x, 1200 - y], [y, 1200 - x]][turn]

    def points(delta):
        pts = [
            [920, 540],
            [660, 420 - delta],
            [480, 310 - delta],
            [300, 305 - delta],
            [100, 610],
            [100, 850],
            [950, 800],
        ]
        return [rotate(x, y) for x, y in pts]

    image = Image.new("RGB", (1200, 1200), "white")
    pen = ImageDraw.Draw(image)
    actual = points(0)
    for edge in [0, 1, 3]:
        if weak and edge == 1:
            continue
        for track in [actual, points(54)] if double else [actual]:
            pen.line([tuple(p) for p in track[edge : edge + 2]], "black", width=3)
    proposed = points(shift)
    road = Road(
        id="one",
        name="Example",
        polygon=proposed[start:] + proposed[:start],
        fixed_edges=[(2 - start) % len(actual)],
        radius=7,
        exits=[],
        continuation="To the tips",
        evidence="Solid banks",
        obstacles=[],
    )
    plan = Plan(roads=[road], aliases=[], unresolved=[], dismissed=[], exclusions=[])
    note = Observation(
        tile_id="x0_y0",
        roads=["one"],
        observation=str(proposed[1:3]),
        edge=str(proposed[3]),
        nonroad="Blank",
    )
    return image, plan, [note], actual[start:] + actual[:start]


@pytest.mark.parametrize("turn", range(4))
@pytest.mark.parametrize("start", range(7))
def test_recover_one_shift_even_across_closing_edge(turn, start):
    image, plan, notes, truth = drawing(turn, start)
    original = plan.model_dump()
    check_plan(plan, notes, image.size)
    update, count = align_tips(image, plan, notes)
    assert count == 1
    assert plan.model_dump() == original
    assert align_tips(image, update, notes) == (update, 0)
    assert update.roads[0].fixed_edges == plan.roads[0].fixed_edges
    assert np.max(np.abs(np.array(update.roads[0].polygon) - truth)) <= 1
    (issue,) = update.unresolved
    assert "Original tips" in issue.evidence
    x, y, r, s = issue.box
    for a, b in zip(plan.roads[0].polygon, update.roads[0].polygon, strict=True):
        if a != b:
            assert all(x <= u < r and y <= v < s for u, v in (a, b))
    assert check_plan(update, notes, image.size)["unresolved"] == [issue.model_dump()]


@pytest.mark.parametrize(
    "case",
    [
        "no-note",
        "wrong-road",
        "two-peaks",
        "weak",
        "small",
        "fixed",
        "exit",
        "junction",
        "full",
        "dark",
        "empty",
        "grow",
    ],
)
def test_ambiguous_or_unsafe_moves_leave_the_plan_intact(case):
    im, plan, notes, _ = drawing(
        double=case == "two-peaks",
        weak=case == "weak",
        shift={"small": 18, "grow": -100}.get(case, 100),
    )
    road = plan.roads[0]
    if case == "no-note":
        notes[0].edge = "No support"
    if case == "wrong-road":
        notes[0].roads = ["other"]
    if case == "fixed":
        road.fixed_edges = []
    if case == "exit":
        road.exits = [Exit(id="e", side="north", endpoints=road.polygon[2:4], evidence="Edge")]
    if case == "junction":
        plan.exclusions = [
            Exclusion(polygon=[road.polygon[1], [880, 50], [990, 120]], radius=4, evidence="Shared")
        ]
    if case == "full":
        plan.unresolved = [Issue(id=f"i{i}", box=None, evidence="Check") for i in range(200)]
    if case == "dark":
        ImageDraw.Draw(im).rectangle((400, 250, 510, 288), fill="black")
    if case == "empty":
        im = Image.new("L", im.size, 255)
    before = plan.model_dump()
    assert align_tips(im, plan, notes) == (plan, 0)
    assert before == plan.model_dump()


def test_alias_resolves_but_evidence_cannot_be_assembled_from_separate_notes():
    im, plan, notes, _ = drawing()
    notes[0].roads = ["draft"]
    plan.aliases = [Alias(draft_id="draft", road_id="one")]
    plan.unresolved = [Issue(id="bank-alignment-0", evidence="Other", box=None)]
    revised, n = align_tips(im, plan, notes)
    assert n == 1 and revised.unresolved[-1].id == "bank-alignment-1"
    extra = notes[0].model_copy(update={"observation": "Other"})
    notes[0].edge = "No tips"
    assert align_tips(im, plan, [*notes, extra]) == (plan, 0)


def test_exclude_changes_that_cross_an_edge_flip_orientation_or_fill_blank_land():
    pts = np.int32([[10, 10], [90, 10], [90, 90], [10, 90]])
    assert not _simple_change(pts, pts[::-1], [0, 1, 2, 3])
    crossing = pts.copy()
    crossing[1] = [40, 100]
    assert not _simple_change(pts, crossing, [0, 1])
    bigger = pts.copy()
    bigger[1, 0] += 6
    gray = np.full((100, 100), 255, np.uint8)
    assert not _only_blank_change(gray, pts, bigger)
    bigger[1, 0] = 100
    assert not _only_blank_change(gray, pts, bigger)


def test_current_audit_reproduces_only_geometry_counts_without_editing_files(tmp_path):
    import json

    from scripts.audit_projections import inspect_projection

    im, plan, notes, _ = drawing()
    src, inv = tmp_path / "scan.png", tmp_path / "inv.json"
    im.save(src)
    inv.write_text(json.dumps(check_plan(plan, notes, im.size)))
    original = [p.read_bytes() for p in (src, inv)]
    assert inspect_projection(src, inv, propose=True)["plan_unchanged"]
    report = inspect_projection(src, inv, current=True)
    assert report["bank_alignments"] == report["issues_added"] == 1
    assert report["held"] == report["provisional"] == 0
    assert len(report["review_boxes"]) == 1
    assert "Original tips" not in str(report)
    assert [p.read_bytes() for p in (src, inv)] == original


def paired_example(turn=0, start=0, *, marks="", reverse=False):
    def orient(x, y):
        return [[x, y], [1300 - y, x], [1300 - x, 1300 - y], [y, 1300 - x]][turn]

    def ends(shift):
        return [
            orient(x, y)
            for x, y in [
                (750, 790),
                (906, 582 - shift),
                (746, 462 - shift),
                (590, 670),
                (380, 950),
                (540, 1070),
            ]
        ]

    im = Image.new("L", (1300, 1300), 255)
    pen = ImageDraw.Draw(im)
    actual = ends(0)
    old = ends(106)
    for i, j in [(0, 1), (3, 2)]:
        if i == 3 and marks == "missing":
            continue
        pen.line([tuple(actual[i]), tuple(actual[j])], 0, width=3)
        if marks == "further" and i == 3:
            pen.line([tuple(actual[j]), tuple(orient(806, 382))], 0, width=3)
    if marks == "clutter":
        pen.rectangle((748, 437, 865, 490), 0)
    if marks == "decoration":
        x, y = old[2]
        pen.line([(x - 40, y - 35), (x + 40, y + 35)], 0, width=3)
    if marks == "two":
        other = ends(58)
        for i, j in [(0, 1), (3, 2)]:
            pen.line([tuple(other[i]), tuple(other[j])], 0, width=3)

    def ring(points):
        ordered = list(reversed(points)) if reverse else points
        return ordered[start:] + ordered[:start]

    pts = ring(old)
    fixed = (
        [i for i, p in enumerate(pts) if p in (old[3], old[2])]
        if reverse
        else [i for i, p in enumerate(pts) if p in (old[0], old[1])]
    )
    road = Road(
        id="r",
        name="Example",
        polygon=pts,
        fixed_edges=fixed,
        radius=7,
        exits=[],
        continuation="Unknown",
        evidence="Two banks",
        obstacles=[],
    )
    plan = Plan(roads=[road], aliases=[], unresolved=[], dismissed=[], exclusions=[])
    note = Observation(
        tile_id="x0_y0", roads=["r"], observation="Two banks", edge=str(old[1:3]), nonroad="Blank"
    )
    return im, plan, [note], ring(actual)


@pytest.mark.parametrize("turn", range(4))
@pytest.mark.parametrize("start", range(6))
@pytest.mark.parametrize("reverse", [False, True])
def test_two_shifted_tips_require_both_printed_ends(turn, start, reverse):
    im, plan, notes, truth = paired_example(turn, start, reverse=reverse, marks="decoration")
    before = plan.model_dump()
    new, count = align_tips(im, plan, notes)
    assert count == 1
    assert plan.model_dump() == before
    assert new.roads[0].fixed_edges == plan.roads[0].fixed_edges
    assert np.max(np.abs(np.int32(new.roads[0].polygon) - truth)) <= 1
    assert len(new.unresolved) == 1
    assert check_plan(new, notes, im.size)["unresolved"][0]["box"]
    assert align_tips(im, new, notes) == (new, 0)


@pytest.mark.parametrize(
    "marks", ["two", "missing", "further", "clutter", "all-fixed", "exit", "no-pair"]
)
def test_no_pair_recovery_if_either_bank_is_ambiguous_or_shared(marks):
    im, plan, notes, _ = paired_example(marks=marks)
    road = plan.roads[0]
    if marks == "all-fixed":
        road.fixed_edges = [0, 1, 2]
    if marks == "exit":
        road.exits = [Exit(id="e", side="north", endpoints=road.polygon[1:3], evidence="Edge")]
    if marks == "no-pair":
        notes[0].edge = str(road.polygon[1])
    assert align_tips(im, plan, notes) == (plan, 0)
