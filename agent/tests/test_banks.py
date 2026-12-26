"""Source-based recovery of a printed arc outside the VLM's initial snap band."""

import cv2
import numpy as np
import pytest
from PIL import Image

from scripts.a03.banks import _banks, _follow, _longest, _splice, trace_banks
from streetops.contracts import Issue, Observation, Plan, Road, check_plan, tiles
from streetops.render import render


def example(*, turn=0, reverse=False, shift=0, curve=50, mark=""):
    gray = np.full((480, 800), 218, np.uint8)
    x = np.arange(90, 711)
    height = np.sin((x - 90) * np.pi / 620) ** 2
    y = 110 + np.rint(curve * height).astype(int)
    if mark != "blank":
        cv2.polylines(gray, [np.int32(np.c_[x, y])], False, 45, 4)
    if mark == "letters":
        cv2.putText(gray, "ROAD", (340, 105), cv2.FONT_HERSHEY_SIMPLEX, 1, 50, 2)
    if mark == "broken":
        gray[:, 330:355] = 218
    if mark == "missing-start":
        gray[:, 80:170] = 218
    if mark == "dash":
        gray[:, x[x % 24 < 9]] = 218
    if mark == "competing":
        cv2.polylines(gray, [np.int32(np.c_[x, 220 - y])], False, 35, 4)
    if mark == "crossing":
        gray.fill(218)
        cv2.line(gray, (360, 80), (410, 190), 36, 6)
    gray = np.rot90(gray, turn)

    def point(a, b):
        return [[a, b], [b, 799 - a], [799 - a, 479 - b], [479 - b, a]][turn]

    pts = [point(90, 110), point(390, 110), point(710, 110), point(710, 365), point(90, 365)]
    if reverse:
        pts = pts[::-1]
    pts = pts[shift:] + pts[:shift]
    printed = set(map(tuple, [point(90, 110), point(390, 110), point(710, 110)]))
    fixed = [
        i
        for i, p in enumerate(pts)
        if tuple(p) not in printed or tuple(pts[(i + 1) % len(pts)]) not in printed
    ]
    raw = Road(
        id="one",
        name="Street",
        polygon=pts,
        exits=[],
        obstacles=[],
        continuation="Street",
        evidence="Corners",
        radius=9,
        fixed_edges=fixed,
    )
    plan = Plan(roads=[raw], aliases=[], dismissed=[], unresolved=[], exclusions=[])
    image = Image.fromarray(gray).convert("RGB")
    notes = [
        Observation(
            tile_id=w["id"],
            observation="Paired corners [90,110]",
            nonroad="Yard",
            edge="None",
            roads=["one"],
        )
        for w in tiles(*image.size)
    ]
    return image, plan, notes


def fixed_pairs(road):
    return [(road.polygon[i], road.polygon[(i + 1) % len(road.polygon)]) for i in road.fixed_edges]


@pytest.mark.parametrize("turn", range(4))
@pytest.mark.parametrize("shift", range(5))
@pytest.mark.parametrize("reverse", [True, False])
def test_anchored_ink_retraces_curve_and_preserves_other_edges(turn, shift, reverse):
    image, plan, notes = example(turn=turn, shift=shift, reverse=reverse)
    before = plan.model_dump()
    revised, count = trace_banks(image, plan, notes)
    assert count == 1
    assert plan.model_dump() == before
    assert len(revised.unresolved) == 1 and "Maximum shift" in revised.unresolved[0].evidence
    assert sorted(fixed_pairs(revised.roads[0])) == sorted(fixed_pairs(plan.roads[0]))
    inv = check_plan(revised, notes, image.size)
    mask, *_ = render(image, inv, trace_banks=True)
    aligned = np.rot90(mask, -turn)
    assert not aligned[140, 401] and aligned[167, 401]
    restored, num = trace_banks(image, revised, notes)
    assert restored == revised and num == 0


@pytest.mark.parametrize(
    "mark", ["blank", "broken", "dash", "missing-start", "competing", "crossing"]
)
def test_no_recovery_for_fragments_or_competing_unanchored_strokes(mark):
    image, plan, notes = example(mark=mark)
    assert trace_banks(image, plan, notes) == (plan, 0)


def test_text_does_not_steal_the_supported_arc():
    image, plan, notes = example(mark="letters")
    revised, count = trace_banks(image, plan, notes)
    assert count == 1
    assert any(y >= 150 and y <= 162 for x, y in revised.roads[0].polygon)


def test_locked_span_and_narrow_search_are_preserved():
    for radius in (0, 2, 24, 48):
        image, plan, notes = example()
        plan.roads[0].radius = radius
        assert trace_banks(image, plan, notes) == (plan, 0)
    image, plan, notes = example()
    plan.roads[0].fixed_edges.extend([0, 1])
    assert trace_banks(image, plan, notes) == (plan, 0)


def test_never_changes_a_shared_vertex_or_silently_drops_a_review():
    image, plan, notes = example()
    other = plan.roads[0].model_copy(deep=True)
    other.id = "other"
    other.polygon = [[390, 110], [380, 40], [420, 40]]
    other.fixed_edges = [0, 1, 2]
    plan.roads.append(other)
    assert trace_banks(image, plan, notes) == (plan, 0)
    plan.roads.pop()
    plan.unresolved = [Issue(id=str(i), box=None, evidence="uncertain") for i in range(200)]
    assert trace_banks(image, plan, notes) == (plan, 0)


def test_rejects_folded_arcs_and_runs_with_no_fixed_reference():
    image, plan, _ = example()
    gray = np.asarray(image.convert("L"))
    seed = np.int32([[90, 110], [420, 110], [260, 110], [710, 110]])
    assert _follow(gray, seed, 9, 80) is None
    assert _follow(gray, seed[:1], 9, 80) is None
    assert _longest(np.zeros(8, bool)) == 0
    assert _longest(np.array([1, 1, 0, 1, 1, 1], bool)) == 3
    road = plan.roads[0]
    ids = next(_banks(road, set()))
    stroke = _follow(gray, np.int32(road.polygon)[ids], 9, 80)
    stroke.points[1] = [710, 365]
    assert _splice(road, ids, stroke) is None


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("echo", ["fainter", "continuous", "distant"])
def test_paired_arc_selects_only_the_continuous_near_bank(reverse, echo):
    image, plan, notes = example(reverse=reverse)
    # Leave room for the entire competing line inside the search band.
    for vertex in plan.roads[0].polygon:
        if vertex[1] == 365:
            vertex[1] = 458
    gray = np.asarray(image.convert("L")).copy()
    x = np.arange(90, 711)
    y = 110 + np.rint(50 * np.sin((x - 90) * np.pi / 620) ** 2).astype(int)
    points = np.int32(np.c_[x, y + (21 if echo == "distant" else 12)])
    if echo == "continuous":
        cv2.polylines(gray, [points], False, 110, 1)
    else:
        for i in range(10, len(x) - 35, 41):
            cv2.polylines(gray, [points[i : i + 36]], False, 110, 1)
    source = Image.fromarray(gray).convert("RGB")
    revised, count = trace_banks(source, plan, notes)
    if echo != "fainter":
        assert count == 0 and revised == plan
        return
    assert count == 1 and revised.unresolved[-1].id.startswith("paired-stroke-")
    assert "Lighter parallel line" in revised.unresolved[-1].evidence
    assert sorted(fixed_pairs(revised.roads[0])) == sorted(fixed_pairs(plan.roads[0]))
    inv = check_plan(revised, notes, source.size)
    mask, *_ = render(source, inv, trace_banks=True)
    assert not mask[153, 390] and mask[164, 390]
