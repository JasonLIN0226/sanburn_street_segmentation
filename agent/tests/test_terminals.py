"""Never erase a street solely because one side or one stretch of ink is missing."""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from streetops.agent import VisionAgent, policy
from streetops.banks import _distinct_bank
from streetops.contracts import Exclusion, Exit, Issue, Observation, Plan, Road, check_plan, tiles
from streetops.terminals import verify_terminals


def ends(*, mark="", turn=0, reverse=False, shift=0):
    a = np.full((760, 420), 224, np.uint8)
    a[100:451, 98:103] = a[100:451, 228:233] = 41
    if mark == "one":
        a[451:601, 228:233] = 45
    if mark == "blank":
        a[:] = 230
    if mark == "resume":
        a[633:655, 98:103] = 35
    if mark == "pale":
        a[451:600, 230:232] = 162
    if mark == "fleck":
        a[480:482, 230:232] = 50
    if mark == "parallel":
        a[120:451, 111:114] = 24
    if mark == "staggered":
        a[451:514, 99:102] = 35
    if mark == "barrier":
        a[597:601, 130:198] = 36
    if mark == "crossing":
        a[520:525, 132:201] = 58
    if mark == "last":
        a[451:599, 98:103] = a[451:596, 228:233] = 41
    if mark == "clip":
        a = a[:650]
    if mark == "tinted":
        a[a == 224] = 172

    def point(x, y):
        return [[x, y], [y, 419 - x], [419 - x, 759 - y], [759 - y, x]][turn]

    image = Image.fromarray(np.rot90(a, turn)).convert("RGB")
    pts = [point(100, 100), point(100, 600), point(230, 600), point(230, 100)]
    if reverse:
        pts.reverse()
    pts = pts[shift:] + pts[:shift]
    fixed = [i for i, p in enumerate(pts) if p[turn % 2] != pts[(i + 1) % 4][turn % 2]]
    road = Road(
        id="main",
        name="Trace",
        polygon=pts,
        exits=[],
        evidence="Two banks",
        continuation="Unknown",
        obstacles=[],
        radius=8,
        fixed_edges=fixed,
    )
    plan = Plan(roads=[road], exclusions=[], aliases=[], unresolved=[], dismissed=[])
    notes = [
        Observation(
            tile_id=t["id"], roads=["main"], observation="Seen", nonroad="None", edge="Unclear"
        )
        for t in tiles(*image.size)
    ]
    return image, plan, notes, point


@pytest.mark.parametrize("turn", range(4))
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("shift", range(4))
def test_both_ends_on_blank_paper_move_to_measurements_only(turn, reverse, shift):
    image, plan, notes, point = ends(turn=turn, reverse=reverse, shift=shift)
    initial = check_plan(plan, notes, image.size)
    out, count = verify_terminals(image, plan)
    assert count == 1 and len(out.unresolved) == 1 and out.unresolved[0].box
    assert check_plan(plan, notes, image.size) == initial
    assert out.roads[0].fixed_edges == plan.roads[0].fixed_edges
    assert sorted(out.roads[0].polygon) == sorted(
        point(x, y) for x in [100, 230] for y in [100, 450]
    )
    assert verify_terminals(image, out) == (out, 0)
    check_plan(out, notes, image.size)


@pytest.mark.parametrize(
    "mark",
    [
        "one",
        "blank",
        "resume",
        "pale",
        "parallel",
        "staggered",
        "barrier",
        "crossing",
        "last",
        "clip",
    ],
)
def test_a_single_stop_or_unexplained_evidence_is_insufficient(mark):
    image, plan, _, _ = ends(mark=mark)
    assert verify_terminals(image, plan) == (plan, 0)


@pytest.mark.parametrize("mark", ["fleck", "tinted"])
def test_paper_tone_and_one_fleck_do_not_create_an_extension(mark):
    image, plan, notes, _ = ends(mark=mark)
    plan.unresolved = [Issue(id="paired-end-0", evidence="uncertain", box=None)]
    log = []
    ctx = SimpleNamespace(
        source=image,
        notes=notes,
        check=lambda: None,
        log=lambda event, data: log.append((event, data)),
    )
    draft = VisionAgent.traced_inventory(ctx, plan)
    assert [d["id"] for d in draft["unresolved"]] == ["paired-end-0", "paired-end-1"]
    assert log == [("print_verified", {"stopped_at_ink": 1, "paired_strokes": 0})]


@pytest.mark.parametrize("case", ["exit", "other", "shared", "fixed", "full", "radius", "none"])
def test_protected_tips_are_unchanged(case):
    image, plan, notes, _ = ends()
    road = plan.roads[0]
    if case == "exit":
        road.exits.append(
            Exit(id="exit", evidence="End", side="south", endpoints=road.polygon[1:3])
        )
    if case == "other":
        plan.exclusions.append(
            Exclusion(
                polygon=[[125, 508], [187, 498], [150, 545]], radius=5, evidence="Other shape"
            )
        )
    if case == "shared":
        plan.exclusions.append(
            Exclusion(polygon=[[100, 600], [20, 610], [20, 698]], radius=0, evidence="Joint")
        )
    if case == "fixed":
        road.fixed_edges.append(2)
    if case == "full":
        plan.unresolved = [Issue(id=str(i), evidence="uncertain", box=None) for i in range(200)]
    if case == "radius":
        road.radius = 0
    if case == "none":
        road.fixed_edges = []
    check_plan(plan, notes, image.size)
    assert verify_terminals(image, plan) == (plan, 0)


@pytest.mark.parametrize("sign", [-1, 1])
def test_only_a_weaker_parallel_echo_can_be_distinguished(sign):
    a = np.full(100, 50)
    b = np.full(100, 90)
    b[::10] = 205
    far = np.ones(100, bool)
    shift = sign * np.full(100, 24)
    echo = shift + sign * 13
    assert _distinct_bank(a, b, shift, echo, far, 8)
    for primary, secondary, other in (
        (b, a, echo),
        (a, a, echo),
        (a, b, -echo),
        (a, b, echo * 2),
        (a, b, shift - sign * 13),
    ):
        assert not _distinct_bank(primary, secondary, shift, other, far, 8)


@pytest.mark.parametrize("stage", ["read", "grouped", "plan", "compact", "review"])
def test_one_side_policy_preserves_visible_bank_only(stage):
    prompt = policy(stage)
    assert "Losing sight of one side never cancels the other visible bank" in prompt
    if stage in ("grouped", "compact", "plan"):
        assert "Never drop a visible block" in prompt
        assert "only alongside the visible reach" in prompt and "missing side fixed" in prompt


def test_invalid_terminal_change_falls_back_to_the_validated_proposal(monkeypatch):
    image, plan, notes, _ = ends()
    log = []
    agent = VisionAgent(image, None, lambda event, data: log.append((event, data)), lambda: None)
    agent.notes = notes
    bad = plan.model_copy(deep=True)
    bad.roads[0].polygon[1] = [-1, 500]
    monkeypatch.setattr("streetops.agent.verify_terminals", lambda *args: (bad, 1))
    assert agent.traced_inventory(plan) == check_plan(plan, notes, image.size)
    assert log == [("print_verified", {"skipped": 1})]


def test_unchanged_invalid_proposal_still_fails():
    image, plan, notes, _ = ends(mark="blank")
    agent = VisionAgent(image, None, lambda *args: None, lambda: None)
    agent.notes = notes
    plan.roads[0].polygon[1] = [-1, 500]
    with pytest.raises(ValueError, match="outside native"):
        agent.traced_inventory(plan)
