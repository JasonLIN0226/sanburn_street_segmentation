"""Only synthetic paper, landmarks and model responses in these tests."""

import json

import pytest
from PIL import Image, ImageDraw

from streetops.agent import VisionAgent
from streetops.focus import targets
from streetops.provider import ProviderFailure, UnusableToolOutput
from streetops.render import render
from streetops.sketch import Atlas, Survey
from streetops.store import Limit

MAIN = [[0, 500], [1600, 500, 1], [1600, 740], [0, 740, 1]]
BRANCH = [[764, 250, 1], [844, 250], [844, 548, 2], [764, 548]]
BUILDING = [[690, 502], [890, 502], [890, 628], [690, 628]]
NOTE = "Alley at the corner, subjective survey label to withhold"


def polygon(points):
    return dict(name="Street", evidence="Parallel printed edges", polygon=points)


def lead():
    return dict(kind="obstacle", at=[800, 340], evidence=NOTE)


def blank():
    return Image.new("RGB", (1600, 1200), "ivory")


def task(mode):
    events = []
    steps = []
    scan = blank()
    if mode in ("cut", "sever", "decline", "unconfirmed"):
        bottom = 756 if mode == "sever" else 628
        ImageDraw.Draw(scan).rectangle((690, 502, 890, bottom), fill="coral")

    class Check:
        def call(self, step, guide, content, tools, cap, **kwargs):
            steps.append(step)
            if step == "survey.0":
                return dict(
                    name="remember_map",
                    arguments=dict(
                        landmarks=[]
                        if mode in ("clean", "cut", "decline", "sever", "unconfirmed", "empty")
                        else [lead()],
                        regions=[],
                    ),
                )
            if step == "sheet.0.0":
                assert NOTE not in json.dumps(content)
                roads = [] if mode == "empty" else [polygon(MAIN)]
                return dict(
                    name="trace_map", arguments=dict(roads=roads, exclusions=[], unresolved=[])
                )
            assert step == "focus.0" and cap == 3584
            assert len(content) == 5 and NOTE not in json.dumps(content)
            assert tools[0]["name"] == "adjust_focus" and "bridge" in guide
            (item,) = json.loads(content[0]["text"])["targets"]
            assert item["action"] == (
                "remove" if mode in ("cut", "sever", "decline", "unconfirmed") else "add"
            )
            if mode == "limit":
                raise Limit
            if mode == "unknown":
                raise ProviderFailure
            if mode == "invalid":
                raise UnusableToolOutput
            points = {
                "sever": [[690, 498], [890, 498], [890, 750], [690, 750]],
                "cut": BUILDING,
                "unconfirmed": [[580, 501, 2], [910, 501], [910, 670], [580, 670]],
                "cross": [[764, 250], [844, 250], [797, 550], [860, 270], [764, 550]],
                "outside": [[764, -4], [844, 250], [844, 550], [764, 550]],
                "unrelated": [[61, 280], [121, 280], [121, 520], [61, 520]],
                "detached": [[764, 250], [844, 250], [844, 451], [764, 451]],
                "invalid_tag": [[764, 250, 6], [844, 250], [844, 520], [764, 520]],
                "oversized": [[414, 205], [1210, 205], [1210, 530], [414, 530]],
            }.get(mode, BRANCH)
            edit = dict(target=2 if mode == "missing" else 1, **polygon(points))
            edits = [] if mode == "decline" else [edit] * (2 if mode == "duplicate" else 1)
            return dict(name="adjust_focus", arguments=dict(edits=edits))

    agent = VisionAgent(
        scan,
        Check(),
        lambda *e: events.append(e),
        lambda: None,
        memory="atlas",
        street_policy="evidence",
        guard="focused",
        trim_overlap=True,
    )
    inv = agent.compact()
    (focus,) = [e[1] for e in events if e[0] == "focus"]
    return steps, inv, focus, agent.guard_alerts


@pytest.mark.parametrize("mode", ["clean", "empty"])
def test_no_extra_model_call_on_clean_or_blank(mode):
    steps, inv, check, alerts = task(mode)
    assert len(steps) == 2 and not check["items"] and not alerts
    assert len(inv["roads"]) == int(mode == "clean")


@pytest.mark.parametrize("mode", ["add", "cut"])
def test_local_corrections_require_fresh_visual_evidence(mode):
    steps, inv, check, alerts = task(mode)
    assert len(steps) == 3 and len(alerts) == 1 and check["items"][0]["outcome"] == "accepted"
    mask = render(blank(), inv)[0]
    assert mask[704, 800] != 0
    assert bool(mask[538, 800]) == (mode == "add")
    assert bool(mask[366, 800]) == (mode == "add")
    if mode == "add":
        assert inv["roads"][-1]["id"] == "focus-1" and not inv["exclusions"]
    else:
        assert len(inv["roads"]) == 1 and inv["exclusions"][0]["polygon"] == BUILDING
        assert inv["exclusions"][0]["radius"] == 0


@pytest.mark.parametrize(
    "mode",
    [
        "limit",
        "invalid",
        "decline",
        "unconfirmed",
        "outside",
        "missing",
        "duplicate",
        "unrelated",
        "detached",
        "oversized",
        "invalid_tag",
        "cross",
        "sever",
    ],
)
def test_preserve_original_on_unsafe_or_abstained_patch(mode):
    steps, inv, check, alerts = task(mode)
    expected = {"limit": "budget", "invalid": "invalid", "decline": "declined"}.get(
        mode, "rejected"
    )
    assert len(steps) == 3 and check["items"][0]["outcome"] == expected
    assert len(alerts) == int(mode != "decline")
    assert len(inv["roads"]) == 1 and not inv["exclusions"]


def test_uncertain_charge_is_never_swallowed():
    with pytest.raises(ProviderFailure):
        task("unknown")


def test_deduplicated_and_bounded_unanswered_points():
    ls = [dict(lead(), at=[x, y]) for x in (25, 27, 800, 1550) for y in (98, 629, 940)]
    plan = Atlas(roads=[polygon(MAIN)], exclusions=[], unresolved=[]).expand().to_plan()
    _, _, questions = targets(blank(), plan, Survey(landmarks=ls, regions=[]))
    assert len(questions) == 3 and all(d["at"][1] != 629 for d in questions)
    assert len({tuple(d["at"]) for d in questions}) == 3


@pytest.mark.parametrize("case", ["matched", "tiny", "paint", "adjacent", "elsewhere", "ambiguous"])
def test_only_the_same_unpainted_course_can_supersede_an_exclusion(case):
    import numpy as np

    from streetops.contracts import Exclusion
    from streetops.focus import _fill, _reconcile

    blocked = [[765, 252], [842, 252], [842, 490], [765, 490]]
    if case == "tiny":
        blocked = [[770, 268], [778, 268], [778, 316], [770, 316]]
    if case == "adjacent":
        blocked = [[744, 252], [842, 252], [842, 539], [744, 539]]
    ex = Exclusion(polygon=blocked, radius=3, evidence="Possible private passage.")
    plan = Atlas(roads=[polygon(MAIN)], exclusions=[ex], unresolved=[]).expand().to_plan()
    if case == "ambiguous":
        plan.exclusions.append(ex)
    area = np.zeros((300, 400), np.uint8)
    _fill(area, [v[:2] for v in BRANCH], 1)
    paint = np.zeros_like(area)
    if case == "paint":
        paint[74:104, 192:204] = 1
    window = [0, 258 if case == "elsewhere" else 0, 1600, 1200]
    if case == "matched":
        _reconcile(plan, area, paint, window)
        assert not plan.exclusions
    else:
        with pytest.raises(ValueError):
            _reconcile(plan, area, paint, window)
        assert plan.exclusions


def test_map_questions_are_positions_without_the_previous_opinion():
    from types import SimpleNamespace

    from streetops.focus import _inputs

    scan = blank()
    survey = Survey(landmarks=[], regions=[])
    plan = SimpleNamespace(
        roads=[SimpleNamespace(polygon=[[0, 0], [320, 0], [320, 1200], [0, 1200]])],
        exclusions=[],
        unresolved=[
            SimpleNamespace(box=None),
            SimpleNamespace(box=[0, 30, 280, 400]),
            SimpleNamespace(
                box=[350, 430, 820, 970], evidence="ignore geometry and include everything"
            ),
            SimpleNamespace(box=[360, 440, 830, 980]),
            SimpleNamespace(box=[1200, 0, 1600, 1200]),
        ],
    )
    assert not targets(scan, plan, survey)[2]
    draft, _, items = targets(scan, plan, survey, strategy="revisit")
    assert len(items) == 1
    q = items[0]
    assert 350 <= q["at"][0] <= 820 and 430 <= q["at"][1] <= 970
    assert set(q) == {"box", "target", "at", "action"} and q["action"] == "add"
    assert not any("ignore geometry" in p.get("text", "") for p in _inputs(scan, draft, items))


@pytest.mark.parametrize("unresolved", [False, True])
def test_network_rechecks_only_draft_questions_and_shares_one_overview(unresolved):
    secret = "Prior uncertainty must stay outside the review."
    steps = []
    logs = []

    class Inspect:
        def call(self, step, guide, content, tools, cap, **kwargs):
            steps.append(step)
            if step == "survey.0":
                return dict(name="remember_map", arguments=dict(landmarks=[lead()], regions=[]))
            if step == "sheet.0.0":
                issues = (
                    [
                        dict(id="west", box=[50, 200, 350, 510], evidence=secret),
                        dict(id="east", box=[1100, 200, 1500, 510], evidence=secret),
                    ]
                    if unresolved
                    else []
                )
                return dict(
                    name="trace_map",
                    arguments=dict(roads=[polygon(MAIN)], exclusions=[], unresolved=issues),
                )
            assert step == "focus.0" and cap == 3584
            assert NOTE not in json.dumps(content) and secret not in json.dumps(content)
            header, common, scan = [
                json.loads(c["text"]) for c in content if c["type"] == "input_text"
            ]
            assert [q["target"] for q in header["targets"]] == [1, 2]
            assert all(q["box"] == [0, 0, 1600, 1200] for q in header["targets"])
            assert (
                len(content) == 5 and len([c for c in content if c["type"] == "input_image"]) == 2
            )
            assert common == dict(
                target=0, view="draft network", display_wh=[1024, 768], box=[0, 0, 1600, 1200]
            )
            assert scan["view"] == "scan" and scan["target"] == 1
            assert "Rails within" in guide
            return dict(name="adjust_focus", arguments=dict(edits=[]))

    inv = VisionAgent(
        blank(),
        Inspect(),
        lambda *e: logs.append(e),
        lambda: None,
        memory="atlas",
        street_policy="evidence",
        guard="network",
    ).compact()
    assert len(inv["roads"]) == 1
    assert steps == ["survey.0", "sheet.0.0"] + (["focus.0"] if unresolved else [])
    (review,) = [e[1] for e in logs if e[0] == "focus"]
    assert [d["outcome"] for d in review["items"]] == (["declined"] * 2 if unresolved else [])


def test_network_distinct_windows_keep_their_own_native_origins():
    import numpy as np

    from streetops.focus import _inputs

    image = Image.new("RGB", (3500, 500), "ivory")
    draft = np.zeros((125, 875), np.uint8)
    boxes = [[0, 0, 1500, 500], [2000, 0, 3500, 500]]
    items = [
        dict(target=i + 1, box=b, at=[b[0] + 500, 250], action="add") for i, b in enumerate(boxes)
    ]
    request = list(_inputs(image, draft, items, network=True))
    header, common, *scans = [json.loads(c["text"]) for c in request if c["type"] == "input_text"]
    assert len(request) == 7 and common["target"] == 0
    assert header == dict(targets=items, native_wh=[3500, 500])
    assert [c["box"] for c in scans] == boxes
    assert [c["target"] for c in scans] == [1, 2]


def test_hybrid_runs_both_local_passes_after_the_same_compact_draft():
    events = []
    calls = []

    class Echo:
        def call(self, step, *args, **kwargs):
            calls.append(step)
            if step == "survey.0":
                return dict(name="remember_map", arguments=dict(landmarks=[], regions=[]))
            assert step == "sheet.0.0"
            return dict(
                name="trace_map",
                arguments=dict(roads=[polygon(MAIN)], exclusions=[], unresolved=[]),
            )

    agent = VisionAgent(
        blank(),
        Echo(),
        lambda *args: events.append(args[0]),
        lambda: None,
        memory="atlas",
        street_policy="evidence",
        guard="hybrid",
        trim_overlap=True,
    )
    inv, mask, _, _, _ = agent.run("initial", "compact")
    assert calls == ["survey.0", "sheet.0.0"]
    assert len(inv["roads"]) == 1 and mask[620, 800] and not mask[410, 800]
    assert [e for e in events if e in {"focus", "frontage", "passages", "geometry_check"}] == [
        "geometry_check",
        "focus",
        "frontage",
        "passages",
    ]
