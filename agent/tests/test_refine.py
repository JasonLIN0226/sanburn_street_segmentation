"""Synthetic, network-free tests for bounded draft repair."""

import json
from copy import deepcopy
from io import BytesIO

import pytest
from conftest import as_sketch
from PIL import Image

from streetops.agent import VisionAgent
from streetops.artifacts import submit
from streetops.config import Settings
from streetops.provider import ProviderFailure, UnusableToolOutput
from streetops.refine import _views, fault
from streetops.store import Limit, Store
from streetops.worker import run_one

CROSSED = [[0, 40], [110, 40], [120, 85], [123, 35], [179, 40], [179, 80], [0, 80]]


@pytest.mark.parametrize(
    "ring,expected",
    [
        (CROSSED, "crossing"),
        ([[0, 0], [3, 0], [2, 0], [3, 0], [1, 1]], "fold"),
        ([[0, 0], [3, 0], [4, 1], [3, 4], [3, 0], [1, 1]], "repeat"),
        ([[0, 0], [3, 0], [3, 3], [1, 1], [0, 3]], None),
    ],
)
def test_ring_is_cyclic_and_orientation_independent(ring, expected):
    for i in range(len(ring)):
        r = ring[i:] + ring[:i]
        assert fault(r) == fault(r[::-1]) == expected


@pytest.mark.parametrize("shape", [(5800, 380), (410, 7600), (300, 350)])
def test_view_coverage_is_bounded(shape):
    src = Image.new("RGB", shape)
    views = list(_views(src, [0, 0, *shape]))
    assert len(views) == (4 if max(shape) > 3400 else 2)
    boxes = [json.loads(v["text"]) for v in views[::2]]
    assert all(max(b["display_wh"]) <= 2080 for b in boxes)
    assert boxes[0]["box"][:2] == [0, 0] and boxes[-1]["box"][2:] == list(shape)
    assert all(a < b for a, b in zip(boxes[-1]["box"][:2], boxes[0]["box"][2:], strict=True))


class Reviewer:
    def __init__(self, source, mode):
        self.source = as_sketch(source)
        self.mode = mode
        self.draft = deepcopy(self.source)
        self.steps = []
        if mode != "clean":
            self.draft["roads"][0]["polygon"] = CROSSED
        if mode == "many":
            self.draft["roads"] += [dict(self.draft["roads"][0], id=k) for k in ("b", "c")]

    def call(self, step, guide, content, tools, max_output, **kwargs):
        self.steps.append(step)
        if step == "survey.0":
            return dict(name="remember_map", arguments=dict(landmarks=[], regions=[]))
        if step == "sheet.0.0":
            assert tools[0]["name"] == "trace_map"
            return dict(name="trace_map", arguments=self.draft)
        assert step.startswith("redraw.") and tools[0]["name"] == "redraw_street"
        assert len(content) == 3 and "elevated" in guide
        if self.mode == "invalid-output":
            raise UnusableToolOutput("No tool")
        if self.mode == "unknown":
            raise ProviderFailure("Uncertain charge")
        if self.mode == "limit":
            raise Limit
        patch = deepcopy(self.source["roads"][0])
        if self.mode == "moved":
            patch["polygon"] = [[1, 2], [170, 2], [170, 10], [1, 10]]
        if self.mode == "bad":
            patch["polygon"] = CROSSED
        if self.mode == "wrong":
            patch["id"] = "oops"
        if self.mode == "far":
            patch["polygon"] = [[0, 40], [200, 40], [170, 80], [0, 80]]
        if self.mode == "invalid":
            patch["exits"][0]["endpoints"] = [[0, 0], [0, 0]]
        if self.mode == "declined":
            patch = None
        return dict(
            name="redraw_street", arguments=dict(observation="Two banks.", replacement=patch)
        )

    def close(self):
        pass


@pytest.mark.parametrize(
    "kind,action",
    [
        ("clean", None),
        ("limit", "budget"),
        ("invalid-output", "invalid"),
        ("wrong", "rejected"),
        ("moved", "rejected"),
        ("bad", "rejected"),
        ("far", "rejected"),
        ("invalid", "rejected"),
        ("declined", "declined"),
        ("fix", "accepted"),
        ("many", "accepted"),
    ],
)
def test_one_road_patch_or_review(scan, inventory, kind, action):
    gateway = Reviewer(inventory, kind)
    log = []
    agent = VisionAgent(
        Image.open(BytesIO(scan)),
        gateway,
        lambda *x: log.append(x),
        lambda: None,
        street_policy="evidence",
        memory="evidence",
        guard="geometry",
    )
    inv = agent.compact()
    outcomes = [e[1]["outcome"] for e in log if e[0] == "geometry_decision"]
    assert len(outcomes) == len(agent.guard_alerts)
    if action:
        assert outcomes[0] == action
        assert len(gateway.steps) == (4 if kind == "many" else 3)
        if kind == "many":
            assert outcomes[-1] == "limit"
    else:
        assert not outcomes and len(gateway.steps) == 2
    expected = inventory["roads"][0]["polygon"] if kind in ("clean", "fix", "many") else CROSSED
    assert inv["roads"][0]["polygon"] == expected
    assert gateway.draft["roads"][0]["polygon"] == (
        as_sketch(inventory)["roads"][0]["polygon"] if kind == "clean" else CROSSED
    )


def test_guard_pinned_and_opt_in(tmp_path, monkeypatch, scan, inventory):
    assert Settings(tmp_path).guard == "off"
    monkeypatch.setenv("STREETOPS_GUARD", "geometry")
    monkeypatch.setenv("STREETOPS_STREET_POLICY", "evidence")
    cfg = Settings.load(data=tmp_path, live=True)
    s = Store(cfg)
    job = submit(s, BytesIO(scan), "scan", "initial", "test", "run", confirm=True)
    assert s.job(job)["config"]["guard"] == "geometry"
    agent = Reviewer(inventory, "fix")
    assert run_one(s, job, gateway_factory=lambda *_: agent) == "review"
    assert len(agent.steps) == 3
    assert [e["data"]["outcome"] for e in s.events(job) if e["kind"] == "geometry_decision"] == [
        "accepted"
    ]
    with pytest.raises(ValueError):
        Settings(tmp_path, guard="geometry")
    with pytest.raises(ValueError):
        Settings(tmp_path, guard="unknown")
    with pytest.raises(ValueError):
        VisionAgent(Image.open(BytesIO(scan)), None, None, None, guard="geometry")


def test_unsettled_charge_stops_optional_repair(scan, inventory):
    agent = VisionAgent(
        Image.open(BytesIO(scan)),
        Reviewer(inventory, "unknown"),
        lambda *a: None,
        lambda: None,
        memory="evidence",
        street_policy="evidence",
        guard="geometry",
    )
    with pytest.raises(ProviderFailure, match="Uncertain"):
        agent.compact()
