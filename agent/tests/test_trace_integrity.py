"""Pre-raster validation on synthetic paths and metered mock submissions."""

import json
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_agent import Simulator, amount
from test_scheduling import post

from streetops.config import USD
from streetops.metrics import public_job
from streetops.sketch import RepeatedEdge, check_traversal
from streetops.store import Store
from streetops.worker import run_one


def shape(path):
    points = [[0, 0], [10, 0], [10, 10], [0, 10], [15, 10], [15, 12]]
    return SimpleNamespace(polygon=[points[i] for i in path])


@pytest.mark.parametrize("kind", ["roads", "exclusions"])
@pytest.mark.parametrize(
    "path",
    [
        [0, 1, 2, 3, 0, 1, 2, 3],
        [1, 2, 3, 0, 1, 3, 0],  # duplicate includes the closing segment
        [0, 1, 2, 3, 0, 1, 4, 5],  # partially retraced
    ],
)
def test_repeated_edge(kind, path):
    plan = SimpleNamespace(roads=[], exclusions=[])
    getattr(plan, kind).append(shape(path))
    with pytest.raises(RepeatedEdge, match=rf"{kind}\[0\]"):
        check_traversal(plan)


def test_shared_vertices_reverse_bridge_and_adjacent_features():
    rings = [
        shape([0, 1, 2, 4, 5, 2, 3]),
        shape([0, 1, 2, 4, 5, 3, 4, 2, 3]),
        shape([0, 1, 2, 3]),
    ]
    check_traversal(SimpleNamespace(roads=rings, exclusions=[shape([0, 1, 2, 3])]))


class TraceSimulator(Simulator):
    """Return a cyclic polygon on a configurable number of trace attempts."""

    def __init__(self, inventory, failures):
        super().__init__(inventory, ["survey", "trace", "trace"])
        self.failures = failures

    def respond(self, req):
        original = self.inv
        if (
            not req.url.path.endswith("/input_tokens")
            and self.script[0] == "trace"
            and self.failures
        ):
            self.failures -= 1
            self.inv = deepcopy(original)
            self.inv["roads"][0]["polygon"] *= 2
        try:
            return super().respond(req)
        finally:
            self.inv = original


@pytest.mark.parametrize(
    "guard, failures, rejected",
    [
        ("material", 1, 0),
        ("trace_integrity", 0, 0),
        ("trace_integrity", 1, 1),
        ("trace_integrity", 2, 2),
        ("bank_alignment", 1, 1),
        ("bank_alignment", 2, 2),
    ],
)
def test_retry_from_source_is_bounded_and_accounted(
    live, scan, inventory, monkeypatch, guard, failures, rejected
):
    db = Store(replace(live.settings, compact=True, street_policy="evidence", guard=guard))
    monkeypatch.setattr("streetops.focus.targets", lambda *a, **k: (None, None, []))
    sim = TraceSimulator(inventory, failures)
    job = post(db, scan)
    state = run_one(db, job, gateway_factory=sim.gateway)
    data = public_job(db, job)
    rejects = [e["data"]["category"] for e in data["events"] if e["kind"] == "tool_rejected"]
    assert rejects == ["RepeatedEdge"] * rejected
    assert len(sim.paid) == (3 if rejected else 2)
    assert data["spent_usd"] == amount() * len(sim.paid) / USD
    assert data["pending_usd"] == 0
    assert data["guard"] == guard
    if rejected:
        first, second = [b["input"][1]["content"] for b in sim.bodies[-2:]]
        assert second[:-1] == first
        correction = json.loads(second[-1]["text"])
        assert "previous_attempt" not in correction
        assert "directed edge" in correction["validation_error"]
    if rejected == 2:
        assert state == "failed" and not data["revision"]
        assert not any(e["kind"] == "material_checked" for e in data["events"])
    else:
        assert state == "review" and data["revision"]
        assert any(e["kind"] == "material_checked" for e in data["events"])


def test_retrace_never_bypasses_remaining_budget(live, scan, inventory):
    from streetops.provider import preflight

    # Enough for the first trace, insufficient for a repeat reservation.
    cap = amount() + preflight(4400, 14336)
    db = Store(
        replace(
            live.settings,
            compact=True,
            street_policy="evidence",
            guard="trace_integrity",
            job_cap=cap,
        )
    )
    sim = TraceSimulator(inventory, failures=1)
    job = post(db, scan)
    assert run_one(db, job, gateway_factory=sim.gateway) == "failed"
    data = public_job(db, job)
    assert "limit" in data["error"] and not data["revision"]
    assert len(sim.paid) == 2 and len(sim.counted) == 3
    assert data["spent_usd"] == 2 * amount() / USD and not data["pending_usd"]


@pytest.mark.parametrize(
    "prior, bridge, reasons",
    [
        (True, False, ["prior_polygon"]),
        (False, True, ["crossing"]),
        (True, True, ["prior_polygon", "crossing"]),
    ],
)
def test_protected_room_explains_actual_collision_without_relaxing_veto(prior, bridge, reasons):
    from test_material import inspect, scene

    from streetops.material import review_alert

    data = scene(inset=True)
    old = data[1].copy()
    _, edits = inspect(data)
    room = edits[0]["polygon"]
    unrelated = [[5, 5], [37, 5], [37, 20], [5, 20]]
    output, records = inspect(
        data,
        protected=[room if prior else unrelated],
        roads=[dict(polygon=room if bridge else unrelated, evidence="bridge over water")],
    )
    (entry,) = records
    assert (old == output).all() and entry["pixels"] == 0
    assert entry["outcome"] == "deck" and entry["protected_by"] == reasons
    alert = review_alert(entry, (1080, 840))
    assert alert["kind"] == "escalation" and alert["suggestion"] == room
    assert ("protected crossing" in alert["description"]) is bridge
    assert ("earlier edit" in alert["description"]) is prior
