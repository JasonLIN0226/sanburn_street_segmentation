"""No credentials, metered calls, or remote services are needed."""

import json
from io import BytesIO

import httpx
import pytest
from jsonschema import Draft202012Validator

from streetops.agent import TOOLBOX
from streetops.artifacts import submit
from streetops.config import MODEL, USD
from streetops.contracts import function_tool
from streetops.metrics import public_job
from streetops.provider import ENDPOINT, Gateway, cost, preflight
from streetops.store import Conflict, Limit
from streetops.worker import run_one


def usage():
    return dict(
        input_tokens=4400,
        output_tokens=1250,
        input_tokens_details=dict(
            cached_tokens=1000,
            cache_write_tokens=300,
            cache_write_tokens_details=dict(ttl_30m_tokens=200, ttl_12h_tokens=100),
        ),
    )


def amount():
    return 3100 * 2000 + 1000 * 100 + 200 * 2500 + 100 * 5000 + 1250 * 10000


def test_tariff_and_reservation():
    assert cost(usage()) == amount()
    assert cost({"input_tokens": 3, "output_tokens": 6}) == 66000
    assert (
        cost(
            {
                "input_tokens": 3,
                "output_tokens": 0,
                "input_tokens_details": {"cache_write_tokens": 2},
            }
        )
        == 12000
    )
    assert cost({"input_tokens": 300000, "output_tokens": 1}) == 300000 * 4000 + 15000
    with pytest.raises(ValueError):
        cost(usage() | {"input_tokens": 10})
    with pytest.raises(ValueError):
        cost(usage() | {"output_tokens": True})
    with pytest.raises(Limit):
        preflight(270000, 512)
    with pytest.raises(Limit):
        preflight(2, 33000)
    assert amount() < preflight(4400, 1250)


@pytest.mark.parametrize("name", list(TOOLBOX))
def test_strict_function_schemas(name):
    tool = function_tool(name, *TOOLBOX[name])
    assert tool["strict"]
    Draft202012Validator.check_schema(tool["parameters"])

    def visit(obj):
        if isinstance(obj, dict):
            if obj.get("type") == "object":
                assert set(obj["properties"]) == set(obj["required"])
                assert obj["additionalProperties"] is False
            for x in obj.values():
                visit(x)
        elif isinstance(obj, list):
            for x in obj:
                visit(x)

    visit(tool["parameters"])


class Simulator:
    def __init__(self, inventory, script):
        self.inv = inventory
        self.script = list(script)
        self.bodies = []
        self.paid = []
        self.counted = []

    def respond(self, req):
        assert req.headers["Authorization"] == "Bearer not-a-real-credential"
        assert req.method == "POST"
        body = json.loads(req.content)
        assert body["model"] == MODEL
        choice = body["tool_choice"]
        assert choice == "required" or (
            choice["type"] == "allowed_tools" and choice["mode"] == "required"
        )
        assert body["parallel_tool_calls"] is False
        assert (
            "labelme" not in json.dumps(body["input"][1])
            and "grade_manifest" not in req.content.decode()
        )
        if str(req.url) == ENDPOINT + "/input_tokens":
            self.counted.append(body)
            if self.script and self.script[0] == "count_failed":
                self.script.pop(0)
                return httpx.Response(400, json={"error": {"param": "invalid_parameter"}})
            return httpx.Response(200, json={"input_tokens": 4400})
        assert str(req.url) == ENDPOINT and body["store"] is False
        assert body["service_tier"] == "default" and 0 < body["max_output_tokens"] <= 32768
        assert body["prompt_cache_options"] == dict(mode="explicit", ttl="30m")
        assert self.counted[-1]["input"][0] == body["input"][0]
        assert self.counted[-1]["input"][1]["content"] == [
            {k: v for k, v in part.items() if k != "prompt_cache_breakpoint"}
            for part in body["input"][1]["content"]
        ]
        assert self.counted[-1]["tools"] == body["tools"]
        assert req.headers["X-Client-Request-Id"] not in self.paid
        self.bodies.append(body)
        self.paid.append(req.headers["X-Client-Request-Id"])
        action = self.script.pop(0)
        if action == "429":
            return httpx.Response(429, json={"error": {"code": "rate_limit_exceeded"}})
        if action == "quota":
            return httpx.Response(429, json={"error": {"code": "insufficient_quota"}})
        if action == "lost":
            raise httpx.ReadTimeout("Private traceback sample sk-should-not-appear")
        if action == "5xx":
            return httpx.Response(502, text="sk-should-not-appear")
        tile = "x0_y0"
        if action in ("read", "missing"):
            name = "record_source_batch"
            data = {
                "observations": [
                    {**self.inv["tiles"][tile], "tile_id": tile if action == "read" else "unknown"}
                ]
            }
        elif action == "survey":
            name, data = "remember_map", dict(landmarks=[], regions=[])
        elif action == "trace":
            from conftest import as_sketch

            name, data = "trace_map", as_sketch(self.inv)
        elif action in {"sheet", "bad_sheet"}:
            name = "record_sheet"
            data = {
                "observations": [
                    {**self.inv["tiles"][tile], "tile_id": tile if action == "sheet" else "unknown"}
                ],
                "plan": dict(
                    roads=self.inv["roads"], exclusions=[], unresolved=[], aliases=[], dismissed=[]
                ),
            }
        elif action == "crop":
            name = "view_source_details"
            data = {"regions": [dict(box=[0, 0, 50, 60], question="Street exit?")]}
        elif action == "plan":
            name = "submit_roads"
            data = dict(
                roads=self.inv["roads"], exclusions=[], unresolved=[], aliases=[], dismissed=[]
            )
        elif action == "tile":
            name = "record_review_batch"
            data = {"reviews": [dict(tile_id=tile, observation="matches", issues=[])]}
        elif action in {"retain", "revise", "escalate", "bad_exit"}:
            name = "review_sheet"
            data = dict(
                observation="look here",
                corners=dict.fromkeys(
                    ["northwest", "northeast", "southwest", "southeast"], "Map border"
                ),
                exits=[
                    dict(road_id="oak", exit_id=i, status="labelled", evidence="Full width")
                    for i in ["w", "e"]
                ],
                issues=[],
                action=action if action != "bad_exit" else "retain",
            )
            if action == "bad_exit":
                data["exits"].pop()
        else:
            name = "run_command"
            data = {"cmd": "should never run"}
        if name in TOOLBOX:
            tool = next(t for t in body["tools"] if t["name"] == name)
            Draft202012Validator(tool["parameters"]).validate(data)
        obj = {
            "model": MODEL,
            "usage": usage(),
            "status": "completed",
            "service_tier": "default",
            "output": [dict(type="function_call", name=name, arguments=json.dumps(data))],
        }
        if action == "incomplete":
            obj["status"] = "incomplete"
        if action == "unknown":
            obj.pop("usage")
        if action == "other_tier":
            obj["service_tier"] = "priority"
        if action == "repeated":
            obj["output"] *= 2
        return httpx.Response(200, json=obj)

    def gateway(self, store, item):
        return Gateway(store, item, transport=httpx.MockTransport(self.respond))


def run(live, scan, inventory, script, mode="initial", cap=None):
    job = submit(live, BytesIO(scan), "Mock", mode, "test", "run", confirm=True, cap=cap)
    sim = Simulator(inventory, script)
    run_one(live, job, gateway_factory=sim.gateway)
    data = public_job(live, job)
    assert "not-a-real-credential" not in json.dumps(data)
    assert "sk-should-not-appear" not in json.dumps(data)
    assert "base64," not in json.dumps(data)
    assert not sim.script
    return sim, data


@pytest.mark.parametrize(
    "mode,script",
    [
        ("initial", ["read", "plan"]),
        ("initial", ["missing", "read", "crop", "plan"]),
        ("max", ["read", "plan", "tile", "bad_exit", "retain"]),
        ("max", ["read", "plan", "tile", "revise", "plan", "tile", "retain"]),
        ("max", ["read", "plan", "tile", "escalate"]),
        ("max", ["read", *(["plan", "tile", "revise"] * 3)]),
    ],
)
def test_live_contract_and_revision_limit(live, scan, inventory, mode, script):
    sim, data = run(live, scan, inventory, script, mode)
    assert data["state"] == "review", data["error"]
    assert len(sim.paid) == len(script) == len(sim.counted)
    assert data["spent_usd"] == len(script) * amount() / USD
    assert live.ledger()["pending"] == 0
    assert data["candidate"]["review_origin"] == mode and data["decision"] is None
    m = data["metrics"]
    assert m["input_tokens"] == 4400 * len(script)
    assert m["source_coverage"] == 1 and m["trajectory_pass"]
    assert m["review_coverage"] == (1 if mode == "max" else None)
    assert m["rejected_tool_arguments"] == sum(i in {"missing", "bad_exit"} for i in script)
    if script[-1] in {"escalate", "revise"}:
        assert data["candidate"]["alerts"][-1]["kind"] == "escalation"


@pytest.mark.parametrize(
    "script",
    [
        ["missing", "missing"],
        ["count_failed"],
        ["quota"],
        ["incomplete"],
        ["repeated"],
        ["forbidden"],
        ["read", "crop", "crop", "crop"],
    ],
)
def test_stop_with_bounded_errors(live, scan, inventory, script):
    sim, data = run(live, scan, inventory, script)
    assert data["state"] == "failed" and data["pending_usd"] == 0 and not data["revision"]
    expected = 0 if script[0] in ["count_failed", "quota"] else amount() * len(sim.paid)
    assert data["spent_usd"] == expected / USD


@pytest.mark.parametrize("failure", ["lost", "unknown", "5xx", "other_tier"])
def test_ambiguous_holds(live, scan, inventory, failure):
    sim, data = run(live, scan, inventory, ["read", failure])
    assert data["state"] == "needs_check"
    assert len(sim.paid) == 2 and data["spent_usd"] == amount() / USD
    assert data["pending_usd"] == preflight(4400, 24576) / USD
    with pytest.raises(Conflict):
        live.control(data["id"], "operator", "retry")
    live.reconcile(sim.paid[-1], "operator", 0, "confirmed-not-charged")
    assert not live.ledger()["pending"] and live.job(data["id"])["state"] == "failed"
    with pytest.raises(Conflict):
        live.reconcile(sim.paid[-1], "operator", 0, "second")
    live.control(data["id"], "operator", "retry")
    # Acknowledging a charge does not bypass the provider cooldown.
    if failure in ("lost", "5xx"):
        assert live.claim(data["id"]) is None
        with live.connection(True) as con:
            con.execute("UPDATE provider_gate SET until=0")
    sim.script = ["plan"]
    assert run_one(live, data["id"], gateway_factory=sim.gateway) == "review"
    assert len(sim.paid) == 3
    assert public_job(live, data["id"])["metrics"]["checkpoints_used"] == 1


def test_small_budget_prevents_inference(live, scan, inventory):
    sim, data = run(live, scan, inventory, ["read"], cap=USD // 8)
    assert data["state"] == "failed" and len(sim.paid) == 1 and len(sim.counted) == 2
    assert live.ledger()["spent"] == amount()
    assert "limit" in data["error"]


@pytest.mark.parametrize("steps", [["sheet"], ["crop", "sheet"], ["bad_sheet", "sheet"]])
def test_compact_observations_and_plan(trial_store, scan, inventory, steps):
    sim, data = run(trial_store, scan, inventory, steps)
    assert data["state"] == "review" and data["candidate"]["route"] == "compact"
    assert data["metrics"]["trajectory_pass"] and data["metrics"]["source_coverage"] == 1
    assert data["metrics"]["rejected_tool_arguments"] == int("bad_sheet" in steps)


@pytest.fixture
def trial_store(live, monkeypatch):
    from scripts.a03.agent import VisionAgent

    monkeypatch.setattr("streetops.worker.VisionAgent", VisionAgent)
    from dataclasses import replace

    from streetops.store import Store

    return Store(replace(live.settings, compact=True))


def test_exit_diagnostic_does_not_change_pixels(inventory):
    import numpy as np
    from PIL import Image

    from streetops.render import render

    image = Image.new("RGB", (180, 120), "white")
    a, flags1, _ = render(image, inventory)
    inventory["roads"][0]["exits"][0]["endpoints"] = [[0, 40], [179, 40]]
    b, flags2, _ = render(image, inventory)
    assert np.array_equal(a, b)
    assert not any(x["kind"] == "exit" for x in flags1)
    assert any(x["kind"] == "exit" and x["length_px"] == 179 for x in flags2)


def test_shared_image_prefix_and_scoped_tools(trial_store, scan, inventory):
    sim, data = run(trial_store, scan, inventory, ["crop", "sheet"])
    assert data["state"] == "review"
    first, second = sim.bodies
    assert first["tools"] == second["tools"]
    assert first["tool_choice"] == "required"
    assert second["tool_choice"] == {
        "type": "allowed_tools",
        "mode": "required",
        "tools": [{"type": "function", "name": "record_sheet"}],
    }
    parts = first["input"][1]["content"]
    assert parts[-1].get("prompt_cache_breakpoint") == {"mode": "explicit"}
    assert parts == second["input"][1]["content"][: len(parts)]
    assert all("prompt_cache_breakpoint" not in json.dumps(x) for x in sim.counted)


def test_out_of_scope_registered_tool_is_stopped(trial_store, scan, inventory):
    sim, data = run(trial_store, scan, inventory, ["crop", "crop"])
    assert data["state"] == "failed"
    assert len(sim.paid) == 2
    assert trial_store.ledger()["spent"] == 2 * amount()
    assert not trial_store.ledger()["pending"]


def test_recovery_drill_reuses_checked_steps_after_process_exit(live, scan, inventory):
    from dataclasses import replace

    from streetops.store import Store

    trial_store = Store(replace(live.settings, compact=True))
    from scripts.checkpoint_drill import exercise

    _, data = run(trial_store, scan, inventory, ["survey", "trace"])
    job = data["id"]
    seal = trial_store.revision(job, 1)["manifest"]
    original = trial_store.ledger(), trial_store.events(job)
    result = exercise(trial_store.root, job, seal)
    assert result["saved_checkpoints"] == 2
    assert (
        result["new_generation_requests"]
        == result["new_count_requests"]
        == result["new_reservations"]
        == 0
    )
    assert result["process_attempts"] == 2
    assert result["drafts_published"] == result["recognized_lease_expiries"] == 1
    assert result["approval"] is None and "labelme.json" in result["byte_identical"]
    assert original == (trial_store.ledger(), trial_store.events(job))
    with pytest.raises(ValueError, match="matching"):
        exercise(trial_store.root, job, "0" * 64)
    with trial_store.connection(True) as con:
        con.execute("UPDATE calls SET signature=? WHERE job=?", ("0" * 64, job))
    with pytest.raises(RuntimeError, match="Unexpected crash status"):
        exercise(trial_store.root, job, seal)
    assert original == (trial_store.ledger(), trial_store.events(job))
