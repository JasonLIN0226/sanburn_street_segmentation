"""The generation socket, preflight, recovery and accounting contracts run without API access."""

from __future__ import annotations

import json
import threading
from dataclasses import replace
from io import BytesIO

import httpx
import pytest
from websockets.sync.client import connect
from websockets.sync.server import serve

from streetops.artifacts import submit
from streetops.config import MODEL, USD, Settings
from streetops.continuation import Parent, Unconfirmed, receive
from streetops.metrics import public_job, summary
from streetops.provider import ENDPOINT, Gateway, cost
from streetops.store import Conflict, Store
from streetops.worker import run_one


def completed(inventory, action):
    name = "record_sheet"
    if action == "crop":
        name = "view_source_details"
        args = {
            "regions": [
                {"box": [x, 0, x + 50, 60], "question": "Where does the exit end?"}
                for x in range(4)
            ]
        }
    else:
        args = {
            "observations": [
                dict(inventory["tiles"]["x0_y0"], tile_id="x0_y0" if action != "bad" else "bad")
            ],
            "plan": dict(
                roads=inventory["roads"], exclusions=[], aliases=[], dismissed=[], unresolved=[]
            ),
        }
    obj = {
        "status": "completed",
        "model": MODEL,
        "id": "resp_private_" + action,
        "output": [
            dict(
                type="function_call", name=name, call_id="call_private", arguments=json.dumps(args)
            )
        ],
        "usage": dict(input_tokens=42200, output_tokens=700),
    }
    if action == "no_ids":
        obj.pop("id")
    if action == "no_usage":
        obj.pop("usage")
    return obj


class Socket:
    def __init__(self, inventory, actions):
        self.inventory = inventory
        self.actions = list(actions)
        self.sent = []
        self.closed = 0
        self.events = []

    def send(self, data, *, text):
        assert text and not self.closed and not self.events
        msg = json.loads(data)
        assert msg["type"] == "response.create" and msg["store"] is False
        assert msg["parallel_tool_calls"] is False and msg["service_tier"] == "default"
        self.sent.append(msg)
        action = self.actions.pop(0)
        if action == "send_timeout":
            raise TimeoutError("PRIVATE")
        if action in ("missing", "refusal", "500", "unknown_status", "late_error"):
            code = "previous_response_not_found" if action != "refusal" else "invalid_request"
            if action == "late_error":
                self.events.append({"type": "response.in_progress"})
            self.events.append(
                {
                    "type": "error",
                    "status": {"500": 500, "unknown_status": None}.get(action, 400),
                    "error": {"message": "PRIVATE", "code": code},
                }
            )
        elif action == "lost":
            self.events.append(TimeoutError("PRIVATE"))
        elif action == "broken":
            self.events.append({"type": "response.completed", "response": None})
        elif action == "malformed":
            self.events.append("not-json")
        else:
            obj = completed(self.inventory, action)
            if action != "no_ids":
                self.events.append({"type": "response.created", "response": {"id": obj["id"]}})
            if action == "mismatch":
                obj["id"] = "wrong_response"
            self.events.append({"type": "response.output_item.added"})
            self.events.append(
                {
                    "type": "response.failed" if action == "failed" else "response.completed",
                    "response": obj,
                }
            )

    def recv(self, timeout):
        assert 0 < timeout <= 480
        item = self.events.pop(0)
        if isinstance(item, Exception):
            raise item
        return item if isinstance(item, str) else json.dumps(item)

    def close(self):
        self.closed += 1


class Case:
    def __init__(self, live, scan, inventory):
        self.store = Store(replace(live.settings, compact=True, transport="websocket"))
        self.inventory = inventory
        self.scan = scan
        self.http = []
        self.fallback = []
        self.opens = 0

    def request(self, req):
        assert req.headers["Authorization"] == "Bearer not-a-real-credential"
        self.http.append((str(req.url), json.loads(req.content), len(req.content)))
        if str(req.url) == ENDPOINT + "/input_tokens":
            return httpx.Response(200, json={"input_tokens": 42200})
        assert str(req.url) == ENDPOINT and self.fallback
        return httpx.Response(200, json=completed(self.inventory, self.fallback.pop(0)))

    def gateway(self, store, item):
        return Gateway(store, item, transport=httpx.MockTransport(self.request), dial=self.dial)

    def dial(self):
        self.opens += 1
        if self.ws is None:
            raise OSError("PRIVATE")
        return self.ws

    def run(self, actions, *, fallback=(), cap=USD):
        self.ws = Socket(self.inventory, actions) if actions is not None else None
        self.fallback = list(fallback)
        self.id = submit(
            self.store, BytesIO(self.scan), "Test", "initial", "test", "ws", cap=cap, confirm=True
        )
        return self.resume()

    def resume(self):
        run_one(self.store, self.id, gateway_factory=self.gateway)
        row = public_job(self.store, self.id)
        assert not self.fallback
        if self.ws:
            assert not self.ws.actions and self.ws.closed == 1
        serialized = json.dumps(row)
        for marker in (
            "Bearer",
            "private_",
            "call_private",
            "PRIVATE",
            "base64,",
            "not-a-real-credential",
        ):
            assert marker not in serialized
        return row


@pytest.fixture
def case(live, scan, inventory):
    return Case(live, scan, inventory)


def test_only_four_images_sent_on_second_turn(case):
    row = case.run(["crop", "sheet"])
    assert row["state"] == "review" and row["transport"] == "websocket"
    assert case.opens == 1 and len(case.http) == 1
    assert case.http[0][0].endswith("/input_tokens")
    a, b = case.ws.sent
    assert a["tools"] == b["tools"] and a["tool_choice"] == "required"
    assert a["input"][1]["content"][-1]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert "previous_response_id" not in a and b["previous_response_id"] == "resp_private_crop"
    assert b["tool_choice"]["tools"] == [dict(type="function", name="record_sheet")]
    (item,) = b["input"]
    assert item["type"] == "function_call_output" and item["call_id"] == "call_private"
    assert [p["type"] for p in item["output"]] == ["input_text", "input_image"] * 4
    assert all(p["detail"] == "high" for p in item["output"][1::2])
    assert [json.loads(p["text"])["box"][0] for p in item["output"][::2]] == list(range(4))
    assert row["metrics"]["transport"]["image_occurrences"] == 8  # 2 count + 2 source + 4 crops
    assert row["metrics"]["transport"]["continuations"] == 1
    assert row["metrics"]["transport"]["count_requests"] == 1
    assert summary(case.store)["by_version"][0]["transport"] == "websocket"
    assert row["metrics"]["transport"]["fallbacks"] == 0
    assert row["decision"] is None and row["pending_usd"] == 0
    assert case.store.ledger()["spent"] == 2 * cost(completed(case.inventory, "sheet")["usage"])
    assert [e["data"]["json_bytes"] for e in row["events"] if e["kind"] == "transfer"][
        0
    ] == case.http[0][2]


def test_real_sync_websocket_against_loopback(case):
    frames = []

    def handle(ws):
        for action in ("crop", "sheet"):
            msg = json.loads(ws.recv(timeout=4))
            frames.append(msg)
            ws.send(
                json.dumps(
                    {"type": "response.completed", "response": completed(case.inventory, action)}
                )
            )

    with serve(handle, "127.0.0.1", 0) as server:
        bg = threading.Thread(target=server.serve_forever, daemon=True)
        bg.start()
        port = server.socket.getsockname()[1]
        case.dial = lambda: connect(f"ws://127.0.0.1:{port}", proxy=None, legacy=True)
        try:
            case.id = submit(
                case.store, BytesIO(case.scan), "Loop", "initial", "test", "ws", confirm=True
            )
            assert run_one(case.store, case.id, gateway_factory=case.gateway) == "review"
        finally:
            server.shutdown()
            bg.join(timeout=5)
    assert not bg.is_alive() and len(frames) == 2 and len(case.http) == 1
    assert frames[1]["previous_response_id"] == "resp_private_crop"


def test_single_shot_needs_no_continuation(case):
    row = case.run(["sheet"])
    assert row["state"] == "review" and len(case.ws.sent) == len(case.http) == 1


def test_explicit_missing_parent_falls_back_once_after_recount(case):
    row = case.run(["crop", "missing"], fallback=["sheet"])
    assert row["state"] == "review" and len(case.ws.sent) == 2 and len(case.http) == 3
    assert [e["data"]["status"] for e in row["events"] if e["kind"] == "model"] == [
        "done",
        "refused",
        "done",
    ]
    assert case.store.ledger()["spent"] == 2 * cost(completed(case.inventory, "sheet")["usage"])
    assert row["metrics"]["transport"]["fallbacks"] == 1
    assert "previous_response_id" not in case.http[-1][1]
    assert sum(p["type"] == "input_image" for p in case.http[-1][1]["input"][1]["content"]) == 6


def test_open_failure_before_any_send_is_safe(case):
    row = case.run(None, fallback=["crop", "sheet"])
    assert row["state"] == "review" and case.opens == 1 and len(case.http) == 4
    assert row["pending_usd"] == 0 and not row["metrics"]["transport"]["continuations"]


@pytest.mark.parametrize(
    "action",
    [
        "send_timeout",
        "lost",
        "broken",
        "malformed",
        "no_usage",
        "500",
        "late_error",
        "mismatch",
        "unknown_status",
    ],
)
def test_unknown_after_send_never_auto_retries(case, action):
    row = case.run(["crop", action])
    assert row["state"] == "needs_check" and row["pending_usd"] > 0 and len(case.http) == 1
    assert len(case.ws.sent) == 2
    with pytest.raises(Conflict):
        case.store.control(case.id, "test", "retry")


@pytest.mark.parametrize("action", ["refusal", "failed", "crop"])
def test_reject_unexpected_tool_and_provider_failure(case, action):
    row = case.run(["crop", action])
    assert row["state"] == "failed" and not row["pending_usd"] and len(case.http) == 1
    n = 1 if action == "refusal" else 2
    assert case.store.ledger()["spent"] == n * cost(completed(case.inventory, "sheet")["usage"])


def test_restart_reuses_first_step_and_rebuilds_followup(case):
    row = case.run(["crop", "refusal"])
    assert row["state"] == "failed"
    case.store.control(case.id, "test", "retry")
    case.fallback = ["sheet"]
    row = case.resume()
    assert row["state"] == "review" and case.opens == 1
    assert row["metrics"]["checkpoints_used"] == 1 and len(case.http) == 3
    assert "previous_response_id" not in case.http[-1][1]


@pytest.mark.parametrize("actions", [["bad"], ["crop", "bad"]])
def test_validator_repair_uses_independent_input(case, actions):
    row = case.run(actions, fallback=["sheet"])
    assert row["state"] == "review" and row["metrics"]["rejected_tool_arguments"] == 1
    assert "previous_response_id" not in case.http[-1][1]
    assert "validation_error" in case.http[-1][1]["input"][1]["content"][-1]["text"]


def test_continuation_cap_checked_before_transmission(case):
    row = case.run(["crop"], cap=USD // 2)
    assert row["state"] == "failed" and "limit" in row["error"] and len(case.ws.sent) == 1
    assert not row["pending_usd"] and row["requests"] == 1


def test_timeout_and_config_guard(monkeypatch):
    with pytest.raises(Unconfirmed):
        receive(None, timeout=0)
    monkeypatch.setenv("STREETOPS_TRANSPORT", "other")
    with pytest.raises(ValueError, match="TRANSPORT"):
        Settings.load()


def test_parent_bound_to_original_content():
    original = [{"type": "input_text", "text": "source"}]
    body = dict(
        model=MODEL,
        reasoning={},
        tools=[],
        parallel_tool_calls=False,
        input=[{}, dict(content=original)],
    )
    usage = dict(input_tokens=44, output_tokens=3)
    assert Parent.capture(body, {}, {}, usage) is None
    parent = Parent.capture(body, {"id": "response"}, {"call_id": "id"}, usage)
    with pytest.raises(ValueError, match="detail"):
        parent.followup(body)
    original[0]["text"] = "other sheet"
    with pytest.raises(ValueError, match="Changed"):
        parent.followup(body)


def test_transport_defaults_and_safe_pilot_labels(monkeypatch):
    from streetops.cli import parser
    from streetops.metrics import trial_label

    monkeypatch.delenv("STREETOPS_TRANSPORT", raising=False)
    for command in (["serve"], ["submit", "scan.png", "--name", "n", "--idempotency-key", "k"]):
        assert parser().parse_args(command).transport == "websocket"
        assert parser().parse_args(command + ["--transport", "http"]).transport == "http"
    monkeypatch.setenv("STREETOPS_TRANSPORT", "http")
    assert parser().parse_args(["serve"]).transport == "http"
    assert trial_label({"actor": "pilot", "idem": "ny2-a03-ws"}) == "A03.1"
    assert trial_label({"actor": "test", "idem": "ny2-a03-ws"}) is None
    assert trial_label({"actor": "pilot", "idem": "private"}) is None


@pytest.mark.parametrize(
    ("tiles", "rounds"),
    [(1, 1), (4, 1), (5, 2), (8, 2), (9, 4), (12, 4)],
)
def test_detail_rounds_scale_with_sheet(tiles, rounds):
    from streetops.agent import detail_limit

    assert detail_limit(tiles) == rounds
    for invalid in (0, 13):
        with pytest.raises(ValueError, match="window budget"):
            detail_limit(invalid)


def test_geometry_policy_matches_available_tools():
    from streetops.agent import policy

    compact = policy("compact")
    assert "record_sheet" in compact and "submit_roads" not in compact
    assert "submit_roads" in policy("plan") and "record_sheet" not in policy("plan")
    for text in (compact, policy("plan")):
        assert "entire gap" in text and "printed bank ink alone" in text
        assert "independent street evidence" in text and "panel boundary" in text
        assert "fixed_edges" in text and "N-1" in text


@pytest.fixture
def large_case(case, monkeypatch):
    # Exercise the real compact loop, session, ledger and renderer with a small raster.
    import streetops.agent as agent

    monkeypatch.setattr(agent, "detail_limit", lambda _: 4)
    original = completed

    def scripted(inventory, action):
        if not action.startswith("look"):
            return original(inventory, action)
        i = int(action[-1])
        proposal = original(inventory, "crop")
        proposal["id"] = f"resp_private_{i}"
        call = proposal["output"][0]
        call["call_id"] = f"call_private_{i}"
        regions = json.loads(call["arguments"])["regions"]
        for r in regions:
            r["box"][0] += 10 * i
        call["arguments"] = json.dumps({"regions": regions})
        return proposal

    monkeypatch.setitem(globals(), "completed", scripted)
    return case


def test_four_round_chain_rotates_parent_and_never_resends_tiles(large_case):
    case = large_case
    row = case.run(["look0", "look1", "look2", "look3", "sheet"], cap=2 * USD)
    assert row["state"] == "review" and row["metrics"]["trajectory_pass"]
    assert row["metrics"]["transport"]["continuations"] == 4
    assert len(case.http) == case.opens == 1
    first, *rest = case.ws.sent
    assert len(rest) == 4
    assert [v["data"]["remaining"] for v in row["events"] if v["kind"] == "details"] == [3, 2, 1, 0]
    for i, frame in enumerate(rest):
        assert frame["previous_response_id"] == f"resp_private_{i}"
        assert frame["tools"] == first["tools"]
        assert (frame["tool_choice"] == "required") == (i < 3)
        (out,) = frame["input"]
        assert out["call_id"] == f"call_private_{i}"
        assert len(out["output"]) == 8
        captions = [json.loads(x["text"]) for x in out["output"][::2]]
        assert [x["box"][0] for x in captions] == [10 * i + j for j in range(4)]
        assert all(x["detail_rounds_remaining"] == 3 - i for x in captions)
    assert not row["pending_usd"]


def test_more_rounds_are_optional(large_case):
    row = large_case.run(["look0", "sheet"])
    assert row["state"] == "review" and row["requests"] == 2


def test_duplicate_in_later_round_does_not_send_the_same_crops_twice(large_case):
    row = large_case.run(["look0", "look0"], fallback=["sheet"])
    assert row["state"] == "review" and row["metrics"]["rejected_tool_arguments"] == 1
    assert row["metrics"]["transport"]["continuations"] == 1
    assert len([v for v in row["events"] if v["kind"] == "details"]) == 1
    correction = large_case.http[-1][1]["input"][1]["content"]
    assert "Duplicate detail request" in correction[-1]["text"]
    assert sum(x["type"] == "input_image" for x in correction) == 6


def test_missing_later_parent_rebuilds_all_evidence(large_case):
    row = large_case.run(["look0", "look1", "missing"], fallback=["sheet"], cap=2 * USD)
    assert row["state"] == "review" and not row["pending_usd"]
    fallback = large_case.http[-1][1]
    assert "previous_response_id" not in fallback
    assert sum(t["type"] == "input_image" for t in fallback["input"][1]["content"]) == 10


def test_loss_after_two_rounds_preserves_reservation(large_case):
    row = large_case.run(["look0", "look1", "lost"], cap=2 * USD)
    assert row["state"] == "needs_check" and row["pending_usd"] > 0
    assert len(large_case.http) == 1 and len(large_case.ws.sent) == 3
