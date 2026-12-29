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
def case(live, scan, inventory, monkeypatch):
    # Exercise the A03 wire protocol on the shared gateway.
    from scripts.a03.agent import VisionAgent

    monkeypatch.setattr("streetops.worker.VisionAgent", VisionAgent)
    return Case(live, scan, inventory)


def test_only_four_images_sent_on_second_turn(case):
    row = case.run(["crop", "sheet"])
    assert row["state"] == "review" and row["transport"] == "websocket"
    assert case.opens == 1 and len(case.http) == 1
    assert case.http[0][0].endswith("/input_tokens")
    a, b = case.ws.sent
    assert a["tools"] == b["tools"] and a["tool_choice"] == "required"
    assert all(
        f["prompt_cache_options"] == {"mode": "explicit", "ttl": "30m"} for f in case.ws.sent
    )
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
def test_validator_repair_stays_bound_to_the_last_call(case, actions):
    row = case.run([*actions, "sheet"])
    assert row["state"] == "review" and row["metrics"]["rejected_tool_arguments"] == 1
    assert len(case.http) == 1 and row["metrics"]["transport"]["fallbacks"] == 0
    repair = case.ws.sent[-1]
    assert repair["previous_response_id"] == "resp_private_bad"
    (receipt,) = repair["input"][0]["output"]
    assert receipt["type"] == "input_text" and "validation_error" in receipt["text"]
    assert "previous_attempt" not in receipt["text"]


def test_validator_repair_after_missing_parent_keeps_original_proposal(case):
    row = case.run(["bad", "missing"], fallback=["sheet"])
    assert row["state"] == "review" and len(case.http) == 3
    message = case.http[-1][1]
    assert "previous_response_id" not in message
    receipt = json.loads(message["input"][1]["content"][-1]["text"])
    assert "validation_error" in receipt and "previous_attempt" in receipt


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
    [(1, 1), (4, 1), (5, 2), (8, 2), (9, 5), (12, 5)],
)
def test_detail_rounds_scale_with_sheet(tiles, rounds):
    from scripts.a03.agent import detail_limit

    assert detail_limit(tiles) == rounds
    for invalid in (0, 13):
        with pytest.raises(ValueError, match="window budget"):
            detail_limit(invalid)


def test_geometry_policy_matches_available_tools():
    from scripts.a03.agent import policy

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
    import scripts.a03.agent as agent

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
    row = large_case.run(["look0", "look0", "look1", "sheet"], cap=2 * USD)
    assert row["state"] == "review" and row["metrics"]["rejected_tool_arguments"] == 1
    assert row["metrics"]["transport"]["continuations"] == 3
    assert len([v for v in row["events"] if v["kind"] == "details"]) == 2
    correction = large_case.ws.sent[2]["input"][0]["output"]
    assert len(correction) == 1 and "Duplicate detail request" in correction[0]["text"]
    assert len(large_case.http) == 1
    assert large_case.ws.sent[3]["previous_response_id"] == "resp_private_1"
    assert len(large_case.ws.sent[3]["input"][0]["output"]) == 8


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


@pytest.mark.parametrize(
    ("w", "h"),
    [(469, 2590), (2115, 2470), (2770, 788), (375, 2480), (1865, 2610), (615, 2360), (2304, 2304)],
)
def test_narrow_overshoot_preserves_extent_at_bounded_resolution(w, h):
    from streetops.contracts import detail_size

    box = [17, 20, w + 17, h + 20]
    width, height = detail_size(box, (6000, 8150))
    assert max(width, height) == 2304
    assert abs(w * height - h * width) <= max(w, h) / 2
    assert box == [17, 20, w + 17, h + 20]


@pytest.mark.parametrize(
    "box",
    [[0, 0, 2600, 2600], [2, 3, 3075, 4], [1, 1, 2307, 2307], [-1, 0, 10, 10], [1, 1, 11, 8301]],
)
def test_detail_limits_are_enforced_before_crop(box):
    from streetops.contracts import detail_size

    with pytest.raises(ValueError):
        detail_size(box, (6000, 8150))


@pytest.fixture
def grouped_case(case, monkeypatch):
    from scripts.a03 import agent
    from streetops import artifacts, contracts, metrics

    windows = contracts.tiles(180, 120, 60, 20)
    assert len(windows) == 12
    for mod in (agent, artifacts, contracts, metrics):
        monkeypatch.setattr(mod, "tiles", lambda w, h: windows)
    original = completed

    def scripted(inv, action):
        if action.startswith("zoom"):
            idx = int(action[-1])
            obj = original(inv, "crop")
            obj["id"] = f"resp_zoom{idx}"
            tool = obj["output"][0]
            tool["call_id"] = f"call_zoom{idx}"
            args = json.loads(tool["arguments"])
            for region in args["regions"]:
                region["box"][0] += 5 * idx
            tool["arguments"] = json.dumps(args)
            return obj
        if action.startswith("batch"):
            idx = int(action[-1])
            group = windows[idx * 4 : idx * 4 + 4]
            observations = []
            for item in group:
                x, y = item["box"][:2]
                observations.append(
                    dict(
                        tile_id=item["id"],
                        roads=["oak"],
                        observation=f"Street bank at [{x + 1},{y + 1}]",
                        edge="Local frontage.",
                        nonroad="None.",
                    )
                )
            if action.startswith("batch-bad"):
                observations[0]["observation"] = "See image"
            name = "record_source_batch"
            args = {"observations": observations}
        elif action == "plan":
            name = "submit_roads"
            roads = []
            for road in inv["roads"]:
                item = dict(road)
                fixed = item.pop("fixed_edges")
                item["polygon"] = [
                    {"fixed_from": v} if i in fixed else v for i, v in enumerate(road["polygon"])
                ]
                roads.append(item)
            args = dict(roads=roads, exclusions=[], aliases=[], dismissed=[], unresolved=[])
        else:
            return original(inv, action)
        obj = original(inv, "sheet")
        obj.update(id=f"resp_{action}")
        obj["output"][0].update(name=name, arguments=json.dumps(args), call_id=f"call_{action}")
        return obj

    monkeypatch.setitem(globals(), "completed", scripted)
    return case


def test_grouped_chain_keeps_all_source_evidence_and_only_adds_unseen_images(grouped_case):
    case = grouped_case
    row = case.run(["batch0", "batch1", "batch2", "crop", "plan"], cap=2 * USD)
    assert row["state"] == "review" and row["metrics"]["trajectory_pass"]
    assert row["metrics"]["source_coverage"] == 1 and len(case.http) == 1
    assert [
        e["data"]["images"]
        for e in row["events"]
        if e["kind"] == "transfer" and e["data"]["phase"] == "generate"
    ] == [5, 4, 4, 0, 4]
    first, *frames = case.ws.sent
    assert all(
        f["prompt_cache_options"] == {"mode": "implicit", "ttl": "30m"} for f in case.ws.sent
    )
    assert first["input"][1]["content"][-1]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert all(f["tools"] == first["tools"] for f in frames)
    assert {t["name"] for t in first["tools"]} == {
        "record_source_batch",
        "view_source_details",
        "submit_roads",
    }
    for i, frame in enumerate(frames[:3]):
        assert frame["previous_response_id"] == f"resp_batch{i}"
        (output,) = frame["input"]
        assert output["call_id"] == f"call_batch{i}"
        receipt = json.loads(output["output"][0]["text"])
        assert receipt["batch_receipt"] == i + 1 and len(receipt["recorded_tiles"]) == 4
        assert "saved_observations" not in receipt
    for frame in case.ws.sent[:3]:
        assert [t["name"] for t in frame["tool_choice"]["tools"]] == ["record_source_batch"]
    assert [t["name"] for t in frames[2]["tool_choice"]["tools"]] == [
        "submit_roads",
        "view_source_details",
    ]


def test_grouped_read_repair_is_text_only_then_next_batch_resumes(grouped_case):
    case = grouped_case
    row = case.run(["batch-bad0", "batch0", "batch1", "batch2", "plan"], cap=2 * USD)
    assert row["state"] == "review" and row["metrics"]["rejected_tool_arguments"] == 1
    assert len(case.http) == 1
    (err,) = case.ws.sent[1]["input"][0]["output"]
    assert "native [x,y]" in json.loads(err["text"])["validation_error"]
    assert case.ws.sent[2]["previous_response_id"] == "resp_batch0"
    assert len(case.ws.sent[2]["input"][0]["output"]) == 9


def test_grouped_fallback_rebuilds_photos_and_notes(grouped_case):
    case = grouped_case
    row = case.run(["batch0", "batch1", "batch2", "missing"], fallback=["plan"], cap=2 * USD)
    assert row["state"] == "review" and row["metrics"]["trajectory_pass"]
    request = case.http[-1][1]
    assert "previous_response_id" not in request
    items = request["input"][1]["content"]
    assert sum(t["type"] == "input_image" for t in items) == 13
    receipts = [
        json.loads(t["text"])
        for t in items
        if t["type"] == "input_text" and "saved_observations" in t["text"]
    ]
    assert [len(v["saved_observations"]) for v in receipts] == [4, 4, 4]


def test_repair_must_target_the_actual_rejected_call():
    body = dict(
        model=MODEL, reasoning={}, tools=[], parallel_tool_calls=False, input=[{}, dict(content=[])]
    )
    call = dict(call_id="orig", name="record_sheet", arguments='{"k":1}')
    parent = Parent.capture(body, {"id": "r"}, call, dict(input_tokens=100, output_tokens=7))
    with pytest.raises(ValueError, match="final plan"):
        parent.followup(body)
    with pytest.raises(ValueError, match="receipt"):
        parent.followup(body, repair=True)
    fake = dict(validation_error="x", previous_attempt={"k": 2}, instruction="retry")
    body["input"][1]["content"].append(dict(type="input_text", text=json.dumps(fake)))
    with pytest.raises(ValueError, match="last tool"):
        parent.followup(body, repair=True)


def test_grouped_tool_and_bank_requirements():
    from scripts.a03.agent import policy
    from streetops.contracts import Batch, check_batch

    guide = policy("grouped")
    assert "record_sheet" not in guide
    for part in (
        "record_source_batch",
        "submit_roads",
        "actual [x,y]",
        "both",
        "same nearby mapped edge",
        "separate panel",
        "unbounded apron",
    ):
        assert part in guide
    window = [{"id": "x500_y240", "box": [500, 240, 1320, 460]}]
    data = dict(
        tile_id="x500_y240",
        roads=["Oak"],
        observation="(404,276) [1320,365]",
        edge="No exits.",
        nonroad="Yard.",
    )
    with pytest.raises(ValueError, match="native"):
        check_batch(Batch(observations=[data]), window)
    check_batch(Batch(observations=[dict(data, observation="A bank near [1230,365]")]), window)
    check_batch(Batch(observations=[dict(data, roads=[], observation="Empty paper.")]), window)


def test_grouped_repair_and_next_crops_are_bound_to_replacement(grouped_case):
    case = grouped_case
    row = case.run(["batch0", "batch1", "batch-bad2", "batch2", "crop", "plan"], cap=2 * USD)
    assert row["state"] == "review" and row["metrics"]["transport"]["continuations"] == 5
    assert case.ws.sent[4]["previous_response_id"] == "resp_batch2"
    assert case.ws.sent[5]["previous_response_id"] == "resp_private_crop"
    assert len(case.http) == 1


def test_lost_parent_on_correction_preserves_unknown_charge(grouped_case):
    case = grouped_case
    row = case.run(["batch-bad0", "lost"], cap=2 * USD)
    assert row["state"] == "needs_check" and row["pending_usd"] > 0
    assert len(case.http) == 1 and len(case.ws.sent) == 2


def test_fifth_grouped_round_can_answer_a_new_question_without_resending_source(grouped_case):
    actions = ["batch0", "batch1", "batch2", *[f"zoom{i}" for i in range(5)], "plan"]
    row = grouped_case.run(actions, cap=2 * USD)
    assert row["state"] == "review" and row["metrics"]["trajectory_pass"]
    assert row["metrics"]["transport"]["continuations"] == 8
    assert len(grouped_case.http) == 1 and len(grouped_case.ws.sent) == 9
    assert [e["data"]["remaining"] for e in row["events"] if e["kind"] == "details"] == [
        4,
        3,
        2,
        1,
        0,
    ]
    last = grouped_case.ws.sent[-1]
    assert [v["name"] for v in last["tool_choice"]["tools"]] == ["submit_roads"]
    assert last["previous_response_id"] == "resp_zoom4"
    assert len(last["input"][0]["output"]) == 8


def test_source_first_registers_notes_then_sends_only_new_pixels(
    live, scan, inventory, monkeypatch
):
    case = Case(live, scan, inventory)
    case.store = Store(
        replace(
            case.store.settings,
            source_first=True,
            street_policy="evidence",
            memory="confirmed_corridors",
            guard="bank_alignment",
        )
    )
    original = completed

    def response(inv, action):
        data = original(inv, action)
        call = data["output"][0]
        if action != "crop":
            body = json.loads(call["arguments"])
            if action == "notes":
                call.update(
                    name="record_source_batch",
                    arguments=json.dumps({"observations": body["observations"]}),
                )
            else:
                call.update(name="submit_roads", arguments=json.dumps(body["plan"]))
        return data

    monkeypatch.setitem(Socket.send.__globals__, "completed", response)
    row = case.run(["notes", "crop", "final"], cap=2 * USD)
    config = case.store.job(case.id)["config"]
    assert config["route"] == "source_v2" and not config["surface"]
    assert not {"memory", "guard", "trim_overlap"}.intersection(config)
    assert row["state"] == "review" and row["metrics"]["trajectory_pass"]
    assert row["metrics"]["source_coverage"] == 1
    assert [
        json.dumps(request["input"]).count("data:image/png;base64,") for request in case.ws.sent
    ] == [2, 0, 4]
    assert len(case.http) == 1
    assert all("previous_response_id" in msg for msg in case.ws.sent[1:])


@pytest.mark.parametrize("fallback", [False, True])
def test_survey_geometry_uses_parent_or_recovers_from_same_sheet(
    live, scan, inventory, monkeypatch, fallback
):
    case = Case(live, scan, inventory)
    case.store = Store(replace(case.store.settings, survey_geometry=True))
    original = completed
    mark = dict(
        id="oak",
        bank_a=[[0, 40], [179, 40]],
        bank_b=[[0, 80], [179, 80]],
        check_box=[10, 2, 44, 55],
    )

    def response(inv, action):
        obj = original(inv, action)
        call = obj["output"][0]
        if action == "notes":
            notes = json.loads(call["arguments"])["observations"]
            notes[0]["roads"] = [mark]
            call.update(name="record_source_batch", arguments=json.dumps({"observations": notes}))
        elif action == "final":
            call.update(
                name="submit_roads", arguments=json.dumps(json.loads(call["arguments"])["plan"])
            )
        return obj

    monkeypatch.setitem(Socket.send.__globals__, "completed", response)
    row = case.run(
        ["notes", "missing"] if fallback else ["notes", "crop", "final"],
        fallback=["crop", "final"] if fallback else [],
        cap=2 * USD,
    )
    assert row["state"] == "review" and row["route"] == "source_v21"
    assert row["metrics"]["trajectory_pass"]
    received = case.ws.sent[1]
    assert [t["name"] for t in received["tool_choice"]["tools"]] == ["view_source_details"]
    addition = received["input"][0]["output"]
    assert len(addition) == 1
    data = json.loads(addition[0]["text"])
    assert data["pending_checks"] == [dict(roads=["oak"], box=mark["check_box"])]
    assert "saved_observations" not in data
    if fallback:
        retried = next(b for url, b, _ in case.http if url == ENDPOINT)
        assert "previous_response_id" not in retried
        receipt = json.loads(retried["input"][1]["content"][-1]["text"])
        assert receipt["saved_observations"][0]["roads"] == [mark]
    else:
        assert [json.dumps(q["input"]).count("data:image/png;base64,") for q in case.ws.sent] == [
            2,
            0,
            4,
        ]
        assert all(q["tools"] == case.ws.sent[0]["tools"] for q in case.ws.sent)
        assert len(case.http) == 1 and case.opens == 1
