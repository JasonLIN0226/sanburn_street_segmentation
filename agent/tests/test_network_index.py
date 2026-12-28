"""Synthetic checks for one source index, native geometry and the A34 reviewer."""

import json
from io import BytesIO
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image, ImageDraw

from streetops.artifacts import submit
from streetops.config import MODEL, Settings
from streetops.continuation import Parent
from streetops.contracts import tiles, trim_windows
from streetops.masks import fingerprint
from streetops.metrics import public_job
from streetops.network_index import IndexedGeometryMemory, NetworkIndex, detail_boxes, source_views
from streetops.provider import Gateway, text
from streetops.ranked_review import RankedGeometryMemory
from streetops.store import Store
from streetops.worker import run_one


def example(**kw):
    return dict(dict(spans=[], protected=[], zoom=[]), **kw)


@pytest.mark.parametrize(
    "bad",
    [
        example(spans=[[1, 1, 1, 1]]),
        example(spans=[[0, 0, 80, 98]]),
        example(protected=[[1, 100]]),
        example(zoom=[[-1, 2]]),
        example(zoom=[[0, 0]] * 5),
        example(spans=[[10, 12, 19]]),
        example(zoom=[[0.35, 2]]),
    ],
)
def test_native_index_rejects_invalid_measurements(bad):
    with pytest.raises(ValueError):
        NetworkIndex.model_validate(bad).validate_for((80, 100))


def test_single_vote_for_reverse_measurement_and_retained_order():
    image = Image.new("RGB", (800, 600), "white")
    draw = ImageDraw.Draw(image)
    for y in (80, 200):
        draw.line([2, y, 770, y], fill="black", width=3)
    raw = example(
        spans=[[320, 200, 320, 80], [320, 80, 320, 200], [771, 325, 770, 560]],
        protected=[[4, 8], [4, 8]],
    )
    net = NetworkIndex.model_validate(raw)
    net.validate_for(image.size)
    mem = IndexedGeometryMemory()
    assert mem.record(image, net) == [2, 2, 0]
    assert len(mem.sections) == 2 and mem.protected == {(4, 8)}
    assert mem.review.__func__ is RankedGeometryMemory.review
    assert mem.targets.__func__ is RankedGeometryMemory.targets
    assert not IndexedGeometryMemory().sections


def test_edge_clamping_overlap_and_separate_crops():
    assert detail_boxes([[1, 0], [40, 25], [2500, 39]], (2800, 480)) == [
        [0, 0, 1024, 480],
        [1776, 0, 2800, 480],
    ]
    assert detail_boxes([[50, 20], [1536, 1100]], (2010, 1111)) == [
        [0, 0, 1024, 1024],
        [986, 87, 2010, 1111],
    ]
    assert detail_boxes([], (20, 30)) == []


def test_cover_all_seams_without_double_overview():
    for size in [(241, 317), (4621, 139)]:
        dummy = SimpleNamespace(
            source=Image.new("RGB", size), index=[text("overview")], check=lambda: None
        )
        windows = trim_windows(tiles(*size))
        views = source_views(dummy, windows)
        assert (views[0] == dummy.index[0]) == (len(windows) > 1)
        assert views[-1]["prompt_cache_breakpoint"] == dict(mode="explicit")
        captions = views[1:-1] if len(windows) > 1 else views[:-1]
        coverage = set()
        for cap, photo in zip(captions[::2], captions[1::2], strict=True):
            rec = json.loads(cap["text"])
            x, y, u, v = rec["box"]
            coverage.update(range(x, u))
            assert (y, v) == (0, size[1])
            factor = 2 if size[0] > 1536 else 1
            assert rec["display_wh"] == [
                (u - x + factor - 1) // factor,
                (v - y + factor - 1) // factor,
            ]
            assert photo["type"] == "input_image"
        assert len(coverage) == size[0]


def test_wrong_network_cannot_be_elided():
    body = dict(
        input=[dict(role="developer", content=[]), dict(role="user", content=[])],
        tools=[],
        model=MODEL,
        reasoning={},
        parallel_tool_calls=False,
    )
    initial = example(protected=[[41, 72]])
    call = dict(name="record_network", arguments=json.dumps(initial), call_id="c")
    parent = Parent.capture(body, {"id": "r"}, call, dict(input_tokens=10, output_tokens=10))
    for suffix in [
        [],
        [text(dict(network=initial, phase="index"))],
        [text(dict(network=example(), phase="trace"))],
    ]:
        body["input"][1]["content"] = suffix
        with pytest.raises(ValueError, match="receipt"):
            parent.followup(body)
    assert parent.arguments_digest == fingerprint(initial)
    body["input"][1]["content"] = [text(dict(network=initial, phase="trace", ink_support=[]))]
    result, _ = parent.followup(body)
    assert json.loads(result["input"][0]["output"][0]["text"]) == {
        "phase": "trace",
        "ink_support": [],
    }


@pytest.mark.parametrize("via_socket", [False, True])
def test_fresh_index_then_atlas_then_independent_review(tmp_path, monkeypatch, via_socket):
    monkeypatch.setenv("OPENAI_API_KEY", "fake-offline")
    with pytest.raises(ValueError, match="bank_alignment"):
        Settings(tmp_path, memory="network_index")
    db = Store(
        Settings(
            tmp_path,
            live=True,
            memory="network_index",
            guard="bank_alignment",
            street_policy="evidence",
            transport="websocket" if via_socket else "http",
        )
    )
    db.reuse_survey = lambda *args: pytest.fail("attempted cross-job reuse")
    data = BytesIO()
    Image.new("RGB", (3050, 670), "white").save(data, "PNG")
    data.seek(0)
    job = submit(db, data, "White paper", "initial", "tester", "network-check", confirm=True)
    sent = []
    network = example(zoom=[[480, 12], [470, 16], [2660, 200]], protected=[[212, 210]])

    def reply(payload):
        i = len(sent)
        sent.append(payload)
        if via_socket and i == 1:
            assert payload["previous_response_id"] == "r0"
            parts = payload["input"][0]["output"]
            assert json.loads(parts[0]["text"]) == dict(phase="trace", ink_support=[], details=2)
        else:
            assert "previous_response_id" not in payload
            parts = payload["input"][1]["content"]
            if i == 1:
                assert json.loads(parts[-5]["text"])["network"] == network
        if i == 0:
            assert sum("prompt_cache_breakpoint" in p for p in parts) == 1
            assert payload["prompt_cache_options"]["mode"] == "explicit"
        expected = [3, 2 if via_socket else 5, 1][i]
        assert sum(p["type"] == "input_image" for p in parts) == expected
        if i == 2:
            assert len(payload["tools"]) == 1 and payload["tools"][0]["name"] == "review_geometry"
        args = [
            network,
            dict(roads=[], exclusions=[], unresolved=[]),
            dict(missing="none", excess="none", add=[], remove=[], unresolved=[]),
        ][i]
        return dict(
            model=MODEL,
            id=f"r{i}",
            status="completed",
            usage=dict(input_tokens=1700, output_tokens=85),
            output=[
                dict(
                    type="function_call",
                    name=["record_network", "submit_roads", "review_geometry"][i],
                    arguments=json.dumps(args),
                    call_id=f"c{i}",
                )
            ],
        )

    class Socket:
        def send(self, data, *, text):
            self.response = reply(json.loads(data))

        def recv(self, timeout):
            return json.dumps(dict(type="response.completed", response=self.response))

        def close(self):
            pass

    def http(req):
        if req.url.path.endswith("/input_tokens"):
            return httpx.Response(200, json=dict(input_tokens=1900))
        return httpx.Response(200, json=reply(json.loads(req.content)))

    def build(store, item):
        return Gateway(store, item, transport=httpx.MockTransport(http), dial=Socket)

    assert run_one(db, job, gateway_factory=build) == "review", db.job(job)["error"]
    record = public_job(db, job)
    assert len(sent) == record["requests"] == 3
    assert record["metrics"]["trajectory_pass"] and record["metrics"]["source_coverage"] == 1
    events = {e["kind"]: e["data"] for e in record["events"]}
    assert events["sheet_memory"]["closeups"] == 2
    assert (
        events["geometry_review"]["missing_checked"] and events["geometry_review"]["excess_checked"]
    )
    assert "geometry_checked" in events and "degraded" not in events
