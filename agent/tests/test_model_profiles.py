"""Offline coverage of the live profiles. All provider responses are synthetic."""

import base64
import json
from dataclasses import replace
from io import BytesIO

import httpx
import pytest
from PIL import Image

from streetops.agent import VisionAgent, policy
from streetops.artifacts import submit
from streetops.cli import parser
from streetops.config import EFFORTS, MODEL, STRATEGIES, USD, workflow_version
from streetops.metrics import public_job
from streetops.provider import ENDPOINT, Gateway, cost, preflight
from streetops.store import Conflict, Store
from streetops.worker import run_one

ASTRA = "gpt-6.3-astra"


@pytest.mark.parametrize("input_tokens", [8000, 272000, 272001])
def test_buckets_reservations_and_reasoning(input_tokens):
    usage = dict(
        input_tokens=input_tokens,
        output_tokens=3500,
        input_tokens_details=dict(
            cached_tokens=900,
            cache_write_tokens=1500,
            cache_write_tokens_details=dict(ttl_30m_tokens=1100, ttl_12h_tokens=400),
        ),
        output_tokens_details=dict(reasoning_tokens=2800),
    )
    long = input_tokens > 272000
    expected = ((input_tokens - 2400) * 8000 + 900 * 400 + 1100 * 10000 + 400 * 20000) * (
        1 + long
    ) + 3500 * (60000 if long else 40000)
    assert cost(usage, ASTRA) == expected == 4 * cost(usage)
    assert preflight(50000, 8192, ASTRA) == 4 * preflight(50000, 8192)
    for fn in [
        lambda: cost(usage, "unknown"),
        lambda: preflight(100, 42, "unknown"),
        lambda: workflow_version(effort="none"),
    ]:
        with pytest.raises(ValueError):
            fn()


def test_each_strategy_and_effort_gets_a_unique_fingerprint():
    assert len(
        {
            workflow_version(model=m, effort=e, strategy=s)
            for m in [MODEL, ASTRA]
            for e in EFFORTS
            for s in STRATEGIES
        }
    ) == 2 * len(EFFORTS) * len(STRATEGIES)
    assert workflow_version() == workflow_version(model=MODEL, effort="medium", strategy="standard")
    assert len(policy("concise")) < len(policy("compact")) / 2
    assert "Camden" not in policy("concise")


@pytest.mark.parametrize("strategy", ["joint", "concise", "preview"])
def test_12_windows_joint_and_bounded_detail(strategy):
    class Probe:
        def call(self, step, guide, content, tools, limit, *, allowed):
            assert guide == policy("compact" if strategy == "joint" else "concise")
            assert {tool["name"] for tool in tools} == {"view_source_details", "record_sheet"}
            if step == "sheet.0.0":
                assert allowed is None
                assert sum(t["type"] == "input_image" for t in content) == 13
                assert json.loads(content[2]["text"])["detail_rounds_remaining"] == 1
                box = json.loads(content[3]["text"])
                assert box["box"] == [0, 0, 2304, 2304]
                w = 832 if strategy == "preview" else 2304
                assert Image.open(
                    BytesIO(base64.b64decode(content[4]["image_url"].split(",")[1]))
                ).size == (w, w)
                return dict(
                    name="view_source_details",
                    arguments={"regions": [dict(question="Check bank", box=[0, 0, 1250, 1200])]},
                )
            assert step == "sheet.1.0" and allowed == ["record_sheet"]
            assert Image.open(
                BytesIO(base64.b64decode(content[-1]["image_url"].split(",")[1]))
            ).size == (1250, 1200)
            raise StopIteration

    image = Image.new("L", (6450, 7650), 255)
    agent = VisionAgent(image, Probe(), lambda *args: None, lambda: None, strategy=strategy)
    with pytest.raises(StopIteration):
        agent.compact()


@pytest.mark.parametrize("effort", EFFORTS)
def test_live_job_binds_params_prices_and_output_subset(live, scan, inventory, effort):
    store = Store(replace(live.settings, compact=True))

    def create(e):
        return submit(
            store,
            BytesIO(scan),
            "Test",
            "initial",
            "tester",
            "bound",
            model=ASTRA,
            effort=e,
            strategy="concise",
            confirm=True,
        )

    job = create(effort)
    assert create(effort) == job
    with pytest.raises(Conflict):
        create("low" if effort != "low" else "high")
    assert store.job(job)["config"]["workflow"] == workflow_version(
        model=ASTRA, effort=effort, strategy="concise"
    )

    def handler(req):
        body = json.loads(req.content)
        assert body["model"] == ASTRA and body["reasoning"] == dict(effort=effort)
        assert body["input"][0]["content"][0]["text"] == policy("concise")
        if str(req.url) == ENDPOINT + "/input_tokens":
            return httpx.Response(200, json=dict(input_tokens=1250))
        assert str(req.url) == ENDPOINT and not body["store"] and body["service_tier"] == "default"
        assert store.ledger()["pending"] == preflight(1250, 14336, ASTRA)
        args = dict(
            observations=[dict(tile_id="x0_y0", **inventory["tiles"]["x0_y0"])],
            plan=dict(
                roads=inventory["roads"], aliases=[], exclusions=[], unresolved=[], dismissed=[]
            ),
        )
        return httpx.Response(
            200,
            json=dict(
                status="completed",
                model=ASTRA,
                output=[
                    dict(type="function_call", name="record_sheet", arguments=json.dumps(args))
                ],
                usage=dict(
                    input_tokens=1250,
                    output_tokens=1500,
                    output_tokens_details=dict(reasoning_tokens=400),
                ),
            ),
        )

    assert (
        run_one(
            store,
            job,
            gateway_factory=lambda s, j: Gateway(s, j, transport=httpx.MockTransport(handler)),
        )
        == "review"
    )
    j = public_job(store, job)
    assert j["candidate"]["strategy"] == j["strategy"] == "concise"
    assert j["candidate"]["effort"] == j["effort"] == effort
    assert j["metrics"]["reasoning_tokens"] == 400 and j["metrics"]["output_tokens"] == 1500
    assert j["spent_usd"] == pytest.approx((1250 * 8000 + 1500 * 40000) / USD)


def test_reject_bad_profiles_before_submission(live, scan):
    for kwargs in [
        dict(model="other"),
        dict(effort="none"),
        dict(strategy="missing"),
        dict(strategy="concise"),
    ]:
        with pytest.raises(ValueError):
            submit(
                live, BytesIO(scan), "Test", "initial", "tester", "bound", confirm=True, **kwargs
            )
    assert not live.jobs() and not live.ledger()["requests"]
    args = parser().parse_args(["submit", "map.png", "--name", "test", "--idempotency-key", "x"])
    assert (args.model, args.effort, args.strategy, args.mode) == (
        MODEL,
        "medium",
        "standard",
        "replay",
    )
