"""Synthetic cross sections and tool receipts. No scans, keys or label lookups."""

import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from streetops.agent import VisionAgent
from streetops.config import Settings
from streetops.geometry_memory import GeometryMemory, SectionBatch
from streetops.provider import ProviderFailure
from streetops.render import render
from streetops.store import Limit


def note(tile="x0_y0"):
    return dict(
        tile_id=tile,
        roads=["main", "branch"],
        sections=[
            dict(road_id="main", a=[80, 500], b=[80, 740]),
            dict(road_id="branch", a=[380, 320], b=[500, 320]),
        ],
        protected=[[1280, 560]],
        observation="Through road and a side street.",
        nonroad="Enclosed shop.",
        edge="Two exits.",
    )


def scan():
    source = Image.new("RGB", (1600, 1200), "ivory")
    pen = ImageDraw.Draw(source)
    pen.rectangle((0, 500, 1599, 740), outline="black", width=3)
    pen.rectangle((380, 240, 500, 560), outline="black", width=3)
    pen.rectangle((1200, 450, 1370, 620), fill="coral", outline="black", width=3)
    return source


def rectangle(a, b, x, y):
    return [[a, b], [x, b], [x, y], [a, y]]


def tool(name, **arguments):
    return dict(name=name, arguments=arguments)


def submission():
    street = dict(
        id="main",
        name="Main",
        evidence="Both banks.",
        continuation="Across sheet.",
        polygon=rectangle(0, 500, 1599, 740),
        obstacles=[],
        exits=[],
        radius=0,
    )
    return tool(
        "submit_roads",
        roads=[street],
        exclusions=[],
        unresolved=[],
        aliases=[],
        dismissed=[dict(id="branch", evidence="Uncertain gap.", box=[355, 240, 505, 495])],
    )


def edit(target, polygon):
    return dict(target=target, name="local", evidence="Printed banks and wall.", polygon=polygon)


def run_case(case):
    events = []
    steps = []

    class Calls:
        def call(self, step, guide, content, tools, cap, **opts):
            steps.append(step)
            if step == "sheet.0.0":
                assert opts["allowed"] == ["record_source_batch"]
                assert json.loads(content[2]["text"])["required_ids"] == ["x0_y0"]
                return tool("record_source_batch", observations=[note()])
            if step == "sheet.1.0":
                header = json.loads(content[-1]["text"])
                assert header["saved_observations"] == [note()]
                assert header["ink_support_by_section"] == {"x0_y0": [2, 2]}
                assert "view_source_details" in opts["allowed"]
                return tool(
                    "view_source_details",
                    regions=[dict(box=[250, 200, 550, 580], question="Mouth")],
                )
            if step == "sheet.2.0":
                assert opts["allowed"] == ["submit_roads"]
                assert json.loads(content[-2]["text"])["box"] == [250, 200, 550, 580]
                return submission()
            if case == "reopen":
                if step == "geometry_review.0":
                    assert tools[1]["name"] == "inspect_discrepancy"
                    return tool("inspect_discrepancy", missing=[900, 215], excess=None)
                targets = json.loads(content[0]["text"])["targets"]
                assert len(tools) == 1 and targets[-1]["check"] == "overview"
                assert targets[-1]["target"] == 3 and targets[-1]["action"] == "add"
                return tool(
                    "review_geometry",
                    missing="Unclear",
                    excess="Checked",
                    add=[],
                    remove=[],
                    unresolved=[],
                )
            assert step == "geometry_review.0"
            assert tools[0]["name"] == "review_geometry"
            targets = json.loads(content[0]["text"])["targets"]
            assert [q["action"] for q in targets] == ["add", "remove"]
            assert [q["check"] for q in targets] == ["cross_section", "protected_interior"]
            assert sum(part["type"] == "input_image" for part in content) == 4
            if case == "budget":
                raise Limit
            if case == "unknown":
                raise ProviderFailure
            add = [edit(1, rectangle(380, 240, 500, 552))]
            remove = [edit(2, rectangle(1200, 455, 1370, 620))]
            if case == "sever":
                remove = [edit(2, rectangle(1200, 470, 1370, 780))]
            if case == "reversed":
                add, remove = remove, add
            if case == "abstain":
                add, remove = [], []
            return tool(
                "review_geometry",
                missing="Opening checked",
                excess="Shop checked",
                add=add,
                remove=remove,
                unresolved=[],
            )

    agent = VisionAgent(
        scan(),
        Calls(),
        lambda *event: events.append(event),
        lambda: None,
        memory="geometry",
        guard="bank_alignment",
        street_policy="evidence",
    )
    inv = agent.compact()
    assert steps == ["sheet.0.0", "sheet.1.0", "sheet.2.0", "geometry_review.0"] + (
        ["geometry_review.1"] if case == "reopen" else []
    )
    info = {k[0]: k[1] for k in events}
    assert info["sheet_memory"]["paired_ink"] == 2
    mask = render(agent.source, inv, trace_banks=True)[0]
    agent.geometry.final_check(mask, agent.log)
    return mask, {k[0]: k[1] for k in events}


def test_checked_add_and_remove_both_reach_the_inventory():
    mask, info = run_case("repair")
    assert mask[320, 430] and not mask[560, 1280] and mask[665, 1280]
    review = info["geometry_review"]
    assert [q["outcome"] for q in review["items"]] == ["accepted", "accepted"]
    assert review["missing_checked"] and review["excess_checked"]
    assert info["geometry_checked"] == dict(missing=0, excess=0)


def test_reject_a_cut_through_the_main_road():
    mask, info = run_case("sever")
    assert mask[560, 1280] and mask[700, 1280]
    assert info["geometry_review"]["items"][1]["outcome"] == "rejected"


@pytest.mark.parametrize("case", ["budget", "abstain", "reversed", "reopen"])
def test_no_guess_on_failed_or_abstained_review(case):
    mask, info = run_case(case)
    assert mask[560, 1280] and not mask[320, 430]
    assert info["geometry_checked"] == dict(missing=1, excess=1)
    assert ("degraded" in info) == (case not in {"abstain", "reopen"})
    assert info["geometry_review"]["missing_checked"] == (case in {"abstain", "reopen"})


def test_unknown_provider_state_is_never_swallowed():
    with pytest.raises(ProviderFailure):
        run_case("unknown")


def test_source_bounds_and_membership_are_required(tmp_path):
    with pytest.raises(ValueError, match="bank_alignment"):
        Settings(tmp_path, memory="geometry")
    window = [dict(id="source", box=[0, 0, 1600, 1200])]
    batch = SectionBatch(observations=[note("source")])
    batch.validate_tiles(window)
    with pytest.raises(ValueError, match="each required ID"):
        batch.validate_tiles([dict(window[0], id="different")])
    for bad in [
        dict(roads=["other"]),
        dict(protected=[[1600, 10]]),
        dict(sections=[dict(road_id="main", a=[20, 20], b=[20, 20])]),
    ]:
        with pytest.raises(ValueError):
            SectionBatch(observations=[dict(note("source"), **bad)]).validate_tiles(window)


def test_ink_agreement_does_not_paint_pixels_or_cross_jobs():
    memory = GeometryMemory()
    batch = SectionBatch(observations=[note()])
    assert memory.remember(scan(), batch) == {"x0_y0": [2, 2]}
    mask = np.zeros((1200, 1600), np.uint8)
    assert len(memory.final_check(mask, lambda *e: None)) == 2 and not mask.any()
    assert not GeometryMemory().sections and not GeometryMemory().protected
    blank = Image.new("RGB", (1600, 1200), "white")
    assert GeometryMemory().remember(blank, batch) == {"x0_y0": [0, 0]}


@pytest.mark.parametrize("via_socket", [True, False])
@pytest.mark.parametrize("memory", ["geometry", "ranked_geometry", "anchored_geometry"])
def test_source_chain_and_independent_review_use_only_this_attempt(
    tmp_path, monkeypatch, via_socket, memory
):
    from io import BytesIO

    import httpx

    from streetops.artifacts import submit
    from streetops.config import MODEL
    from streetops.metrics import public_job
    from streetops.provider import Gateway
    from streetops.store import Store
    from streetops.worker import run_one

    monkeypatch.setenv("OPENAI_API_KEY", "offline-example")
    db = Store(
        Settings(
            tmp_path,
            live=True,
            memory=memory,
            guard="bank_alignment",
            transport="websocket" if via_socket else "http",
            street_policy="evidence",
        )
    )
    db.reuse_survey = lambda *args: pytest.fail("cross-job survey lookup")
    source = BytesIO()
    Image.new("RGB", (8850, 280), "ivory").save(source, "PNG")
    source.seek(0)
    job = submit(db, source, "Blank paper", "initial", "tester", "fresh-case", confirm=True)
    sent = []

    def answer(payload):
        i = len(sent)
        sent.append(payload)
        if i in (1, 2) and via_socket:
            assert payload["previous_response_id"] == f"r{i - 1}"
            parts = payload["input"][0]["output"]
            assert "saved_observations" not in parts[0]["text"]
            assert len(json.loads(parts[0]["text"])["recorded_tiles"]) == (4 if i == 1 else 1)
        else:
            assert "previous_response_id" not in payload
            parts = payload["input"][1]["content"]
            if i == 2:
                assert sum("saved_observations" in p.get("text", "") for p in parts) == 2
        review_images = 2 if memory == "geometry" else 1
        image_counts = [5, 1, 0] if via_socket else [5, 6, 6]
        assert sum(p["type"] == "input_image" for p in parts) == [*image_counts, review_images][i]
        if i <= 1:
            batch = json.loads(parts[2 if i == 0 else 0 if via_socket else 12]["text"])
            args = tool(
                "record_source_batch",
                observations=[
                    dict(note(t), roads=[], sections=[], protected=[])
                    for t in batch["required_ids"]
                ],
            )
        elif i == 2:
            args = tool(
                "submit_roads", roads=[], aliases=[], dismissed=[], exclusions=[], unresolved=[]
            )
        else:
            args = tool(
                "review_geometry", missing="Blank", excess="Blank", add=[], remove=[], unresolved=[]
            )
        return dict(
            model=MODEL,
            id=f"r{i}",
            status="completed",
            usage=dict(input_tokens=4000, output_tokens=128),
            output=[
                dict(
                    type="function_call",
                    name=args["name"],
                    call_id=f"c{i}",
                    arguments=json.dumps(args["arguments"]),
                )
            ],
        )

    class Socket:
        def send(self, data, *, text):
            self.response = answer(json.loads(data))

        def recv(self, timeout):
            return json.dumps(dict(type="response.completed", response=self.response))

        def close(self):
            pass

    def http(req):
        if req.url.path.endswith("/input_tokens"):
            return httpx.Response(200, json=dict(input_tokens=4200))
        return httpx.Response(200, json=answer(json.loads(req.content)))

    def build(store, item):
        return Gateway(store, item, transport=httpx.MockTransport(http), dial=Socket)

    assert run_one(db, job, gateway_factory=build) == "review", db.job(job)["error"]
    meta = public_job(db, job)
    assert meta["requests"] == len(sent) == 4 and meta["metrics"]["trajectory_pass"]
    assert meta["metrics"]["source_coverage"] == 1
    assert all(
        k not in {e["kind"] for e in meta["events"]}
        for k in ("checkpoint_reused", "survey_reused", "degraded")
    )
    assert any(e["kind"] == "geometry_checked" for e in meta["events"])
