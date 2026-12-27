"""Atlas encodes the same native evidence contract with a shorter trace."""

import json
from io import BytesIO

import pytest
from PIL import Image

from streetops.agent import VisionAgent
from streetops.config import Settings
from streetops.contracts import load_inventory
from streetops.sketch import Atlas


def trace(points):
    return {
        "roads": [dict(name="Oak", evidence="Two banks, exit east", polygon=points)],
        "unresolved": [],
        "exclusions": [],
    }


def test_tag_order_exit_and_redundant_closure():
    points = [
        [0, 40],
        [100, 40, 2],
        [146, 40, 3],
        [170, 40, 4],
        [179, 40, 5],
        [179, 80, 0],
        [0, 80, 1],
        [0, 40],
    ]
    sketch = Atlas.model_validate(trace(points)).expand()
    plan = sketch.to_plan()
    road = plan.roads[0]
    assert len(road.polygon) == 7 and road.fixed_edges == [1, 2, 3, 4, 6]
    assert road.inferences() == {1: "junction", 2: "width", 3: "frame"}
    assert road.exits[0].endpoints == [[179, 40], [179, 80]]
    assert road.radius == 10
    points.insert(4, [179, 40, 1])
    assert Atlas.model_validate(trace(points)).expand() == sketch


@pytest.mark.parametrize("point", [[1], [2, 0, 6], [0, 0, -1], [4, 4, 4, 4], [0, 0, True]])
def test_untyped_edges_rejected(point):
    with pytest.raises(ValueError):
        Atlas.model_validate(trace([[0, 0], point, [50, 80], [50, 0]])).expand()


def test_atlas_includes_global_view_native_points_and_full_grid(tmp_path, monkeypatch):
    monkeypatch.setenv("STREETOPS_MEMORY", "atlas")
    monkeypatch.setenv("STREETOPS_STREET_POLICY", "evidence")
    assert Settings.load(data=tmp_path).memory == "atlas"
    with pytest.raises(ValueError):
        Settings(tmp_path, memory="atlas")
    source = Image.new("RGB", (4900, 5100))
    with pytest.raises(ValueError):
        VisionAgent(source, None, None, None, memory="atlas")
    calls = []

    class Inspect:
        def call(self, step, guide, content, tools, *args, **kwargs):
            calls.append(step)
            if step == "survey.0":
                return dict(
                    name="remember_map",
                    arguments=dict(
                        landmarks=[
                            dict(kind="obstacle", evidence="private assumption", at=[455, 455])
                        ],
                        regions=[dict(box=[300, 300, 800, 800], question="private uncertainty")],
                    ),
                )
            parts = [json.loads(p["text"]) for p in content if p["type"] == "input_text"]
            header, overview, *windows = parts
            assert overview["native_wh"] == [4900, 5100]
            assert [p["window"] for p in windows] == list(range(1, 11))
            assert header["anchors_by_image"] == {"10": [[455, 455]]}
            assert "private" not in str(parts)
            assert windows[-1]["native"] and windows[0]["box"][0] == 0
            assert windows[1]["box"][0] > 0 and windows[3]["box"][0] == 0
            assert len(content) == 23 and "exit cap" in tools[0]["description"]
            assert "trace_map" in guide
            return dict(
                name="trace_map", arguments=trace([[0, 30], [100, 30, 5], [100, 90], [0, 90, 1]])
            )

    agent = VisionAgent(
        source,
        Inspect(),
        lambda *a: None,
        lambda: None,
        street_policy="evidence",
        memory="atlas",
        guard="geometry",
        trim_overlap=True,
    )
    inv = agent.compact()
    assert load_inventory(inv, source.size) == inv and len(inv["tiles"]) == 9
    assert calls == ["survey.0", "sheet.0.0"]


def test_atlas_allows_an_empty_sheet(scan):
    class Empty:
        def call(self, step, *args, **kwargs):
            if step == "survey.0":
                return dict(name="remember_map", arguments=dict(landmarks=[], regions=[]))
            return dict(name="trace_map", arguments=dict(roads=[], unresolved=[], exclusions=[]))

    agent = VisionAgent(
        Image.open(BytesIO(scan)),
        Empty(),
        lambda *a: None,
        lambda: None,
        memory="atlas",
        street_policy="evidence",
        guard="geometry",
    )
    assert not agent.compact()["roads"]


def test_concise_only_changes_the_tracing_contract(tmp_path):
    source = Image.new("RGB", (880, 900))
    with pytest.raises(ValueError, match="evidence"):
        Settings(tmp_path, memory="concise")
    with pytest.raises(ValueError, match="evidence"):
        VisionAgent(source, None, None, None, memory="concise")

    def collect(mode):
        requests = []

        class Check:
            def call(self, step, guide, content, tools, *args, **kwargs):
                requests.append((step, guide, content, tools))
                if step == "survey.0":
                    return dict(
                        name="remember_map",
                        arguments=dict(
                            landmarks=[dict(kind="street", evidence="tentative", at=[450, 455])],
                            regions=[dict(box=[150, 250, 610, 800], question="possible opening")],
                        ),
                    )
                proposal = trace([])
                proposal["roads"] = []
                if mode == "evidence":
                    proposal.update(aliases=[], dismissed=[])
                return dict(name="trace_map", arguments=proposal)

        agent = VisionAgent(
            source, Check(), lambda *a: None, lambda: None, memory=mode, street_policy="evidence"
        )
        assert not agent.compact()["roads"]
        assert len(requests) == 2
        return requests

    base, short = collect("evidence"), collect("concise")
    assert base[0] == short[0]
    assert base[1][2] == short[1][2]
    assert "tentative" not in short[1][2][0]["text"]
    assert "exit cap" in short[1][3][0]["description"]
    assert "infer_from" in base[1][1] and "infer_from" not in short[1][1]
    assert base[1][1].split("Submit one")[0] == short[1][1].split("Submit one")[0]
