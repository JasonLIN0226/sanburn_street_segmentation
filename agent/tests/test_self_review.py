"""Paired self-review tests use a fake gateway, no private scans or evaluation labels."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from streetops.api import create_app
from streetops.artifacts import submit_self_review, verify
from streetops.config import Settings, dollars
from streetops.contracts import function_tool
from streetops.masks import load_mask
from streetops.metrics import public_job
from streetops.self_review import REVIEW_TOOLS, _windows
from streetops.store import Conflict, Store
from streetops.worker import run_one


class Critic:
    def __init__(self, kind):
        self.kind = kind
        self.steps = []

    def close(self):
        pass

    def call(self, step, instructions, content, tools, limit, *, allowed):
        assert len(tools) == 1 and allowed is None
        tool = tools[0]["name"]
        self.steps.append(tool)
        assert step.startswith("self." + tool)
        assert "Parallel banks" not in str(content)
        assert "reference_mask" not in str(content)
        assert any(p["type"] == "input_image" for p in content)
        if tool == "inspect_coverage":
            tiles = [dict(tile_id="x0_y0", observation="Review short gap in north side")]
            if self.kind == "wrong_tile":
                tiles[0]["tile_id"] = "other"
            findings = [
                dict(id="gap", action="add", box=[60, 0, 125, 62], evidence="Solid returns")
            ]
            if self.kind == "clear":
                findings = []
            value = dict(tiles=tiles, findings=findings, cautions=[])
        elif tool == "propose_repairs":
            polygon = [[75, 20], [101, 20], [101, 55], [75, 55]]
            if self.kind == "outside":
                polygon[0] = [1, 1]
            if self.kind == "crossing":
                polygon = [[75, 20], [101, 55], [101, 20], [70, 50]]
            if self.kind == "large":
                polygon = [[61, 2], [121, 2], [121, 59], [61, 59]]
            if self.kind == "covered":
                polygon = [[75, 45], [101, 45], [101, 55], [75, 55]]
            added = [
                dict(
                    name="Branch",
                    evidence="Short opposing ink",
                    polygon=[dict(fixed_from=p) for p in polygon],
                    exits=[],
                )
            ]
            if self.kind == "abstain":
                added = []
            value = dict(
                decisions=[dict(finding_id="gap", observation="Check street mouth", edits=added)]
            )
        else:
            assert tool == "check_repairs"
            assert sum(p["type"] == "input_image" for p in content) == 3
            value = dict(
                decisions=[
                    dict(
                        patch_id="wrong" if self.kind == "unknown" else "addition-0",
                        keep=self.kind != "reject",
                        evidence="Visual check",
                    )
                ]
            )
        return dict(name=tool, arguments=value)


@pytest.fixture
def parent(tmp_path, make_alternative, scan, inventory):
    s = Store(Settings(tmp_path / "data", live=True))
    job = make_alternative(s, scan, inventory)
    return s, job


def queue(s, job):
    return submit_self_review(s, job, "user", "review-one", confirm=True, cap=dollars(1))


@pytest.mark.parametrize(
    "kind,requests",
    [("keep", 3), ("reject", 3), ("abstain", 2), ("clear", 1), ("large", 2), ("covered", 2)],
)
def test_independent_paired_review(parent, kind, requests):
    s, job = parent
    previous = s.revision(job)
    src = verify(s, job, previous)
    old = load_mask(src / "mask.png")
    child = queue(s, job)
    assert queue(s, job) == child and job != child
    agent = Critic(kind)
    assert run_one(s, child, gateway_factory=lambda *_: agent) == "review"
    assert len(agent.steps) == requests
    data = public_job(s, child)
    assert data["metrics"]["trajectory_pass"] and data["metrics"]["review_coverage"] == 1
    assert data["candidate"]["parent_job"] == job
    assert data["decision"] is None
    saved = verify(s, child, s.revision(child))
    new = load_mask(saved / "mask.png")
    assert np.array_equal(new, load_mask(saved / "labelme.json"))
    assert np.all(new[old])
    assert s.revision(job) == previous and verify(s, job, previous) == src
    qa = json.loads((saved / "review.json").read_text())["visual_qa"]
    assert qa["parent_manifest"] == previous["manifest"]
    assert (qa["added_px"] > 0) == (kind == "keep")
    assert qa["added_px"] == int((new & ~old).sum())
    assert bool(new[30, 80]) == (kind == "keep")
    assert not new[10, 100] and not new[32, 130]
    if kind == "keep":
        assert data["candidate"]["self_review"]["accepted"] == 1
        assert data["candidate"]["roads"][-1]["name"] == "Branch"
    with pytest.raises(Conflict):
        queue(s, child)


@pytest.mark.parametrize("kind", ["wrong_tile", "outside", "crossing", "unknown"])
def test_rejected_geometry_or_wrong_identity_cannot_publish(parent, kind):
    s, job = parent
    child = queue(s, job)
    agent = Critic(kind)
    assert run_one(s, child, gateway_factory=lambda *_: agent) == "failed"
    assert s.job(child)["revision"] == 0
    assert s.job(job)["revision"] == 1


def test_tampered_parent_stops_before_generation(parent):
    s, job = parent
    child = queue(s, job)
    path = verify(s, job, s.revision(job))
    (path / "mask.png").write_bytes(b"modified")
    agent = Critic("keep")
    assert run_one(s, child, gateway_factory=lambda *_: agent) == "failed"
    assert not agent.steps


def test_confirm_payment_and_bind_job(parent):
    s, job = parent
    with pytest.raises(Conflict):
        submit_self_review(s, job, "user", "review-one", cap=1)
    with pytest.raises(ValueError):
        submit_self_review(s, job, "user", "review-one", cap=0, confirm=True)
    app = create_app(s.settings, embedded=False)
    with TestClient(app, base_url="http://localhost") as c:
        headers = {"X-StreetOps": "1", "Idempotency-Key": "review-one"}
        endpoint = "/api/jobs/" + job + "/self-review"
        assert c.post(endpoint, data={"cap_usd": "1"}, headers=headers).status_code == 409
        first = c.post(endpoint, data={"cap_usd": "1", "confirm": "true"}, headers=headers)
        assert first.status_code == 202
        assert (
            c.post(endpoint, data={"cap_usd": "1", "confirm": "true"}, headers=headers).json()
            == first.json()
        )
        assert s.job(first.json()["id"])["config"]["parent_mask"] == s.revision(job)["mask"]


@pytest.mark.parametrize("name", list(REVIEW_TOOLS))
def test_review_schema(name):
    schema = function_tool(name, *REVIEW_TOOLS[name])["parameters"]
    Draft202012Validator.check_schema(schema)
    for obj in [schema, *schema.get("$defs", {}).values()]:
        if obj.get("type") == "object":
            assert set(obj["properties"]) == set(obj["required"])
            assert obj["additionalProperties"] is False


def test_long_strip_with_overlapping_context():
    regions = list(_windows([10, 120, 110, 7701]))
    assert len(regions) == 4
    assert regions[0][1] == 120 and regions[-1][-1] == 7701
    assert all(a[-1] > b[1] for a, b in zip(regions, regions[1:], strict=False))


@pytest.mark.parametrize("cut", ["keep", "decline", "sever", "empty", "invalid", "repeat"])
def test_review_only_memory_and_signed_delta(parent, cut):
    from dataclasses import replace

    from streetops.agent import policy

    s, job = parent
    base = verify(s, job, s.revision(job))
    original = load_mask(base / "mask.png")
    child = queue(Store(replace(s.settings, memory="review")), job)
    assert s.job(child)["config"]["memory"] == "review"
    # Dequeuing from a worker with different settings must use the pinned job config.
    calls = []

    class Review:
        def close(self):
            pass

        def call(self, step, guide, content, tools, limit, *, allowed):
            name = tools[0]["name"]
            calls.append(name)
            assert (policy("review_checks") in guide) == (name == "inspect_coverage")
            assert "Parallel banks" not in str(content)
            assert policy("review_checks").splitlines()[0] not in str(content)
            if name == "inspect_coverage":
                args = dict(
                    tiles=[dict(tile_id="x0_y0", observation="Review source")],
                    findings=[
                        dict(
                            id="front",
                            action="remove",
                            box=[60, 5, 125, 110],
                            evidence="Possible wall",
                        ),
                        dict(
                            id="new",
                            action="add",
                            box=[5, 0, 59, 70],
                            evidence="Possible missed bank",
                        ),
                    ],
                    cautions=[],
                )
            elif name == "propose_repairs":
                end = 97 if cut == "sever" else 24 if cut == "empty" else 61
                poly = [[77, 15], [90, 15], [90, end], [77, end]]
                if cut == "invalid":
                    poly[0] = dict(fixed_from=[77, 15])
                crop = dict(
                    name="trim", polygon=poly, evidence="Boundary inside the street", exits=[]
                )
                other = dict(
                    name="patch",
                    polygon=[dict(fixed_from=x) for x in [[15, 21], [28, 21], [28, 50], [15, 50]]],
                    evidence="Branch visible",
                    exits=[],
                )
                args = dict(
                    decisions=[
                        dict(
                            finding_id="front",
                            observation="No prior",
                            edits=[crop] * (2 if cut == "repeat" else 1),
                        ),
                        dict(finding_id="new", observation="New side", edits=[other]),
                    ]
                )
            else:
                assert name == "check_repairs" and "Boundary inside the street" not in str(content)
                ids = [
                    json.loads(p["text"])
                    for p in content
                    if p["type"] == "input_text" and "patch_id" in p["text"]
                ]
                assert all(set(row) == {"patch_id", "action"} for row in ids)
                args = dict(
                    decisions=[
                        dict(
                            patch_id=r["patch_id"],
                            keep=cut != "decline" or r["action"] == "add",
                            evidence="Looked at footprint",
                        )
                        for r in ids
                    ]
                )
            return dict(name=name, arguments=args)

    state = run_one(s, child, gateway_factory=lambda *_: Review())
    assert np.array_equal(original, load_mask(base / "mask.png"))
    if cut == "invalid":
        assert state == "failed" and s.job(child)["revision"] == 0
        return
    assert state == "review" and len(calls) == 3
    folder = verify(s, child, s.revision(child))
    qa = json.loads((folder / "review.json").read_bytes())["visual_qa"]
    candidate = load_mask(folder / "mask.png")
    stats = public_job(s, child)["candidate"]["self_review"]
    assert np.array_equal(candidate, load_mask(folder / "labelme.json"))
    assert int((original & ~candidate).sum()) == stats["removed_px"] == qa["removed_px"]
    assert int((~original & candidate).sum()) == stats["added_px"] == qa["added_px"] > 0
    kept = cut in ("keep", "repeat")
    assert bool(qa["removed_px"]) == kept and bool(candidate[52, 83]) != kept
    assert candidate[32, 19] and stats["accepted"] == 1 + int(kept)
    assert len(json.loads((folder / "inventory.json").read_bytes())["exclusions"]) == int(kept)
    if cut in ("sever", "repeat", "empty"):
        assert any(not p["keep"] and p["by"] == "guard" for p in qa["decisions"])


def test_review_mode_sends_no_notes_or_checks_to_first_draft(live, scan, inventory):
    from dataclasses import replace
    from io import BytesIO

    from conftest import SyntheticPlanner

    from streetops.agent import policy
    from streetops.artifacts import submit

    s = Store(replace(live.settings, compact=True, memory="review"))

    class First(SyntheticPlanner):
        def call(self, step, guide, content, *args, **kwargs):
            assert policy("review_checks") not in guide
            if step == "survey.0":
                assert guide == policy("select")
            else:
                assert json.loads(content[0]["text"]) == dict(native_wh=[180, 120])
            return super().call(step)

    j = submit(s, BytesIO(scan), "original", "initial", "demo", "fresh", confirm=True)
    assert s.job(j)["config"]["memory"] == "off"
    assert run_one(s, j, gateway_factory=First(inventory)) == "review"
    assert s.revision(j)["meta"]["memory"] == "off"
