"""Independent evidence on artificial paper, without any labelled scans."""

from dataclasses import replace

import cv2
import numpy as np
import pytest
from PIL import Image
from test_agent import Simulator
from test_scheduling import post

from streetops import material
from streetops.metrics import public_job
from streetops.store import Store
from streetops.worker import run_one

ROOM = (218, 155, 142)
INK = (34, 32, 28)


def scene(tone=ROOM, *, divider=True, walls=True, shift=0, inset=False):
    paper = np.full((840, 1080, 3), [242, 230, 207], np.uint8)
    mask = np.zeros(paper.shape[:2], np.uint8)
    mask[110:685, 35:1040] = 255
    offset = 0 if inset else 320
    top = 263 + offset
    x = 290 + shift
    cv2.rectangle(paper, (x, top), (x + 252, top + 132), tone, -1)
    if walls:
        cv2.rectangle(paper, (x, top), (x + 252, top + 132), INK, 5)
    if divider:
        cv2.line(paper, (x + 131, top), (x + 131, top + 132), INK, 5)
    return paper, mask, (x + 90, top + 45)


def inspect(data, roads=(), **kwargs):
    paper, mask, _ = data
    return material.inspect(Image.fromarray(paper), mask, dict(roads=roads), **kwargs)


@pytest.mark.parametrize("shift", [-170, 4, 150])
@pytest.mark.parametrize("quarter_turns", [0, 1, 2, 3])
def test_two_closed_rooms_change_only_the_overdraw(shift, quarter_turns):
    rgb, road, (x, y) = scene(shift=shift)

    def turn(v):
        return np.ascontiguousarray(np.rot90(v, quarter_turns))

    data = turn(rgb), turn(road), None
    out, records = inspect(data)
    assert len(records) == 1
    record = records[0]
    assert record["outcome"] == "applied" and record["cells"] == 2
    restored = np.rot90(out, -quarter_turns)
    assert road[y, x] and not restored[y, x]
    assert np.all(restored[115:565, 40:1035])
    assert np.all(restored <= road)
    assert record["pixels"] == int((road != restored).sum())
    assert material.review_alert(record, (1080, 840))["kind"] == "boundary"


@pytest.mark.parametrize(
    "kwargs", [dict(tone=(242, 230, 207)), dict(divider=False), dict(walls=False)]
)
def test_no_single_clue_can_relabel_a_street(kwargs):
    data = scene(**kwargs)
    out, records = inspect(data)
    assert np.array_equal(data[1], out) and not records


def test_island_and_vetoes():
    data = scene(inset=True)
    old = data[1].copy()
    out, records = inspect(data)
    assert records[0]["outcome"] == "applied" and not np.array_equal(out, old)
    poly = records[0]["polygon"]
    for kwargs, reason in [
        (dict(protected=[poly]), "deck"),
        (dict(roads=[dict(polygon=poly, evidence="a bridge deck over rail")]), "deck"),
        (dict(advisory=True), "review"),
    ]:
        revised, log = inspect(data, **kwargs)
        assert np.array_equal(revised, old) and np.array_equal(data[1], old)
        assert log[0]["outcome"] == reason and log[0]["pixels"] == 0
        note = material.review_alert(log[0], (1080, 840))
        assert note["kind"] == "escalation" and note["suggestion"] == poly


def test_no_courtyard_fill_and_no_tiny_or_misaligned_scan():
    rgb, mask, _ = scene(inset=True)
    cv2.rectangle(rgb, (385, 298), (451, 359), (242, 230, 207), -1)
    cv2.rectangle(rgb, (385, 298), (451, 359), INK, 4)
    out, log = inspect((rgb, mask, None))
    assert np.array_equal(mask, out) and not log
    assert not inspect((rgb, np.zeros_like(mask), None))[1]
    assert not inspect((rgb[:200], mask[:200], None))[1]
    with pytest.raises(ValueError):
        inspect((rgb, mask[1:], None))


def test_connected_paper_only_proposes_confirmed_length():
    h, w = 680, 1560
    paper = np.full((h, w, 3), 232, np.uint8)
    x = np.arange(w)
    upper = np.stack([x, np.rint(260 + np.sin(x / 196) * 54)], axis=1).astype("int32")
    mask = np.zeros((h, w), np.uint8)
    mask[32:170] = 255

    def get(rgb, rotate=False):
        hint = [0, 165, w - 1, 420]
        old = mask
        if rotate:
            old, rgb = mask.T.copy(), rgb.transpose(1, 0, 2)
            hint = [hint[i] for i in [1, 0, 3, 2]]
        out, records = material.inspect(
            Image.fromarray(rgb), old, dict(roads=[], unresolved=[dict(box=hint)])
        )
        assert np.array_equal(out, old)
        return records

    cv2.polylines(paper, [upper], False, INK, 4)
    assert not get(paper)
    cv2.polylines(paper, [upper + np.int32([0, 86])], False, INK, 4)
    for transpose in [False, True]:
        items = get(paper, transpose)
        assert len(items) == 1 and items[0]["action"] == "add"
        assert items[0]["outcome"] == "review" and items[0]["pixels"] == 0
        assert (
            material.review_alert(items[0], (h, w) if transpose else (w, h))["kind"] == "escalation"
        )
    for i in range(200, w, 320):
        cv2.line(paper, (i, 170), (i, 431), INK, 5)
    assert not get(paper)


@pytest.mark.parametrize("guard", ["material", "trace_integrity", "bank_alignment"])
@pytest.mark.parametrize("degraded", [False, True])
def test_worker_keeps_review_and_degraded_draft_separate(
    live, scan, inventory, monkeypatch, degraded, guard
):
    settings = replace(live.settings, compact=True, street_policy="evidence", guard=guard)
    db = Store(settings)

    def target(*args, **kwargs):
        grid = np.zeros((30, 45), np.uint8)
        return grid, grid, [dict(target=1, action="add", box=[0, 0, 180, 120])] if degraded else []

    monkeypatch.setattr("streetops.focus.targets", target)
    checked = []

    def audit(image, mask, inv, locked, check, *, advisory, align, held):
        assert not held
        assert align == (guard == "bank_alignment")
        check()
        checked.append(advisory)
        return mask, [
            dict(
                action="add",
                polygon=[[20, 20], [40, 20], [40, 40], [20, 40]],
                outcome="review",
                pixels=0,
            )
        ]

    monkeypatch.setattr(material, "inspect", audit)
    job = post(db, scan)
    sim = Simulator(inventory, ["survey", "trace"] + (["429"] if degraded else []))
    assert run_one(db, job, gateway_factory=sim.gateway) == "review"
    meta = public_job(db, job)
    assert meta["guard"] == guard and bool(meta["metrics"]["degraded"]) == degraded
    assert checked == [degraded] and db.decision(job) is None
    assert any(e["kind"] == "material_checked" for e in meta["events"])
    assert any(a.get("suggestion") for a in db.revision(job)["meta"]["alerts"])


def test_wash_without_structure_and_a_fully_severed_road():
    rgb, mask, _ = scene()
    # A larger network keeps the proposed removal inside the sheet budget,
    # while the branch meeting the block would be cut in two.
    mask.fill(0)
    mask[35:430, 35:1040] = 255
    mask[605:680, 100:940] = 255
    result, events = inspect((rgb, mask, None))
    assert np.array_equal(result, mask)
    assert events[0]["outcome"] == "break"
    mask.fill(0)
    mask[505:680, 200:780] = 255
    result, events = inspect((rgb, mask, None))
    assert np.array_equal(result, mask)
    assert events[0]["outcome"] == "area"
    bad = mask.copy()
    bad[11, 3] = 1
    with pytest.raises(ValueError):
        inspect((rgb, bad, None))


def test_long_frontage_preserves_ends():
    h, w = 1050, 1540
    rgb = np.full((h, w, 3), 216, np.uint8)
    old = np.zeros((h, w), np.uint8)
    old[50:875, 10:1530] = 255
    for x in range(300, 1110, 135):
        cv2.rectangle(rgb, (x, 785), (x + 135, 978), ROOM, -1)
        cv2.rectangle(rgb, (x, 785), (x + 135, 978), INK, 4)
    out, events = inspect((rgb, old, None))
    assert events[0]["outcome"] == "applied"
    assert out[850, 312] and out[850, 1098] and not out[850, 685]
    assert out[775, 685] and out[60, 685]


def test_duplicate_and_excluded_corridors_do_not_reopen_for_review():
    rgb = np.full((630, 1270, 3), 239, np.uint8)
    mask = np.zeros((630, 1270), np.uint8)
    mask[0:100] = 255
    for y in [260, 365]:
        cv2.line(rgb, (0, y), (1269, y), INK, 4)
    inv = dict(roads=[], unresolved=[dict(box=[0, 175, 1269, 437]), dict(box=[0, 165, 1269, 452])])
    im = Image.fromarray(rgb)
    out, items = material.inspect(im, mask, inv)
    assert len(items) == 1 and np.array_equal(mask, out)
    inv["exclusions"] = [dict(polygon=items[0]["polygon"])]
    assert not material.inspect(im, mask, inv)[1]
    inv["exclusions"] = []
    for x in range(0, 1269, 42):
        cv2.rectangle(rgb, (x, 245), (x + 20, 276), (239, 239, 239), -1)
    assert not material.inspect(Image.fromarray(rgb), mask, inv)[1]


@pytest.mark.parametrize("guard", ["trace_integrity", "bank_alignment"])
def test_only_unvoted_topology_vetoes_may_yield_a_disjoint_piece(
    live, scan, inventory, monkeypatch, guard
):
    db = Store(replace(live.settings, compact=True, street_policy="evidence", guard=guard))
    monkeypatch.setattr("streetops.focus.targets", lambda *args, **kwargs: (None, None, []))

    def proposal(x, **overrides):
        q = dict(
            action="remove",
            outcome="held",
            reason="break",
            polygon=[[x, 45], [x + 5, 45], [x + 5, 65], [x, 65]],
        )
        return q | overrides

    options = [
        proposal(10),
        proposal(20, verdict="frontage"),
        proposal(30, action="add"),
        proposal(40, reason="deck"),
        proposal(50, outcome="keep", verdict="keep"),
    ]
    monkeypatch.setattr(
        "streetops.discovery.complete", lambda agent, mask, inv, hints: (mask, options, [])
    )
    received = []

    def inspect_job(image, mask, inv, locked, check, *, advisory, align, held):
        received.append((locked, held))
        return mask, []

    monkeypatch.setattr(material, "inspect", inspect_job)
    sim = Simulator(inventory, ["survey", "trace"])
    assert run_one(db, post(db, scan), gateway_factory=sim.gateway) == "review"
    ((hard, held),) = received
    assert held == ([options[0]["polygon"]] if guard == "bank_alignment" else [])
    assert all(q["polygon"] in hard for q in options[1:])
    assert (options[0]["polygon"] in hard) == (guard == "trace_integrity")
