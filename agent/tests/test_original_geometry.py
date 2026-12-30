"""Procedural fixtures use no maps, manual labels, network or prior runs."""

import copy
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image

from scripts.original_geometry import (
    ACK,
    REMINDER,
    GeometryMemory,
    Observation,
    clear_side,
    inside,
    install,
    observations,
)


def scene(angle=0, mirror=1, scale=1.0, dx=0, dy=0, deviation=52):
    theta = np.deg2rad(angle)
    m = scale * np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])

    def xy(x, y):
        return tuple(map(int, np.rint(m @ [mirror * x, y] + [465 + dx, 480 + dy])))

    source = np.full((960, 960), 246, np.uint8)
    a, b, c, d = xy(-245, -70), xy(245, -70), xy(245, 70), xy(-245, 70)
    for p, q in [(a, b), (c, d)]:
        cv2.line(source, p, q, 18, 2)
    tip = xy(245, -70 - deviation)
    polygon = [a, tip, c, d]
    entry = Observation("view", ("survey",), (a, b, c, d))
    body = {
        "aliases": {"survey": "r"},
        "roads": [dict(id="r", polygon=polygon, fixed_edges=[0])],
        "exclusions": [],
        "unresolved": [],
    }
    return source, entry, body


@pytest.mark.parametrize("angle", [0, 17, 64, 90, 140, 195, 270, 333])
@pytest.mark.parametrize("mirror", [-1, 1])
@pytest.mark.parametrize("scale", [0.55, 1.0, 1.26])
@pytest.mark.parametrize("deviation", [52, -35])
def test_rotation_reflection_scale_and_displacement(angle, mirror, scale, deviation):
    source, entry, body = scene(angle, mirror, scale, 28, -23, deviation)
    saved = copy.deepcopy(body)
    m = GeometryMemory(source, [entry])
    (warning,) = m.conflicts(body)
    assert warning["road"] == "r" and warning["tile"] == "view"
    assert warning["vertex"] == 1 and warning["observed"] == entry.points[1]
    assert warning["ink_sections"][1] >= 11
    assert all(
        inside(warning[k], warning["native_box"]) for k in ("observed", "submitted", "pivot")
    )
    assert body == saved
    body["roads"][0]["polygon"][1] = entry.points[1]
    assert not m.conflicts(body)


def test_scope_seam_and_reverse():
    src, row, body = scene()
    m = GeometryMemory(src, [row])
    assert not m.conflicts({**body, "aliases": {}})
    assert not GeometryMemory(src, []).conflicts(body)
    a, b, c, d = body["roads"][0]["polygon"]
    for vertices in [[b, c, d, a], [d, c, b, a], [a, d, c, b]]:
        body["roads"][0]["polygon"] = vertices
        (alert,) = m.conflicts(body)
        assert alert["observed"] == row.points[1]


def test_contradiction_is_not_proof():
    src, row, body = scene()
    assert not GeometryMemory(src * 0, [row]).conflicts(body)
    assert not GeometryMemory(np.full_like(src, 255), [row]).conflicts(body)
    # Both the original and proposed lines may have ink.
    p, q = body["roads"][0]["polygon"][:2]
    cv2.line(src, p, q, 0, 2)
    assert not GeometryMemory(src, [row]).conflicts(body)
    # Two plausible replacements do not uniquely identify a bank.
    src, row, body = scene()
    a, b, c, d = row.points
    alt = (b[0], b[1] + 32)
    cv2.line(src, a, alt, 0, 2)
    assert not GeometryMemory(src, [Observation("view", row.roads, (a, b, alt, c, d))]).conflicts(
        body
    )
    # Reject a bad numeric field without assuming a correction.
    body["roads"][0]["polygon"][1] = [True, 6]
    assert not GeometryMemory(src, [row]).conflicts(body)


def test_mouth_opposite_bank_and_crossing():
    # Returning to a remote, occupied corner would bridge a narrow street.
    ring = [(10, 10), (320, 10), (340, 22), (320, 50), (10, 50)]
    assert not clear_side(ring, 1, (318, 49), 4)
    assert not clear_side(ring, 1, (20, 62), 4)
    # The other bank can be immediately adjacent across a short cap.
    assert not clear_side([(10, 10), (320, 10), (320, 50), (10, 50)], 1, (320, 50), 4)
    # But a redundant kink next to a supported bank is safe to question.
    assert clear_side(
        [(10, 10), (310, 5), (320, 10), (390, 11), (390, 95), (10, 95)], 1, (320, 10), 4
    )


def test_only_current_native_observations():
    groups = [{"tiles": [{"id": "one", "native_box": [40, 120, 240, 340]}]}]
    notes = {
        "one": dict(
            roads=["a"],
            observation="(40,120), [ 239 , 339 ] (240,190) (200,340) [87,128) [97,-20] 80,153",
            nonroad="[42,124]",
            edge="[50,135]",
        )
    }
    assert list(observations(groups, notes)) == [
        Observation("one", ("a",), ((40, 120), (239, 339)))
    ]
    notes["one"]["roads"] = []
    assert not list(observations(groups, notes))


def test_reminders_are_inside_bounded_native_views():
    src = np.full((1000, 1000), 255, np.uint8)
    rows = []
    for y in range(20, 800, 20):
        cv2.line(src, (50, y), (850, y), 1, 2)
        rows.append(Observation("view", ("r",), ((50, y), (850, y))))
    mem = GeometryMemory(src, rows)
    assert not mem.recall((0, 0, 50, 970))
    points = []
    for _ in range(20):
        group = mem.recall((0, 0, 900, 900))
        assert len(group) <= 4
        points += group
    assert len(points) == len(set(points)) == 40
    assert all(q in mem.points for q in points)
    assert not mem.recall((0, 0, 900, 900))


def test_runner_roundtrip_same_images_one_check_and_no_implicit_change(tmp_path):
    src, row, body = scene()
    Image.fromarray(src).save(tmp_path / "source.png")
    (tmp_path / "source_batches.json").write_text(
        json.dumps([{"batch": 1, "tiles": [{"id": "view", "native_box": [0, 0, 960, 960]}]}])
    )
    (tmp_path / "draft_batch_1.json").write_text(
        json.dumps({"view": {"observation": str(row.points), "roads": ["survey"]}})
    )
    calls = []
    original = [
        dict(type="input_text", text=json.dumps({"tiles": [{"id": "a", "box": [0, 0, 960, 960]}]})),
        dict(type="input_image", image_url="source pixels"),
    ]

    def original_dispatch(call, seq):
        calls.append((seq, copy.deepcopy(call)))
        outputs = {
            "record_source_batch": json.dumps({"message": ACK}),
            "view_source_details": original,
            "submit_roads": json.dumps({"error": "original validator still decides"}),
        }
        return dict(
            type="function_call_output", call_id=call["call_id"], output=outputs[call["name"]]
        )

    runner = SimpleNamespace(
        CASE=tmp_path,
        execute_tool_call=original_dispatch,
        save=lambda p, v: p.write_text(json.dumps(v)),
    )
    initial = install(runner)
    assert initial is original_dispatch

    def run(i, name, args=None):
        return runner.execute_tool_call(
            {"name": name, "call_id": str(i), "arguments": json.dumps(args or {})}, i
        )["output"]

    run(1, "record_source_batch")
    detail = run(2, "view_source_details")
    a = json.loads(detail[0]["text"])
    assert a["coordinate_note"] == REMINDER
    assert len(a["tiles"][0]["survey_xy"]) == 4
    assert detail[1:] == original[1:]
    assert run(3, "view_source_details") == original
    assert json.loads(run(4, "submit_roads", body))["check"][0]["vertex"] == 1
    assert [x[0] for x in calls] == [1, 2, 3]
    # Same geometry may deliberately be retained, then the original validator still runs.
    assert "original validator" in run(5, "submit_roads", body)
    assert json.loads(calls[-1][1]["arguments"]) == json.loads(json.dumps(body))
    assert "original validator" in run(6, "submit_roads", {"roads": [{}]})
    journal = json.loads((tmp_path / "geometry_memory.json").read_text())
    assert [z["returned"] for z in journal if "returned" in z] == [1, 0, 0]
    runner.CASE = tmp_path / "some-other-case"
    with pytest.raises(RuntimeError, match="fresh memory"):
        run(7, "submit_roads", body)
