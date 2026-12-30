"""Synthetic invariants for the original Initial workflow cost trials."""

import json
from copy import deepcopy
from itertools import product
from types import SimpleNamespace

import pytest
from PIL import Image

from scripts.original_overlap import EDGE, SHARED, VIEW, plan
from scripts.original_receipts import compact_receipts
from scripts.original_retry import EDGE_ERROR, Draft, RetryError, encode, install, strict


def test_receipts_keep_pixels_coordinates_and_reopen_paths():
    manifest = {"batch": 3, "tiles": []}
    seen = []
    for i in range(4):
        path = f"crops/section{i}.png"
        tile = {"id": str(i), "path": path, "box": [450, i, 790, 412 + i], "sides": ["west"]}
        manifest["tiles"].append(tile)
        caption = {
            "native_size": [340, 412],
            "display_size": [340, 412],
            "file_sha256": "a" * 64,
            "path": path,
        }
        seen.extend(
            [
                {"type": "input_text", "text": encode(caption)},
                {"type": "input_image", "image_url": f"synthetic_{i}", "detail": "high"},
            ]
        )
    parts = [{"type": "input_text", "text": encode(manifest)}, *seen]
    frozen = deepcopy(parts)
    result = compact_receipts(parts)
    assert parts == frozen
    assert result[0] is parts[0]
    for i in range(4):
        assert result[2 + i * 2] is parts[2 + i * 2]
        assert json.loads(result[1 + i * 2]["text"]) == {
            "native_size": [340, 412],
            "display_size": [340, 412],
        }
    for key, value in [("extra", 0), ("native_size", [3, 4]), ("path", "other.png")]:
        bad = deepcopy(parts)
        bad[3]["text"] = encode({**strict(bad[3]["text"]), key: value})
        assert compact_receipts(bad) is bad
    for value in [None, "error", parts[1:3], [1, 2, 3], parts[:-1]]:
        assert compact_receipts(value) is value


def grid(n):
    return sorted(set([*range(0, n - EDGE + 1, EDGE - SHARED), n - EDGE]))


@pytest.mark.parametrize(
    "w,h",
    [
        (EDGE, EDGE),
        (EDGE + 1, 3100),
        (EDGE * 2 - SHARED, 4500),
        (5773, 8133),
        (12001, 7010),
        (4500, EDGE),
    ],
)
def test_grid_preserves_native_scale_and_overlap(w, h):
    tiles = [
        {"id": f"x{x}_y{y}", "box": [x, y, x + EDGE, y + EDGE]}
        for x, y in product(grid(w), grid(h))
    ]
    shifts = plan((w, h), tiles)
    new = [shifts[t["id"]].after if t["id"] in shifts else tuple(t["box"]) for t in tiles]
    assert len(set(new)) == len(tiles)
    for axis, size in enumerate([w, h]):
        intervals = sorted({(p[axis], p[axis + 2]) for p in new})
        assert intervals[0][0] == 0 and intervals[-1][1] == size
        assert all(right - left >= EDGE * 2 // 3 for left, right in intervals)
        assert all(
            u - p >= SHARED for (_, u), (p, _) in zip(intervals, intervals[1:], strict=False)
        )
    for op in shifts.values():
        for i in (0, 1):
            assert (op.after[i] - op.before[i]) * VIEW % EDGE == 0
            assert op.after[i + 2] == op.before[i + 2]
    if shifts:
        op = next(iter(shifts.values()))
        display = op.crop(Image.new("L", (VIEW, VIEW)), True)
        native = op.crop(Image.new("L", (EDGE, EDGE)))
        assert all(a * EDGE == b * VIEW for a, b in zip(display.size, native.size, strict=True))
        with pytest.raises(ValueError):
            op.crop(Image.new("L", (1500, 1500)))
    with pytest.raises(ValueError):
        plan((w, h), tiles[1:])


def example():
    road = {
        "id": "p",
        "name": "P",
        "polygon": [[1, 1], [21, 1], [21, 45], [1, 45]],
        "fixed_edges": [4],
        "radius": 12,
        "evidence": "two straight walls",
        "continuation": "same width",
        "exits": [],
        "obstacles": [],
    }
    return {
        "roads": [road, {**deepcopy(road), "id": "s", "fixed_edges": []}],
        "exclusions": [],
        "unresolved": ["inset"],
    }


def test_partial_keeps_every_unlisted_field_and_never_guesses_numbers():
    d = example()
    ticket = Draft.after_error("call", encode(d), EDGE_ERROR)
    assert strict(ticket.feedback(EDGE_ERROR))["invalid_edges"] == [
        {"id": "p", "vertices": 4, "invalid": [4]}
    ]
    edit = {**d, "roads": [ticket.marker, {"id": "p", "fixed_edges": [0, 3]}]}
    actual = ticket.expand(edit)
    expected = deepcopy(d)
    expected["roads"][0]["fixed_edges"] = [0, 3]
    assert actual == expected
    actual["roads"][1]["polygon"].clear()
    assert strict(ticket.payload) == d
    assert ticket.expand(edit) == expected
    other = Draft.after_error("second", encode(d), EDGE_ERROR)
    with pytest.raises(RetryError):
        other.expand(edit)


def test_ambiguous_missing_duplicate_or_renamed_fields_are_rejected():
    d = example()
    ticket = Draft.after_error("c", encode(d), EDGE_ERROR)
    marker = ticket.marker
    change = {"id": "p", "fixed_edges": [2]}
    for records in [
        [],
        [marker],
        [marker, change, change],
        [marker, {"id": "s", "x": 1}],
        [marker, {"id": "q", "fixed_edges": []}],
        [marker, {"id": "p", "polygon": []}],
        [marker, {"id": "p"}],
        [dict(marker, guess=True), change],
    ]:
        with pytest.raises(RetryError):
            ticket.expand({**d, "roads": records})
    for name in ["exclusions", "unresolved"]:
        with pytest.raises(RetryError):
            ticket.expand({**{k: v for k, v in d.items() if k != name}, "roads": [marker, change]})
    with pytest.raises(RetryError):
        strict('{"roads":[],"roads":[]}')
    assert Draft.after_error("a", encode(d), "network timeout") is None
    d["roads"][0]["fixed_edges"] = [0, 3, 4]
    assert Draft.after_error("a", encode(d), EDGE_ERROR) is None


def test_expanded_proposal_must_pass_the_original_validator(tmp_path):
    calls = []

    def previous(call, sequence):
        proposal = strict(call["arguments"])
        calls.append(proposal)
        result = {"error": EDGE_ERROR} if sequence <= 2 else {"mask_sha256": "accepted"}
        return {
            "output": encode(result),
            "call_id": call["call_id"],
            "type": "function_call_output",
        }

    runner = SimpleNamespace(CASE=tmp_path, execute_tool_call=previous, save=lambda p, a: None)
    install(runner)

    def ask(i, doc):
        call = {"name": "submit_roads", "call_id": str(i), "arguments": encode(doc)}
        return strict(runner.execute_tool_call(call, i)["output"])

    d = example()
    first = ask(1, d)
    changed = {**d, "roads": [first["keep"], {"id": "p", "fixed_edges": [5]}]}
    second = ask(2, changed)
    assert "error" in second and "keep" in second
    assert calls[1]["roads"][0]["fixed_edges"] == [5]
    assert calls[1]["roads"][1] == d["roads"][1]
    correct = {**d, "roads": [second["keep"], {"id": "p", "fixed_edges": [3]}]}
    assert ask(3, correct) == {"mask_sha256": "accepted"}
    assert "error" in ask(4, correct)
    assert len(calls) == 3


def test_ablations_bill_invalid_submissions_and_remove_warm_start():
    from scripts.original_benchmark import bill

    calls = [
        ["open", 1003, 1000, 0, 20, 0],
        ["submit", 2003, 1000, 1000, 10, 400],
        ["retry", 2703, 2000, 700, 25, 33],
    ]
    paid, cold, steps = bill(calls)
    assert paid == 3 * 6000 + 4000 * 100 + 1700 * 2500 + 488 * 10000
    assert steps["retry"] == 6000 + 2000 * 100 + 700 * 2500 + 58 * 10000
    assert cold - paid == 1000 * 2400
    with pytest.raises(ValueError):
        bill([["submit", 1080, 0, 1070, 0, 0]])


def test_visual_regression_vetoes_even_a_cheaper_higher_f1_draft():
    from scripts.original_benchmark import bill, compare

    def case(visible):
        calls = [["submit", 103, 0, 100, visible, 0]]
        return dict(
            calls=calls,
            charged_nanos=bill(calls)[0],
            inspected=True,
            interior=0.98,
            main=0.99,
            major=0,
            unresolved_major=0,
            boxes=[],
            elapsed_s=20,
            building_probes=1,
            passed=1,
            segments=1,
        )

    current = case(10)
    current.update(interior=0.998, main=0.999)
    runs = {"NOV": {"x": case(30)}, "O0": {"x": case(20)}, "study": {"x": current}}
    assert compare(runs)["study"]["decision"] == "replicate"
    for change in (dict(major=1), dict(unresolved_major=1), dict(boxes=["B"]), dict(main=0.984)):
        runs["study"]["x"] = {**current, **change}
        assert compare(runs)["study"]["decision"] == "revert"
    for change in (dict(inspected=False), dict(charged_nanos=0), dict(main=float("nan"))):
        runs["study"]["x"] = {**current, **change}
        with pytest.raises(ValueError):
            compare(runs)
    runs["study"] = {"y": current}
    with pytest.raises(ValueError):
        compare(runs)


def test_trace_does_not_guess_or_renumber_coordinates():
    from scripts.original_marks import expand

    body = {
        "roads": [{"id": "r", "trace": [[4, 5, 1], [7, 8], [9, 6, 1]]}],
        "exclusions": [{"polygon": [[3, 2], [8, 9], [7, 6]]}],
    }
    original = deepcopy(body)
    native = expand(body)
    assert native["roads"] == [
        {"id": "r", "polygon": [[4, 5], [7, 8], [9, 6]], "fixed_edges": [0, 2]}
    ]
    assert native["exclusions"] == body["exclusions"]
    assert body == original and expand(native) == native
    for patch in (
        dict(fixed_edges=[]),
        dict(polygon=[]),
        dict(trace=[[1, 1], [3, 9]]),
        dict(trace=[[1, 1], [3, 9], [0, 0, 2]]),
        dict(trace=[[1, 1], [3, 9], [0, 0, True]]),
    ):
        with pytest.raises(ValueError):
            expand({"roads": [{**body["roads"][0], **patch}]})


def test_trace_explanation_appears_only_when_notes_are_complete():
    from scripts.original_marks import ACK, NOTE
    from scripts.original_marks import install as install_marks

    seen = []

    def invoke(call, i):
        seen.append(call)
        return {"output": {0: [], 1: encode({"message": ACK}), 2: encode({"mask_sha256": "ok"})}[i]}

    runner = SimpleNamespace(execute_tool_call=invoke)
    install_marks(runner)
    probe = {"name": "record_source_batch"}
    assert runner.execute_tool_call(probe, 0)["output"] == []
    msg = runner.execute_tool_call(probe, 1)["output"]
    assert strict(msg) == {"message": ACK + " " + NOTE}
    submit = {
        "name": "submit_roads",
        "arguments": encode({"roads": [{"trace": [[1, 3], [4, 7, 1], [9, 2]]}]}),
    }
    runner.execute_tool_call(submit, 2)
    assert strict(seen[-1]["arguments"])["roads"][0]["fixed_edges"] == [1]
    assert "trace" in strict(submit["arguments"])["roads"][0]


def test_new_source_tiles_are_byte_identical_and_reject_stale_or_partial_cases(tmp_path):
    from hashlib import sha256
    from io import BytesIO

    from scripts.original_tiles import prepare_tiles

    source = tmp_path / "source.png"
    image = Image.new("RGB", (57, 31), (88, 24, 100))
    image.putpixel((22, 3), (0, 24, 67))
    image.save(source)
    folder = tmp_path / "source_tiles"
    folder.mkdir()
    state = dict(
        source=str(source),
        source_sha256=sha256(source.read_bytes()).hexdigest(),
        phase="source",
        size_wh=list(image.size),
        tiles=[
            dict(id=f"x{x}_y0", box=[x, 0, x + 35, 31], source_status="pending") for x in (0, 22)
        ],
    )
    for wrong in (
        dict(phase="qa"),
        dict(source_sha256="0" * 64),
        dict(tiles=state["tiles"] * 2),
        dict(tiles=[dict(state["tiles"][0], id="../crop")]),
        dict(tiles=[dict(state["tiles"][0], box=[0, 0, 58, 30])]),
        dict(tiles=[dict(state["tiles"][0], source_status="checked")]),
        dict(size_wh=[64, 31]),
    ):
        with pytest.raises(ValueError):
            prepare_tiles(tmp_path, state | wrong)
        assert not list(folder.iterdir())

    receipts = prepare_tiles(tmp_path, state)
    for item, tile in zip(receipts, state["tiles"], strict=True):
        with Image.open(source) as original:
            crop = original.convert("RGB").crop(tuple(tile["box"]))
            buf = BytesIO()
            crop.save(buf, format="PNG")
        dest = folder / (tile["id"] + ".png")
        assert dest.read_bytes() == buf.getvalue()
        assert item == {"crop": str(dest), "crop_sha256": sha256(buf.getvalue()).hexdigest()}

    with pytest.raises(ValueError):
        prepare_tiles(tmp_path, state)


def test_recovery_means_only_use_complete_equal_cache_retries():
    from scripts.original_benchmark import bill, recoveries

    def arm(partial, cached=180):
        call = [
            "retry",
            253 + 10 * partial,
            cached,
            250 + 10 * partial - cached,
            41 if partial else 150,
            5,
        ]
        return {
            "call": call,
            "api_seconds": 11 if partial else 24,
            "charged_nanos": bill([call])[0],
            "used_delta": partial,
            "boxes": [],
        }

    pair = dict(
        prefix_verified=True,
        images=21,
        same_crossings=True,
        different_error_pixels=0,
        full=arm(False),
        edit=arm(True),
    )
    got = recoveries([pair])
    assert got["usd_saved_per_event"] == pytest.approx((109 * 10000 - 10 * 2500) / 1e9)
    assert got["unchanged_error_events"] == 1
    for delta in (dict(same_crossings=False), dict(different_error_pixels=1)):
        assert recoveries([pair | delta])["unchanged_error_events"] == 0

    with pytest.raises(ValueError):
        recoveries([])
    for delta in (dict(edit=arm(False)), dict(prefix_verified=False), dict(edit=arm(True, 165))):
        with pytest.raises(ValueError):
            recoveries([pair | delta])
