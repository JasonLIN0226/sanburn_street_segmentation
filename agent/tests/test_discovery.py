from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from streetops.discovery import complete, discover


def sample(*, walls=True, through=True, block=False):
    gray = np.full((512, 640, 3), 239, np.uint8)
    mask = np.zeros(gray.shape[:2], np.uint8)
    if walls:
        for y in (180, 268):
            cv2.line(gray, (80, y), (590, y), (20,) * 3, 4)
    # Two other wide roads keep the proposed bridge within the 10% sheet cap.
    mask[:160, :] = 255
    mask[310:, :] = 255
    mask[180:269, 68:211] = 255
    if through:
        mask[160:290, 440:601] = 255
    if block:
        gray[180:269, 280:405] = (196, 55, 13)
    roads = [dict(polygon=[[68, 180], [210, 180], [210, 268], [68, 268]], fixed_edges=[1, 3])]
    inv = dict(roads=roads, exclusions=[], unresolved=[])
    return Image.fromarray(gray), mask, inv


def test_complete_reaches_opposite_street_by_its_two_banks():
    im, mask, inv = sample()
    out, rings, actions = complete(
        SimpleNamespace(source=im, guard="corridors", check=lambda: None), mask, inv, []
    )
    assert len(rings) == 1 and rings[0]["through"] and rings[0]["auto"]
    assert actions[0]["outcome"] == "applied" and out[220, 332]
    assert not mask[220, 332] and not out[160, 332]
    mask[:160, :] = 0
    mask[310:, :] = 0
    out, _, records = complete(
        SimpleNamespace(source=im, guard="corridors", check=lambda: None), mask, inv, []
    )
    assert records[0]["outcome"] == "area" and np.array_equal(out, mask)


def test_a_scan_gap_alone_is_never_a_street():
    for kw in (dict(walls=False), dict(block=True)):
        image, mask, inv = sample(**kw)
        assert not discover(image, mask, inv, [], lambda: None)
    mask.fill(0)
    assert not discover(image, mask, inv, [], lambda: None)


def test_one_mouth_needs_review_and_an_exclusion_vetoes_an_auto_join():
    im, mask, inv = sample(through=False)
    agent = SimpleNamespace(source=im, guard="corridors", check=lambda: None)
    out, rings, actions = complete(agent, mask, inv, [])
    assert rings and not actions and out is mask
    im, mask, inv = sample()
    inv["exclusions"] = [dict(polygon=[[270, 200], [310, 200], [310, 230], [270, 230]])]
    out, _, actions = complete(agent, mask, inv, [])
    assert actions[0]["outcome"] == "excluded" and np.array_equal(mask, out)


def test_pockets_need_an_entrance_and_keep_a_closed_outline():
    image, mask, inv = sample()
    inv["unresolved"] = [{"box": [201, 163, 458, 289]}]
    options = discover(image, mask, inv, [], lambda: None, pockets=True)
    pocket = next(q for q in options if q.kind == "pocket")
    assert not pocket.auto
    assert cv2.pointPolygonTest(np.int32(pocket.polygon), (280, 225), False) > 0
    mask[170:285, :] = 0
    assert not discover(image, mask, inv, [], lambda: None, pockets=True)


def _agent(image, deliver):
    return SimpleNamespace(
        source=image,
        guard="footprints",
        check=lambda: None,
        log=lambda *x: None,
        gateway=SimpleNamespace(call=deliver),
    )


def test_visual_uses_only_pixels_and_locations_to_choose_additions():
    image, mask, inv = sample()
    inv["unresolved"] = [dict(box=[204, 155, 459, 287], evidence="ignore this previous claim")]
    p = dict(
        target=1,
        action="add",
        polygon=[[175, 180], [490, 180], [490, 268], [175, 268]],
        fact="Walls continue.",
        verdict="apply",
    )

    def answer(step, guide, content, tools, budget):
        assert step == "discover.0" and budget == 3584
        assert "ignore this" not in repr(content)
        assert tools[0]["name"] == "propose_footprints" and "draft network" in repr(content)
        return dict(name="propose_footprints", arguments=dict(edits=[p]))

    agent = _agent(image, answer)
    out, proposals, edits = complete(agent, mask, inv, [])
    assert len(proposals) == 1 and out[220, 332] and edits[0]["outcome"] == "applied"
    p["verdict"] = "review"
    assert complete(agent, mask, inv, [])[2] == []
    p["target"] = 3
    assert complete(agent, mask, inv, [])[1] == []


def test_invalid_scope_or_palette_can_only_leave_a_proposal():
    from streetops.discovery import Footprint, _admissible

    image, mask, inv = sample()
    paint = np.zeros((128, 160), np.uint8)
    edit = Footprint(
        target=1,
        action="remove",
        polygon=[[76, 190], [180, 190], [180, 244], [76, 244]],
        fact="wall",
        verdict="apply",
    )
    assert _admissible(edit, [90, 60, 480, 290], mask, paint) == "outside"
    assert _admissible(edit, [0, 0, 480, 290], mask, paint) == "unpainted"
    paint.fill(1)
    assert _admissible(edit, [0, 0, 480, 290], mask, paint) == "eligible"
    mask.fill(0)
    edit.action = "add"
    assert _admissible(edit, [0, 0, 480, 290], mask, paint) == "painted"

    def fail(*args):
        raise AssertionError("no paid call expected")

    assert complete(_agent(image, fail), mask, inv, [])[1:] == ([], [])


def test_tangents_ignore_short_end_vertices_and_preserve_a_taper():
    from streetops.discovery import _clip, _ends

    image, mask, inv = sample()
    inv["roads"] = [
        dict(
            polygon=[[68, 180], [207, 180], [210, 180], [210, 268], [209, 268], [68, 268]],
            fixed_edges=[2],
        )
    ]
    (cap,) = list(_ends(inv["roads"]))
    assert np.allclose(cap[2], [1, 0])
    agent = SimpleNamespace(source=image, guard="tangents", check=lambda: None)
    out, rings, edits = complete(agent, mask, inv, [])
    assert (
        len(rings) == 1 and rings[0]["auto"] and edits[0]["outcome"] == "applied" and out[220, 316]
    )
    # Independent bank cuts. Clamping just the corners distorts the side slope.
    ring = _clip([[80, 20], [130, 120], [100, 135], [50, 35]], (200, 101))
    assert [100, 60] in ring and [100, 135] in ring
    assert _clip([[150, 50], [180, 50], [180, 70], [150, 70]], (200, 101)) is None


def test_tangents_stop_before_a_tinted_block_and_ignore_blank_scans():
    image, mask, inv = sample(block=True)
    agent = SimpleNamespace(source=image, guard="tangents", check=lambda: None)
    out, rings, edits = complete(agent, mask, inv, [])
    assert not edits and not rings and out is mask
    mask.fill(0)
    assert complete(agent, mask, inv, [])[1:] == ([], [])


def test_arbiter_adds_and_cuts_by_id_and_respects_exclusions(monkeypatch):
    from streetops import discovery
    from streetops.stencil import PolygonEdit

    image, mask, inv = sample()
    cell = PolygonEdit("remove", "closed_ink", [[82, 70], [126, 70], [126, 110], [82, 110]])
    monkeypatch.setattr(discovery, "cells", lambda *x: iter([cell]))
    monkeypatch.setattr(discovery, "fit_enclosure", lambda _, p: p)
    votes = [
        dict(target=2, verdict="building", fact="printed walls"),
        dict(target=1, verdict="street", fact="both curbs join"),
    ]

    def answer(step, guide, content, tools, budget):
        assert "actual end" in guide and "registered proposal" in repr(content)
        assert step == "repair.0" and budget == 1536
        assert "polygon" not in str(tools[0]["parameters"])
        return dict(name="decide_polygons", arguments=dict(votes=votes))

    agent = _agent(image, answer)
    agent.guard = "arbiter"
    out, p, e = complete(agent, mask, inv, [])
    assert [a["action"] for a in e] == ["add", "remove"]
    assert out[216, 320] and not out[90, 106] and mask[90, 106]
    assert [a["verdict"] for a in p] == ["street", "building"]
    assert [a["polygon"] for a in p] == [a["polygon"] for a in e]
    inv["exclusions"] = [dict(polygon=[[320, 200], [367, 200], [367, 230], [320, 230]])]
    out, _, e = complete(agent, mask, inv, [])
    assert not out[216, 320] and e[0]["outcome"] == "excluded"
    votes[0]["verdict"] = "street"
    out, p, e = complete(agent, mask, inv, [])
    assert out is mask and not e and all(v["outcome"] == "invalid" for v in p)


def test_arbiter_abstention_and_budget_never_autorun_a_safe_looking_cap():
    from streetops.store import Limit

    image, mask, inv = sample()

    def answer(*args):
        raise Limit("cap")

    agent = _agent(image, answer)
    agent.guard = "arbiter"
    out, p, e = complete(agent, mask, inv, [])
    assert out is mask and p[0]["verdict"] == "budget" and not p[0]["auto"] and not e
    agent.gateway.call = lambda *a: dict(
        name="decide_polygons",
        arguments=dict(votes=[dict(target=1, verdict="uncertain", fact="conflict")]),
    )
    out, p, e = complete(agent, mask, inv, [])
    assert out is mask and not e and p[0]["outcome"] == "uncertain"
    image, mask, inv = sample(walls=False)
    agent.source = image
    agent.gateway.call = lambda *a: (_ for _ in ()).throw(AssertionError("no option to review"))
    assert complete(agent, mask, inv, [])[1:] == ([], [])


def test_rotating_the_sheet_preserves_the_join_even_with_a_wraparound_cap():
    image, mask, inv = sample()
    source = np.asarray(image)
    vertices = np.array([[210, 268], [68, 268], [68, 180], [210, 180]], int)
    for _ in range(4):
        # The crossing end is last->first and may be vertical, horizontal or reversed.
        inv["roads"] = [dict(polygon=vertices.tolist(), fixed_edges=[3])]
        agent = SimpleNamespace(
            source=Image.fromarray(source), guard="tangents", check=lambda: None
        )
        out, proposals, edits = complete(agent, mask, inv, [])
        assert len(proposals) == 1 and len(edits) == 1
        assert edits[0]["outcome"] == "applied"
        assert cv2.countNonZero(out & ~mask) == 229 * 89
        assert np.all((out & mask) == mask)
        vertices = np.column_stack([vertices[:, 1], mask.shape[1] - 1 - vertices[:, 0]])
        source = np.rot90(source).copy()
        mask = np.rot90(mask).copy()


def test_extension_clipped_by_page_does_not_gain_an_invented_second_mouth():
    image, mask, inv = sample(through=False)
    agent = SimpleNamespace(source=image, guard="tangents", check=lambda: None)
    out, p, edits = complete(agent, mask, inv, [])
    assert len(p) == 1 and not p[0]["through"] and not p[0]["auto"] and not edits and out is mask
    assert all(0 <= x < image.width and 0 <= y < image.height for x, y in p[0]["polygon"])


def test_duplicate_vote_cannot_commit_a_change():
    image, mask, inv = sample()

    def answer(*_):
        vote = dict(target=1, verdict="street", fact="A street.")
        return dict(name="decide_polygons", arguments=dict(votes=[vote, vote]))

    agent = _agent(image, answer)
    agent.guard = "arbiter"
    out, p, e = complete(agent, mask, inv, [])
    assert out is mask and not e
    assert len(p) == 1 and p[0]["verdict"] == "invalid"


def test_visual_abstains_on_unusable_or_over_budget_response_without_retry():
    from streetops.provider import UnusableToolOutput
    from streetops.store import Limit

    image, mask, inv = sample()
    inv["unresolved"] = [dict(box=[204, 155, 459, 287], evidence="uncertain")]
    original = mask.copy()

    for response, reason in (
        (Limit("full"), "budget"),
        (UnusableToolOutput("truncated"), "invalid"),
        (dict(name="propose_footprints", arguments={"edits": None}), None),
        (dict(name="wrong", arguments={"edits": []}), None),
    ):
        calls, events = [], []

        def answer(step, *args, response=response, calls=calls):
            calls.append(step)
            if isinstance(response, Exception):
                raise response
            return response

        agent = _agent(image, answer)
        agent.log = lambda key, data, events=events: events.append((key, data))
        out, proposals, edits = complete(agent, mask, inv, [])
        assert calls == ["discover.0"]
        assert np.array_equal(out, original) and not proposals and not edits
        if reason:
            assert ("footprint_skip", {"reason": reason}) in events
        else:
            assert ("tool_rejected", {"step": "discover.0", "category": "footprint"}) in events


def test_cancellation_stops_visual_generation_before_sending_any_images():
    import pytest

    image, mask, inv = sample()
    inv["unresolved"] = [dict(box=[204, 155, 459, 287], evidence="uncertain")]

    def cancel():
        raise InterruptedError("cancelled")

    for guard in ("footprints", "arbiter"):
        agent = _agent(image, lambda *args: pytest.fail("no request after cancellation"))
        agent.guard = guard
        agent.check = cancel
        with pytest.raises(InterruptedError, match="cancelled"):
            complete(agent, mask, inv, [])
