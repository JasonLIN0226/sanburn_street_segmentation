"""No labels or network. Counterfactual prints in the same local coordinate frame."""

import json

import cv2
import numpy as np
import pytest
from PIL import Image
from test_discovery import _agent, sample

from streetops.discovery import complete
from streetops.reconstruct import rebuild
from streetops.scheduling import Temporary
from streetops.stencil import Link, PolygonEdit, apply, footprint


def street():
    image = np.full((464, 720, 3), [245, 239, 225], np.uint8)
    old = np.zeros(image.shape[:2], np.uint8)
    old[142:303, 10:131] = 255
    old[142:303, 620:700] = 255
    for y in (142, 302):
        cv2.line(image, (10, y), (699, y), (40, 40, 40), 3)
    cap = (np.float64([130, 142]), np.float64([130, 302]), np.float64([1, 0]), 160.0)
    ring = [[118, 142], [632, 142], [632, 302], [118, 302]]
    return image, old, cap, ring


def wall(image, x1, y1, x2, y2, fill=(219, 141, 111)):
    cv2.rectangle(image, (x1, y1), (x2, y2), fill, -1)
    cv2.rectangle(image, (x1, y1), (x2, y2), (30, 30, 33), 3)


def raster(q, old, ring):
    current = Link("add", "tangent", q.polygon, q.mouths, ring)
    ink = footprint(current, old, np.int32([0, 0]))
    initial = np.zeros_like(ink)
    cv2.fillPoly(initial, [np.int32(ring)], 255)
    assert not (ink & ~initial).any()
    return ink


@pytest.mark.parametrize("shade", [(219, 141, 111), (241, 232, 204), (39, 39, 39)])
@pytest.mark.parametrize("side", ["north", "south"])
def test_retains_both_sides_of_notch_and_never_paints_over_wall(shade, side):
    image, old, cap, ring = street()
    y, b = (71, 174) if side == "north" else (268, 364)
    wall(image, 350, y, 456, b, shade)
    cv2.putText(image, "12", (363, y + 68), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (49, 47, 39), 2)
    fitted = rebuild(Image.fromarray(image), old, ring, cap, True)
    assert fitted.method == "follow_wall" and len(fitted.mouths) == 2
    ink = raster(fitted, old, ring)
    assert not ink[y : b + 1, 350:457].any()
    assert ink[216, 142:620].all() and ink[149, 185] and ink[287, 562]


def test_stop_at_central_obstruction_never_resume_on_the_far_side():
    image, old, cap, ring = street()
    wall(image, 386, 178, 463, 266)
    q = rebuild(Image.fromarray(image), old, ring, cap, True)
    assert q.method == "stop_before_wall" and len(q.mouths) == 1
    ink = raster(q, old, ring)
    assert ink[215, 157:349].all() and not ink[:, 386:].any()
    wall(image, 182, 151, 225, 266)
    q = rebuild(Image.fromarray(image), old, ring, cap, True)
    assert q.method == "obstructed" and not q.polygon


def test_light_paper_scanner_rim_and_printed_dot_are_not_buildings():
    image, old, cap, ring = street()
    cv2.circle(image, (320, 240), 16, (5, 5, 5), -1)
    cv2.putText(image, "72", (464, 202), cv2.FONT_HERSHEY_SIMPLEX, 1, (12, 12, 12), 3)
    image[:, 605:618] = [40, 38, 34]
    q = rebuild(Image.fromarray(image), old, ring, cap, True)
    assert q.method == "original" and q.polygon == ring
    with pytest.raises(ValueError):
        rebuild(Image.fromarray(image), old[:123], ring, cap, True)


def approvals(*args):
    step, policy, inputs, tools, cap = args
    assert step == "repair.0" and len(tools) == 1 and "actual end" in policy
    assert cap == 1536 and tools[0]["name"] == "decide_polygons"
    assert "polygon" not in json.dumps(tools[0]["parameters"])
    n = json.loads(inputs[0]["text"])["targets"]
    return dict(
        name="decide_polygons",
        arguments=dict(
            votes=[
                dict(
                    target=i,
                    verdict="street" if i == 1 else "keep",
                    fact="Check the actual printed bank.",
                )
                for i in range(1, n + 1)
            ]
        ),
    )


def test_end_to_end_rebuild_and_semantic_veto():
    image, mask, inv = sample()
    pixels = np.asarray(image).copy()
    wall(pixels, 272, 136, 357, 194)
    agent = _agent(Image.fromarray(pixels), approvals)
    agent.guard = "reconstruct"
    out, proposals, records = complete(agent, mask, inv, [])
    assert proposals[0]["method"] == "follow_wall" and records[0]["outcome"] == "applied"
    assert out[230, 212:435].all() and not out[180:195, 272:358].any()
    assert records[0]["pixels"] == np.count_nonzero(out != mask)
    assert proposals[0]["previous_polygon"] != records[0]["polygon"]

    def veto(*args):
        response = approvals(*args)
        response["arguments"]["votes"][0]["verdict"] = "keep"
        return response

    agent.gateway.call = veto
    rejected, p, edits = complete(agent, mask, inv, [])
    assert not edits and np.array_equal(rejected, mask) and p[0]["verdict"] == "keep"


def test_blocked_shapes_cost_no_vote_and_outage_cannot_publish_changes():
    im, mask, inv = sample()
    agent = _agent(im, lambda *a: pytest.fail("Blocked geometry should not incur a vote"))
    agent.guard = "reconstruct"
    inv["exclusions"] = [dict(polygon=[[278, 134], [316, 134], [316, 275], [278, 275]])]
    out, p, edits = complete(agent, mask, inv, [])
    assert not edits and out is mask and p[0]["reason"] == "excluded"

    def paused(*args):
        raise Temporary("circuit")

    agent.gateway.call = paused
    inv["exclusions"] = []
    out, p, edits = complete(agent, mask, inv, [])
    assert not edits and out is mask and p[0]["outcome"] == "circuit"


def test_guarded_transaction_uses_prevote_extent_and_keeps_decks():
    old = np.zeros((340, 400), np.uint8)
    old[45:255, 53:358] = 255
    deck = [[58, 93], [198, 93], [198, 162], [58, 162]]
    inventory = [dict(polygon=deck, evidence="elevated bridge")]
    patch = PolygonEdit("remove", "closed_ink", [[66, 64], [91, 64], [91, 145], [66, 145]])
    unchanged, records = apply(old, [patch], inventory, [], strict=True, frontages=[0])
    assert records[0]["outcome"] == "deck" and np.array_equal(old, unchanged)
    preview, dry = apply(old, [patch, patch], [], [], strict=True, preview=True)
    assert preview is old and [q["outcome"] for q in dry] == ["eligible", "eligible"]
    after, records = apply(old, [patch, patch], [], [], strict=True)
    assert [q["outcome"] for q in records] == ["applied", "overlap"]
    assert old[96, 82] and not after[96, 82]


def test_area_cap_ends_on_a_measured_bank_never_an_arbitrary_crop():
    from streetops.reconstruct import Fit, limit_fit

    image, old, cap, ring = street()
    old[:, 620:] = 0
    image[:, 390:] = 245
    source = Image.fromarray(image)
    original = Fit(ring, [[[130, 142], [130, 302]]], "original")
    stopped = limit_fit(source, old, ring, cap, original, 50000)
    assert stopped.method == "bank_end" and 380 <= max(q[0] for q in stopped.polygon) <= 392
    assert np.count_nonzero(raster(stopped, old, ring)) <= 50000
    # No available real boundary within budget -> hold the oversized action.
    assert limit_fit(source, old, ring, cap, original, 20000) is original
    assert (
        limit_fit(Image.new("RGB", source.size, "white"), old, ring, cap, original, 50000)
        is original
    )


def test_surface_cannot_trim_a_validated_action_again():
    from streetops.surface import inner_surface

    mask = np.zeros((200, 260), np.uint8)
    mask[60:140, 24:230] = 255
    scan = np.full(mask.shape, 240, np.uint8)
    scan[60:63, 24:230] = 5
    locked = [[[140, 60], [205, 60], [205, 93], [140, 93]]]
    out, info = inner_surface(Image.fromarray(scan), mask, dict(roads=[]), locked=locked)
    assert info["protected_edits"] == 1 and info["removed_px"] > 0
    assert np.array_equal(out[:, 140:206], mask[:, 140:206]) and out[60, 73] == 0


def test_advertised_veto_label_does_not_override_approved_area_or_exit():
    im, mask, inv = sample()
    mask[:160, :] = 0
    mask[310:, :] = 0
    agent = _agent(im, lambda *a: pytest.fail("No vote on an oversized link"))
    agent.guard = "reconstruct"
    out, proposals, edits = complete(agent, mask, inv, [])
    assert not edits and out is mask
    assert proposals[0]["reason"] == "area" and proposals[0]["outcome"] == "held"


def test_surface_leaves_an_identified_bridge_untouched():
    from streetops.surface import inner_surface

    mask = np.zeros((185, 268), np.uint8)
    mask[60:140, 24:230] = 255
    scan = np.full(mask.shape, 240, np.uint8)
    scan[60:63, 24:230] = 5
    bridge = dict(
        polygon=[[128, 60], [229, 60], [229, 139], [128, 139]],
        evidence="viaduct",
        exits=[],
        fixed_edges=[],
    )
    out, info = inner_surface(Image.fromarray(scan), mask, dict(roads=[bridge]), strict=True)
    assert info["removed_px"] and np.array_equal(mask[:, 128:], out[:, 128:])
    assert not out[60, 77]


def test_native_views_are_bounded_and_include_the_obstructed_end_without_repainting():
    import base64
    import io

    from streetops.adjudicate import Option, views

    image = Image.new("RGB", (3250, 1050), "white")
    mask = np.zeros((1050, 3250), np.uint8)
    mask[390:620, :261] = 255
    full = [[248, 390], [2980, 390], [2980, 619], [248, 619]]
    fitted = [
        [248, 390],
        [650, 390],
        [650, 448],
        [817, 448],
        [817, 390],
        [1452, 390],
        [1452, 420],
        [1528, 420],
        [1528, 390],
        [2470, 390],
        [2470, 619],
        [248, 619],
    ]
    mouths = [[[260, 390], [260, 619]]]
    edit = Link("add", "tangent", fitted, mouths, full)
    notes = []
    context = list(views(image, mask, [Option(edit)], local=True, details=notes))
    assert len(notes) == 2 and all(q["target"] == 1 for q in notes)
    assert sum(c["type"] == "input_image" for c in context) == 6
    terminal = next(i for i, q in enumerate(notes) if q["box"][0] < 2470 < q["box"][2])
    a, b, u, v = notes[terminal]["box"]
    assert u - a == v - b == 512 and u - 2470 > 128
    raw = [c for c in context if c["type"] == "input_image"][2 + 2 * terminal : 4 + 2 * terminal]

    def raster_view(c):
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(c["image_url"].split(",")[1]))))

    assert np.all(raster_view(raw[0]) > 245)
    painted = raster_view(raw[1])
    assert painted[500 - b, 2440 - a, 2] < 150 and painted[500 - b, 2510 - a, 2] > 245
    # A full-size contact and an unchanged shape do not get additional views.
    unchanged = Link("add", "tangent", full, mouths, full)
    assert (
        sum(p["type"] == "input_image" for p in views(image, mask, [Option(unchanged)], local=True))
        == 2
    )
    small = Image.new("RGB", (620, 710), "white")
    proposal = [[24, 240], [455, 240], [455, 374], [24, 374]]
    edited = [[24, 240], [288, 240], [288, 374], [24, 374]]
    option = Link("add", "tangent", edited, [[[24, 240], [24, 374]]], proposal)
    assert (
        sum(
            p["type"] == "input_image"
            for p in views(small, mask[:710, :620], [Option(option)], local=True)
        )
        == 2
    )


def test_terminal_evidence_is_symmetric_and_a_frame_clip_is_not_a_printed_stop():
    from streetops.reconstruct import Fit, end_evidence

    scan, old, cap, ring = street()
    fit = Fit(ring, [[[130, 142], [130, 302]]], "original")

    def category(pixels):
        return end_evidence(Image.fromarray(pixels), pixels.shape[:2], cap, fit)

    assert category(scan) == "paired_banks"
    for row in (142, 302):
        single = scan.copy()
        single[row - 4 : row + 5] = 245
        assert category(single) == "unconfirmed"
        assert category(single[:, :633]) == "unconfirmed"
        single[:, 633:] = 245
        assert category(single) == "printed_end"
    assert (
        end_evidence(Image.fromarray(scan), old.shape, cap, Fit(ring, fit.mouths * 2, "original"))
        == "second_mouth"
    )


@pytest.mark.parametrize("pair", [True, False])
def test_positive_vote_alone_cannot_create_an_unconfirmed_end(pair):
    from streetops.discovery import Proposal, _vote

    image, old, inv = sample(through=False)
    paper = np.asarray(image).copy()
    if not pair:
        paper[265:274] = 239
    agent = _agent(Image.fromarray(paper), approvals)
    agent.guard = "reconstruct"
    ring = [[198, 180], [394, 180], [394, 268], [198, 268]]
    cap = (np.float64([210, 180]), np.float64([210, 268]), np.float64([1, 0]), 88.0)
    # Original coarse support and a confident vote are deliberately identical.
    q = Proposal("tangent", ring, [0.89, 0.89], False, 0, False, True)
    out, rows, edits = _vote(agent, old, inv, [(q, cap)], strict=True)
    assert len(rows) == 1 and rows[0]["verdict"] == "street"
    if pair:
        assert rows[0]["end_evidence"] == "paired_banks" and edits[0]["outcome"] == "applied"
        assert out[202, 365]
    else:
        assert rows[0]["reason"] == "unconfirmed_end" and rows[0]["outcome"] == "held"
        assert not edits and np.array_equal(out, old)
