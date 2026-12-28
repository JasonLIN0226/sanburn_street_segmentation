"""Native ink, mask containment and vetoes using unlabelled artificial blocks."""

import cv2
import numpy as np
import pytest
from PIL import Image

from streetops import material


def block(angle=0, depth=99, segments=5, *, gap=0, mark=None, shift=0, scale=1.0, flip=False):
    size = round(1560 * scale)
    matrix = cv2.getRotationMatrix2D((780, 780), angle, scale)
    matrix[:, 2] += size / 2 - 780

    def xy(pts):
        return np.rint(np.float64(pts) @ matrix[:, :2].T + matrix[:, 2]).astype(np.int32)

    def rect(x, y, w, h):
        return xy([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])

    x, y = 440 + shift, 1000
    width = 680
    ink = (33, 30, 28)
    paper = (224, 218, 201)
    page = np.full((size, size, 3), paper, np.uint8)
    mask = np.zeros((size, size), np.uint8)
    wall = rect(x, y, width, depth + 92)
    body = rect(x, y, width, depth)
    shade = (216, 164, 153)
    cv2.fillPoly(page, [wall], shade)
    stroke = max(3, round(5 * scale))
    cv2.polylines(page, [wall], True, ink, stroke)
    for k in range(1, 4):
        p = x + k * width / 4
        cv2.line(page, *xy([[p, y], [p, y + depth + 92]]), ink, stroke)
    if gap:
        cv2.fillPoly(page, [rect(x + 340 - gap // 2, y - 20, gap, depth + 120)], paper)
    if mark == "parallel":
        cv2.line(page, *xy([[x, y - 15], [x + width, y - 15]]), ink, max(1, round(2 * scale)))
    if mark == "broken":
        for z in np.arange(x + 30, x + width - 20, 60):
            cv2.fillPoly(page, [rect(z, y - 6, 10, 12)], shade)
    if mark == "colour":
        cv2.fillPoly(page, [rect(x, y - 160, width, 145)], shade)
    if mark == "break":
        cv2.fillPoly(page, [rect(x + 321, y - 10, 12, 18)], shade)
    if mark == "void":
        cv2.fillPoly(page, [rect(x + 6, y + 6, 45, depth - 9)], paper)
    edges = [[t, y + depth] for t in np.linspace(184, 1376, segments + 1)[::-1]]
    poly = xy([[184, 224], [1376, 224], *edges])
    if flip:
        poly = poly[::-1].copy()
    cv2.fillPoly(mask, [poly], 255)
    truth = mask.copy()
    cv2.fillPoly(truth, [body], 0)
    r = dict(polygon=poly.tolist(), fixed_edges=[], exits=[], evidence="", id="road")
    inv = dict(roads=[r])
    return Image.fromarray(page), mask, inv, truth


@pytest.mark.parametrize(
    "angle,scale", [(0, 1), (27, 1), (90, 1), (153, 1), (-47, 1), (18, 0.7), (18, 1.25)]
)
def test_alignment_uses_the_whole_wall_at_native_scale(angle, scale):
    img, mask, inv, truth = block(angle, scale=scale)
    original = mask.copy()
    legacy, old = material.inspect(img, mask, inv)
    new, items = material.inspect(img, mask, inv, align=True)
    (event,) = items
    assert event["outcome"] == "applied" and event["seed"] == old[0]["polygon"]
    signal = event["alignment"]
    assert 0.94 * signal["span_px"] <= signal["ink_samples"] <= signal["span_px"]
    assert event["pixels"] == cv2.countNonZero(mask ^ new)
    assert event["includes_seed"] and not np.any(new & ~legacy)
    assert np.array_equal(mask, original) and np.all(new <= mask)
    assert cv2.countNonZero(new ^ truth) < 0.2 * cv2.countNonZero(legacy ^ truth)
    assert not np.any(cv2.erode(truth, np.ones((7, 7), np.uint8)) & ~new)


def test_same_wall_after_reversing_and_resampling_the_draft():
    results = []
    for count, reverse in [(1, False), (9, True), (33, False)]:
        img, mask, inv, _ = block(segments=count, flip=reverse, mark="parallel", shift=-80)
        new, events = material.inspect(img, mask, inv, align=True)
        assert events[0]["alignment"] and new[970, 750] and not new[1020, 750]
        results.append(new)
    assert all(np.array_equal(results[0], m) for m in results[1:])


@pytest.mark.parametrize(
    "case",
    [
        dict(gap=40),
        dict(gap=100),
        dict(mark="broken"),
        dict(mark="break"),
        dict(mark="void"),
        dict(mark="colour"),
    ],
)
def test_ambiguous_wall_never_expands_the_seed(case):
    img, mask, inv, _ = block(**case)
    old, prior = material.inspect(img, mask, inv)
    new, events = material.inspect(img, mask, inv, align=True)
    assert np.array_equal(old, new) and events == prior


def test_the_end_may_stop_before_a_veto_with_no_overwrite():
    img, mask, inv, _ = block()
    veto = [[409, 960], [563, 960], [563, 1110], [409, 1110]]
    held, old = material.inspect(img, mask, inv, [veto])
    assert np.array_equal(held, mask) and old[0]["protected_by"] == ["prior_polygon"]
    new, events = material.inspect(img, mask, inv, [veto], align=True)
    assert events[0]["alignment"] and events[0]["outcome"] == "applied"
    assert np.array_equal(mask[960:1111, 409:564], new[960:1111, 409:564])
    assert not new[1040, 850]


@pytest.mark.parametrize("why", ["degraded", "middle", "deck", "fixed", "overlap", "budget"])
def test_cannot_bypass_protections(why):
    img, mask, inv, _ = block(segments=1)
    owner = inv["roads"][0]
    blocked = []
    if why == "middle":
        blocked = [[[750, 950], [800, 950], [800, 1150], [750, 1150]]]
    if why == "deck":
        owner["evidence"] = "A viaduct over buildings"
    if why == "fixed":
        owner["fixed_edges"] = [2]
    if why == "overlap":
        inv["roads"].append(dict(polygon=owner["polygon"], id="other"))
    if why == "budget":
        mask[:420] = 0
    old, base = material.inspect(img, mask, inv, blocked, advisory=why == "degraded")
    new, events = material.inspect(img, mask, inv, blocked, align=True, advisory=why == "degraded")
    assert np.array_equal(old, new)
    assert all("alignment" not in e for e in events)
    if why == "budget":
        assert events[0]["alignment_veto"] == "area"
    else:
        assert events == base
    if why in {"degraded", "deck", "middle"}:
        assert np.array_equal(new, mask)


def test_overlapping_windows_and_zoom_keep_native_coordinates(monkeypatch):
    """A displaced crop and a second scaling of submitted points must both fail."""
    import base64
    import json
    from io import BytesIO

    from streetops.agent import VisionAgent

    height, width = 2471, 3029
    y, x = np.ogrid[:height, :width]
    rgb = np.empty((height, width, 3), np.uint8)
    rgb[:, :, 0] = (x // 11) % 256
    rgb[:, :, 1] = (y // 9) % 256
    rgb[:, :, 2] = ((x + y) // 33) % 256
    polygon = [[202, 800], [2450, 800], [2790, 874], [2790, 1050], [200, 1050]]
    zoom = [2150, 660, 2820, 1250]
    verified = []

    class Inspect:
        def call(self, step, guide, content, tools, *args, **kwargs):
            if step == "survey.0":
                return dict(
                    name="remember_map",
                    arguments=dict(landmarks=[], regions=[dict(box=zoom, question="Check bank.")]),
                )
            assert step == "sheet.0.0"
            assert json.loads(content[0]["text"])["native_wh"] == [width, height]
            for tag, img in zip(content[1::2], content[2::2], strict=True):
                item = json.loads(tag["text"])
                a, b, c, d = item["box"]
                source = Image.fromarray(rgb[b:d, a:c])
                size = (c - a, d - b) if item.get("native") else (1536, 1536)
                assert list(size) == item["display_wh"]
                expected = BytesIO()
                source.resize(size, Image.Resampling.LANCZOS).save(
                    expected, "JPEG", quality=96, subsampling=0
                )
                assert base64.b64decode(img["image_url"].split(",")[1]) == expected.getvalue()
                verified.append(item["box"])
            road = dict(
                id="street",
                name="Main",
                polygon=polygon,
                evidence="Both banks.",
                continuation="Stops at a block.",
                obstacles=[],
                exits=[],
                radius=10,
            )
            return dict(
                name="trace_map",
                arguments=dict(
                    roads=[road], exclusions=[], unresolved=[], aliases=[], dismissed=[]
                ),
            )

    monkeypatch.setattr("streetops.focus.focus", lambda agent, plan, *a: (plan, []))
    agent = VisionAgent(
        Image.fromarray(rgb),
        Inspect(),
        lambda *a, **k: None,
        lambda: None,
        memory="evidence",
        street_policy="evidence",
        guard="bank_alignment",
    )
    result = agent.compact()
    assert verified[-1] == zoom and len(verified) == 5
    assert {tuple(v[:2]) for v in verified[:-1]} == {
        (x, y) for x in (0, width - 2304) for y in (0, height - 2304)
    }
    assert result["roads"][0]["polygon"] == polygon


def test_only_a_disjoint_independently_certified_piece_can_be_recovered():
    from test_material import scene

    rgb, mask, _ = scene()
    source = Image.fromarray(rgb)
    inv = {"roads": []}
    veto = [[280, 550], [330, 550], [330, 712], [280, 712]]
    a, b = material.inspect(source, mask, inv, [veto], align=True)
    assert np.array_equal(a, mask) and b[0]["outcome"] == "deck"
    out, rec = material.inspect(source, mask, inv, align=True, held=[veto])
    (item,) = rec
    assert item["outcome"] == "applied" and item["cells"] >= 2
    assert item["partitioned_from"] == b[0]["polygon"]
    assert material.review_alert(item, source.size)["kind"] == "escalation"
    assert np.array_equal(out[:, :331], mask[:, :331])
    assert np.all(out <= mask) and not out[630, 380] and not out[630, 480]
    assert item["pixels"] == cv2.countNonZero(out ^ mask)
    for kwargs in [dict(advisory=True), dict(protected=[veto]), dict(align=False)]:
        new, rows = material.inspect(
            source, mask, inv, **({"held": [veto], "align": True} | kwargs)
        )
        assert np.array_equal(new, mask) and rows[0]["outcome"] == "deck"


def test_cannot_shrink_a_veto_to_one_room():
    from test_material import scene

    rgb, mask, _ = scene()
    veto = [[260, 530], [430, 530], [430, 720], [260, 720]]
    out, records = material.inspect(
        Image.fromarray(rgb), mask, {"roads": []}, held=[veto], align=True
    )
    assert np.array_equal(mask, out)
    assert records[0]["outcome"] == "deck" and "partitioned_from" not in records[0]


def test_joint_cut_is_exact_not_a_bounding_box_or_two_independent_writes():
    from streetops.stencil import PolygonEdit, _commit

    mask = np.zeros((270, 300), np.uint8)
    mask[20:195, 10:280] = 255
    a = [[42, 110], [170, 110], [170, 211], [42, 211]]
    b = [[80, 132], [238, 132], [238, 213], [80, 213]]
    base = PolygonEdit("remove", "closed_ink", a)
    wall = PolygonEdit("remove", "solid_wall", b)
    union = mask.copy()
    for poly in [a, b]:
        cv2.fillPoly(union, [np.int32(poly)], 0)
    changed = cv2.countNonZero(mask ^ union)
    veto = [[[50, 111], [58, 111], [58, 117], [50, 117]]]
    for limit, guards, reason in [(changed - 1, [], "area"), (changed, veto, "deck")]:
        trial = mask.copy()
        code, count = _commit(trial, wall, [], guards, limit, baseline=mask, seed=base)
        assert (code, count) == (reason, 0) and np.array_equal(trial, mask)
    trial = mask.copy()
    code, count = _commit(trial, wall, [], [], changed, baseline=mask, seed=base)
    assert (code, count) == ("applied", changed) and np.array_equal(trial, union)
    assert trial[120, 205] and trial[120, 60] == 0
