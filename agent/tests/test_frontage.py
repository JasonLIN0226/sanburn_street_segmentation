"""Only verified walls may constrain a printed bank."""

import cv2
import numpy as np
import pytest
from PIL import Image

from streetops.config import Settings
from streetops.frontage import limit_frontage
from streetops.surface import topology


def scene(*, color=True, ink=True, fixed=False, elevated=False):
    rgb = np.full((480, 600, 3), (243, 240, 220), np.uint8)
    if color:
        rgb[60:420, 280:480] = [226, 165, 177]
    if ink:
        rgb[60:420, 278:283] = 25
    mask = np.zeros(rgb.shape[:2], np.uint8)
    ring = [[110, 60], [416, 60], [416, 419], [110, 419]]
    cv2.fillPoly(mask, [np.int32(ring)], 255)
    road = dict(
        polygon=ring,
        radius=9,
        fixed_edges=[0, 1, 2] if fixed else [0, 2],
        id="test",
        evidence="elevated street over warehouses" if elevated else "Building fronts",
    )
    return rgb, mask, {"roads": [road]}


@pytest.mark.parametrize("rotations", range(4))
def test_wall_constrains_street_at_different_orientations(rotations):
    rgb, mask, inv = scene()
    rgb[60:420, 369:375] = 0  # also see unrelated interior ink
    road = inv["roads"][0]
    for _ in range(rotations):
        road["polygon"] = [[y, mask.shape[1] - 1 - x] for x, y in road["polygon"]]
        rgb, mask = np.rot90(rgb), np.rot90(mask)
    out, edits = limit_frontage(Image.fromarray(rgb), mask, inv)
    assert len(edits) == 1 and edits[0]["edge"] == 1
    assert topology(mask) == topology(out)
    assert not np.any(out > mask)
    assert np.count_nonzero(mask != out) == edits[0]["removed"]
    assert np.rot90(out, -rotations)[200, 270] == 255
    assert np.rot90(out, -rotations)[200, 292] == 0


@pytest.mark.parametrize(
    "key,value", [("ink", False), ("color", False), ("fixed", True), ("elevated", True)]
)
def test_no_action_on_tint_or_line_alone_or_protected_segments(key, value):
    rgb, mask, inv = scene(**{key: value})
    out, edits = limit_frontage(Image.fromarray(rgb), mask, inv)
    assert out is mask and not edits


def test_no_cut_on_empty_or_bad_grid(tmp_path):
    rgb, mask, inv = scene()
    mask[:] = 0
    img = Image.fromarray(rgb)
    assert not limit_frontage(img, mask, inv)[1]
    with pytest.raises(ValueError, match="aligned"):
        limit_frontage(img, mask[:1], inv)
    with pytest.raises(ValueError, match="evidence"):
        Settings(tmp_path, guard="frontage")
    assert Settings(tmp_path, guard="frontage", street_policy="evidence").guard == "frontage"


def test_no_cut_on_local_disconnection():
    rgb, mask, inv = scene()
    mask[225:240, 416:580] = 255
    out, edits = limit_frontage(Image.fromarray(rgb), mask, inv)
    assert out is mask and not edits


@pytest.mark.parametrize(
    "evidence,permitted",
    [
        ("Approach ending near a bridge", True),
        ("Iron bridge across the canal", False),
        ("Deck", False),
        ("Overpass", False),
    ],
)
def test_strict_automatic_frontage_requires_banks_even_near_a_bridge(evidence, permitted):
    for ink in (False, True):
        rgb, mask, inv = scene(ink=ink)
        inv["roads"][0]["evidence"] = evidence
        protected, edits = limit_frontage(Image.fromarray(rgb), mask, inv, strict=True)
        assert bool(edits) == (ink and permitted)
        assert not np.any(protected > mask)


@pytest.mark.parametrize("turns", range(4))
def test_shorten_a_pinched_wall_only_within_its_measured_span(turns):
    from streetops.frontage import _shorter_cut
    from streetops.topology import cut

    # A slightly oblique shoulder makes a comb of small cores under erosion.
    old = np.zeros((240, 240), np.uint8)
    old[40:196, 30:211] = 255
    old[57:67, 30:32] = 0
    requested = old.copy()
    requested[40:92, 37:159] = 0
    wall = np.int32([[37, 91], [158, 91]])
    for _ in range(turns):
        old, requested = np.rot90(old), np.rot90(requested)
        wall = np.stack([wall[:, 1], 239 - wall[:, 0]], axis=1)
    origin = np.int32([81, 62])
    assert cut(old, requested) == "pinch"
    fitted, ends = _shorter_cut(old, requested, wall + origin, origin, [])
    assert cut(old, fitted) is None
    assert np.all(requested <= fitted) and np.all(fitted <= old)
    assert 0 < np.count_nonzero(old ^ fitted) < np.count_nonzero(old ^ requested)
    assert np.allclose(np.linalg.norm(ends - wall - origin, axis=1), 4)
    assert _shorter_cut(old, requested, wall + origin, origin, [ends]) is None


def test_shortening_does_not_relax_real_neck_or_break_checks():
    from streetops.frontage import _shorter_cut
    from streetops.topology import cut

    old = np.zeros((240, 240), np.uint8)
    old[30:180, 15:215] = 255
    for depth, reason in [(177, "pinch"), (180, "break")]:
        requested = old.copy()
        requested[30:depth, 70:160] = 0
        assert cut(old, requested) == reason
        assert _shorter_cut(old, requested, [[70, depth], [159, depth]], (0, 0), []) is None


def test_rejected_cut_only_retries_a_strictly_smaller_printed_frontage(monkeypatch):
    from streetops import frontage
    from streetops.topology import cut

    rgb, mask, inv = scene()
    # Preserve a two-pixel irregularity in the outside bank. Control only
    # the wall coordinates. The crop, guards, transaction and log are real.
    mask[77:87, 110:112] = 0
    wall = np.int32([[117, 44], [239, 44], [239, 122], [117, 122]])
    monkeypatch.setattr(
        frontage, "_wall", lambda rgb, m, a, *rest: wall if a[1] == 60 and a[0] == 416 else None
    )
    full, raw = limit_frontage(Image.fromarray(rgb), mask, inv)
    assert cut(mask, full) == "pinch"
    safe, rows = limit_frontage(Image.fromarray(rgb), mask, inv, strict=True)
    assert len(rows) == 1 and rows[0]["recovery"] == "shorter_span"
    assert rows[0]["envelope"] == wall.tolist()
    assert rows[0]["removed"] == np.count_nonzero(safe ^ mask) < raw[0]["removed"]
    assert np.all(full <= safe) and np.all(safe <= mask) and cut(mask, safe) is None
    inv["roads"][0]["exits"] = [{"endpoints": [[144, 88], [187, 88]]}]
    blocked, edits = limit_frontage(Image.fromarray(rgb), mask, inv, strict=True)
    assert np.array_equal(blocked, mask) and not edits


def _partial(kind="solid", *, turns=0, flip=False, shift=0):
    # Only the middle of this long bank faces a building. Its visible colour
    # continues behind the erroneous road. Both corners must remain intact.
    rgb = np.full((940, 900, 3), [214, 204, 182], np.uint8)
    ring = np.int32([[52, 40], [742, 40], [742, 890], [52, 890]])
    mask = np.zeros(rgb.shape[:2], np.uint8)
    cv2.fillPoly(mask, [ring], 255)
    a, b = (712, 310), (712 + shift, 521)
    color = (189, 147, 143)
    if kind != "ink_only":
        cv2.fillPoly(rgb, [np.int32([a, b, (819, 521), (819, 310)])], color)
    if kind == "both_sides":
        rgb[255:562, 624:819] = color
    if kind == "blank_band":
        rgb[:, 720:744] = [214, 204, 182]
    if kind == "dashes":
        for y in range(310, 516, 16):
            cv2.line(rgb, (712, y), (712, y + 6), (34, 34, 34), 3)
    elif kind != "color_only":
        cv2.line(rgb, a, b, (45, 45, 45), 4, cv2.LINE_AA)
    if kind == "crossing":
        rgb[441:480, 620:830] = [214, 204, 182]
    for _ in range(turns):
        ring = np.int32([[y, mask.shape[1] - 1 - x] for x, y in ring])
        rgb, mask = np.rot90(rgb), np.rot90(mask)
    if flip:
        ring = ring[::-1]
    road = {
        "id": "main",
        "polygon": ring.tolist(),
        "fixed_edges": [0, 2],
        "radius": 8,
        "evidence": "shop fronts",
    }
    return Image.fromarray(rgb), np.ascontiguousarray(mask), {"roads": [road]}


@pytest.mark.parametrize("turns", range(4))
@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("shift", [-7, 0, 7])
def test_one_verified_part_of_a_long_bank(turns, flip, shift):
    from streetops.frontage import verify_frontages

    image, mask, inv = _partial(turns=turns, flip=flip, shift=shift)
    assert limit_frontage(image, mask, inv, strict=True)[1] == []
    out, changes = verify_frontages(image, mask, inv, [])
    assert len(changes) == 1 and changes[0]["outcome"] == "applied"
    assert changes[0]["pixels"] == np.count_nonzero(mask ^ out)
    assert np.all(out <= mask) and topology(out) == topology(mask)
    view = np.rot90(out, -turns)
    assert view[410, 690] and not view[410, 730]
    assert view[282, 730] and view[582, 730]
    # Resuming a completed correction cannot move the frontier a second time.
    assert not verify_frontages(image, out, inv, [])[1]


@pytest.mark.parametrize("kind", ["dashes", "ink_only", "color_only", "both_sides", "blank_band"])
def test_no_local_cut_without_continuous_ink_and_two_distinct_sides(kind):
    from streetops.frontage import verify_frontages

    image, mask, inv = _partial(kind)
    out, edits = verify_frontages(image, mask, inv, [])
    assert not edits and out is mask


@pytest.mark.parametrize("why", ["fixed", "deck", "port", "other_street", "decision", "area"])
def test_verified_span_still_yields_to_other_evidence(why):
    from streetops.frontage import verify_frontages

    image, mask, inv = _partial()
    r = inv["roads"][0]
    protected = [[724, 398], [761, 398], [761, 442], [724, 442]]
    locked = []
    if why == "fixed":
        r["fixed_edges"].append(1)
    if why == "deck":
        r["evidence"] = "bridge deck"
    if why == "decision":
        locked.append(protected)
    if why == "other_street":
        inv["roads"].append(dict(r, id="branch", polygon=protected))
    if why == "port":
        r["exits"] = [{"endpoints": [[741, 375], [742, 438]]}]
    if why == "area":
        mask[:, :490] = 0
    out, edits = verify_frontages(image, mask, inv, locked)
    assert np.array_equal(out, mask)
    if why not in ("fixed", "deck"):
        assert [e["outcome"] for e in edits] == [
            {"port": "exit", "area": "area"}.get(why, "protected")
        ]
    else:
        assert not edits


def test_local_wall_cannot_span_the_opening():
    from streetops.frontage import verify_frontages

    image, mask, inv = _partial("crossing")
    out, edits = verify_frontages(image, mask, inv, [])
    assert len(edits) == 1 and not out[400, 732]
    assert np.array_equal(mask[441:480], out[441:480])


def test_wall_is_optional_when_no_paper_or_admission():
    from streetops.frontage import verify_frontages

    image, mask, inv = _partial()
    mask[:] = 0
    assert verify_frontages(image, mask, inv, [])[1] == []
    inv["roads"][0]["polygon"] = [[1, 1], [1, 1], [1, 1]]
    mask[:] = 255
    assert verify_frontages(image, mask, inv, [])[1] == []


@pytest.mark.parametrize("pieces", [1, 2, 4, 8, 16, 32])
@pytest.mark.parametrize("reverse", [False, True])
def test_strict_frontage_is_independent_of_redundant_vertices(pieces, reverse):
    from copy import deepcopy

    from streetops.frontage import verify_frontages

    image, mask, inv = _partial(flip=reverse)
    expected, changes = verify_frontages(image, mask, inv, [])
    assert len(changes) == 1 and changes[0]["outcome"] == "applied"
    points = [[742, int(y)] for y in np.linspace(40, 890, pieces + 1)]
    ring = [[52, 40], *points, [52, 890]]
    if reverse:
        ring.reverse()
    # Make the start of the polygon an interior point of the long bank.
    offset = 1 + pieces // 2
    ring = ring[offset:] + ring[:offset]
    road = inv["roads"][0]
    road["polygon"] = ring
    road["fixed_edges"] = [i for i, p in enumerate(ring) if p[1] == ring[(i + 1) % len(ring)][1]]
    original = deepcopy(inv)
    raster = np.zeros_like(mask)
    cv2.fillPoly(raster, [np.int32(ring)], 255)
    assert np.array_equal(mask, raster)
    first, cuts = limit_frontage(image, mask, inv, strict=True)
    assert not cuts and np.array_equal(first, mask)
    out, log = verify_frontages(image, first, inv, [])
    assert np.array_equal(expected, out)
    assert len(log) == 1 and log[0]["polygon"] == changes[0]["polygon"]
    assert ring[log[0]["edge"]] == points[-1 if reverse else 0]
    assert inv == original


def test_coalescing_keeps_fixed_edges_exit_tips_and_real_turns():
    from streetops.frontage import _free_banks

    # Collinear diagonal segments, a one-pixel deflection, and a reversal.
    ring = np.int32([[0, 0], [80, 40], [160, 80], [240, 120], [319, 160], [240, 120], [0, 240]])
    road = {"fixed_edges": [5, 6], "exits": [{"endpoints": None}]}

    def banks(combine=True):
        return [(i, b.tolist()) for i, _, b in _free_banks(ring, road, combine=combine)]

    ends = [(3, [319, 160]), (4, [240, 120])]
    assert banks() == [(0, [240, 120]), *ends]
    assert banks(False) == [(i, ring[i + 1].tolist()) for i in range(5)]
    road["exits"].append({"endpoints": [[160, 80], [9, 0]]})
    assert banks() == [(0, [160, 80]), (2, [240, 120]), *ends]
    road["fixed_edges"].append(1)
    assert banks() == [(0, [80, 40]), (2, [240, 120]), *ends]


def test_dense_whole_wall_uses_strict_path_only():
    rgb, mask, inv = scene()
    image = Image.fromarray(rgb)
    expected, log = limit_frontage(image, mask, inv, strict=True)
    assert len(log) == 1
    r = inv["roads"][0]
    r["polygon"][2:2] = [[416, y] for y in range(90, 419, 30)]
    r["fixed_edges"] = [0, len(r["polygon"]) - 2]
    legacy, edits = limit_frontage(image, mask, inv)
    assert not edits and np.array_equal(legacy, mask)
    out, events = limit_frontage(image, mask, inv, strict=True)
    assert np.array_equal(out, expected) and events == log


def _open_frontage(x, walls):
    rgb = np.full((940, 900, 3), [214, 204, 182], np.uint8)
    for first, last in walls:
        rgb[first : last + 1, x:819] = [189, 147, 143]
        cv2.line(rgb, (x, first), (x, last), (45, 45, 45), 4, cv2.LINE_AA)
    return Image.fromarray(rgb)


@pytest.mark.parametrize("turns", range(4))
@pytest.mark.parametrize("dense", [False, True])
def test_fit_each_printed_run_without_trimming_the_passage(turns, dense):
    from streetops.frontage import verify_frontages

    # Long walls can pass the coarse whole-edge fit even across a real entrance.
    # Shorter runs still need two local corrections, independent of vertex count.
    x, walls = (720, [(60, 435), (505, 865)]) if dense else (712, [(210, 385), (540, 745)])
    image = _open_frontage(x, walls)
    expected = None
    for split in (False, True):
        _, mask, inv = _partial()
        road = inv["roads"][0]
        if split:
            road["polygon"].insert(2, [742, 470])
            road["fixed_edges"] = [0, 3]
        for _ in range(turns):
            road["polygon"] = [[v, mask.shape[1] - 1 - u] for u, v in road["polygon"]]
            mask = np.rot90(mask)
        src = Image.fromarray(np.rot90(np.asarray(image), turns))
        pre, first = limit_frontage(src, mask, inv, strict=True)
        assert not first and np.array_equal(mask, pre)
        final, log = verify_frontages(src, pre, inv, [])
        assert [e["outcome"] for e in log] == ["applied", "applied"]
        assert topology(mask) == topology(final)
        back = np.rot90(final, -turns)
        assert not back[290, 732] and not back[650, 732]
        opening = slice(walls[0][1] + 6, walls[1][0] - 5)
        assert np.array_equal(back[opening], np.rot90(mask, -turns)[opening])
        assert np.array_equal(final, verify_frontages(src, final, inv, [])[0])
        if expected is not None:
            assert np.array_equal(expected, final)
        expected = final


def test_each_side_of_an_opening_still_requires_independent_admission():
    from streetops.frontage import verify_frontages

    _, mask, inv = _partial()
    image = _open_frontage(712, [(210, 385), (540, 745)])
    locked = [[[709, 630], [748, 630], [748, 670], [709, 670]]]
    out, log = verify_frontages(image, mask, inv, locked)
    assert sorted(x["outcome"] for x in log) == ["applied", "protected"]
    assert not out[290, 732] and np.array_equal(mask[394:], out[394:])
    large = _open_frontage(712, [(60, 435), (505, 865)])
    out, log = verify_frontages(large, mask, inv, [])
    assert [x["outcome"] for x in log] == ["area", "area"]
    assert np.array_equal(mask, out)
