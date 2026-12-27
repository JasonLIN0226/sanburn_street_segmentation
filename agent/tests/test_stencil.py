import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from streetops.render import render
from streetops.stencil import PolygonEdit, apply, cells, repair, seams


def road(ring, edge):
    return dict(
        id="x",
        name="street",
        evidence="bank",
        continuation="",
        exits=[],
        polygon=ring,
        fixed_edges=list(range(4)),
        inferred_edges=[dict(index=edge, via="junction")],
    )


def scene():
    image = Image.new("RGB", (1000, 750), "ivory")
    roads = [
        road([[30, 190], [501, 190], [501, 515], [30, 515]], 1),
        road([[512, 191], [960, 191], [960, 515], [512, 515]], 3),
    ]
    mask = np.zeros(image.size[::-1], np.uint8)
    for item in roads:
        cv2.fillPoly(mask, [np.int32(item["polygon"])], 255)
    return image, mask, roads


def test_join_and_cut_native_ring_replays_exactly():
    image, draft, roads = scene()
    before = draft.copy()
    ImageDraw.Draw(image).rectangle([655, 275, 810, 423], fill="salmon", outline="black", width=5)
    result, edits = repair(image, draft, dict(roads=roads), [])
    assert np.array_equal(before, draft)
    assert [e["action"] for e in edits] == ["add", "remove"]
    assert result[300, 507] == 255 and result[342, 773] == 0 and result[256, 720] == 255
    for e in edits:
        assert e["outcome"] == "applied" and e["pixels"] > 500
        cv2.fillPoly(before, [np.int32(e["polygon"])], 255 if e["action"] == "add" else 0)
    assert np.array_equal(before, result)
    again, _ = repair(image, result, dict(roads=roads), [])
    assert np.array_equal(again, result)


def test_join_requires_clear_paper_two_ends_and_explicit_evidence():
    image, mask, roads = scene()
    assert len(list(seams(image, mask, roads))) == 1
    for color in ("black", "orange"):
        ImageDraw.Draw(image).rectangle([501, 190, 512, 515], fill=color)
        assert not list(seams(image, mask, roads))
    image, mask, roads = scene()
    mask[:, 512:] = 0
    assert not list(seams(image, mask, roads))
    image, mask, roads = scene()
    roads[0]["inferred_edges"][0]["via"] = "frame"
    assert not list(seams(image, mask, roads))


def test_fitted_cut_vetoes_repair_and_keeps_mask_unchanged():
    image, _, roads = scene()
    inv = dict(
        roads=roads,
        exclusions=[
            dict(polygon=[[505, 220], [508, 220], [508, 450], [505, 450]], fixed_edges=[], radius=5)
        ],
        unresolved=[],
    )
    fitted = []
    mask, _, _ = render(image, inv, fitted_cuts=fitted)
    assert len(fitted) == 1 and len(fitted[0]) > 4
    result, edits = repair(image, mask, inv, fitted)
    assert edits[0]["outcome"] == "excluded" and np.array_equal(result, mask)


@pytest.mark.parametrize("outline,fill", [(None, "salmon"), ("black", "ivory")])
def test_tint_and_ink_are_both_required(outline, fill):
    image, mask, _ = scene()
    ImageDraw.Draw(image).rectangle([654, 282, 804, 425], fill=fill, outline=outline, width=5)
    assert not list(cells(image, mask))


@pytest.mark.parametrize(
    "action,poly,outcome",
    [
        ("add", [[56, 20], [120, 20], [120, 70], [56, 70]], "detached"),
        ("add", [[46, 144], [85, 192], [58, 211], [89, 141]], "invalid"),
        ("add", [[-1, 198], [60, 125], [25, 190]], "invalid"),
        ("add", [[10, 10], [21, 10], [21, 10], [9, 100]], "invalid"),
        ("remove", [[345, 168], [359, 168], [359, 550], [345, 550]], "break"),
        ("remove", [[0, 12], [975, 12], [975, 689], [0, 689]], "area"),
    ],
)
def test_invalid_or_unsafe_geometry_is_never_committed(action, poly, outcome):
    _, mask, roads = scene()
    out, items = apply(mask, [PolygonEdit(action, "test", poly)], roads, [])
    assert items[0]["outcome"] == outcome
    assert np.array_equal(mask, out)


def test_preserve_elevated_decks_blank_sheets_and_input_limits():
    image, mask, roads = scene()
    roads[0]["evidence"] = "Continuous elevated deck across a lower structure"
    edit = PolygonEdit("remove", "test", [[80, 218], [161, 218], [161, 314], [80, 314]])
    assert apply(mask, [edit], roads, [])[1][0]["outcome"] == "deck"
    assert repair(image, mask * 0, dict(roads=[]), [])[1] == []
    with pytest.raises(ValueError):
        apply(mask, [edit] * 17, roads, [])
    with pytest.raises(ValueError):
        repair(image, mask[:5], dict(roads=[]), [])
    with pytest.raises(ValueError):
        apply(mask > 0, [edit], roads, [])


@pytest.mark.parametrize("reverse", [False, True])
def test_real_shoulder_requires_continuous_wall_and_clear_paper(reverse):
    from streetops.frontage import shoulders

    img = Image.new("RGB", (1100, 1060), "ivory")
    ring = [[162, 319], [925, 319], [925, 925], [162, 925]]
    record = road(ring[::-1] if reverse else ring, 1)
    record.update(fixed_edges=[1, 3], radius=12)
    mask = np.zeros(img.size[::-1], np.uint8)
    cv2.fillPoly(mask, [np.int32(ring)], 255)
    draw = ImageDraw.Draw(img)
    draw.rectangle([125, 92, 953, 270], fill="salmon")
    assert not list(shoulders(img, mask, [record]))
    draw.line([125, 270, 953, 270], fill="black", width=4)
    (p,) = shoulders(img, mask, [record])
    # A fill that would exceed the transaction budget stays a proposal.
    narrow = mask.copy()
    narrow[575:, :] = 0
    assert (
        apply(narrow, [PolygonEdit("add", "printed_shoulder", p)], [record], [])[1][0]["outcome"]
        == "area"
    )
    out, actions = apply(mask, [PolygonEdit("add", "printed_shoulder", p)], [record], [])
    assert actions[0]["outcome"] == "applied"
    assert out[280, 420] and not out[269, 420] and not out[310, 133]
    draw.line([140, 309, 956, 309], fill="black", width=4)
    assert not list(shoulders(img, mask, [record]))


def test_fill_stops_at_an_unconfirmed_opening_or_fixed_edge():
    from streetops.frontage import shoulders

    img = Image.new("RGB", (1050, 810), "ivory")
    ring = [[125, 330], [896, 330], [896, 600], [125, 600]]
    item = road(ring, 0)
    mask = np.zeros(img.size[::-1], np.uint8)
    cv2.fillPoly(mask, [np.int32(ring)], 255)
    draw = ImageDraw.Draw(img)
    draw.rectangle([82, 92, 941, 265], fill="salmon", outline="black", width=5)
    assert not list(shoulders(img, mask, [item]))
    item["inferred_edges"][0]["via"] = "width"
    assert len(list(shoulders(img, mask, [item]))) == 1
    draw.rectangle([450, 112, 580, 299], fill="ivory")
    assert not list(shoulders(img, mask, [item]))


@pytest.mark.parametrize("angle", [0, 23, 53, -30])
def test_four_wall_vote_is_offered_a_whole_footprint_even_when_a_label_touches_ink(angle):
    from streetops.frontage import fit_enclosure

    img = np.full((620, 620, 3), 247, np.uint8)
    mat = cv2.getRotationMatrix2D((300, 300), angle, 1)

    def rotated(points):
        return np.int32(np.rint(cv2.transform(np.float32([points]), mat)[0]))

    raw = rotated([[192, 218], [386, 218], [386, 366], [192, 366]])
    cell = rotated(
        [
            [196, 222],
            [252, 222],
            [252, 249],
            [275, 249],
            [275, 222],
            [382, 222],
            [382, 362],
            [196, 362],
        ]
    )
    cv2.fillPoly(img, [raw], (250, 192, 75))
    assert fit_enclosure(Image.fromarray(img), cell.tolist()) == cell.tolist()
    cv2.polylines(img, [raw], True, (35, 31, 26), 4)
    cv2.line(img, *rotated([[260, 218], [260, 249]]), (45, 44, 43), 6)
    p = np.int32(fit_enclosure(Image.fromarray(img), cell.tolist()))
    assert len(p) == 4 and cv2.isContourConvex(p)
    assert 0.94 < cv2.contourArea(p) / cv2.contourArea(raw) < 1.06
