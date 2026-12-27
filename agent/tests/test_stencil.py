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
