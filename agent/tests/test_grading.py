import json

import numpy as np
import pytest
from PIL import Image

from streetops.contracts import Observation, Plan, check_plan, tiles
from streetops.evaluation import aggregate, evaluate_manifest, score
from streetops.masks import binary, decode_labelme, digest, labelme


@pytest.mark.parametrize("kind", ["empty", "one", "full", "corner", "hole", "random"])
def test_labelme_round_trip(kind):
    pixels = np.zeros((35, 58), np.uint8)
    if kind == "one":
        pixels[20, 15] = 1
    elif kind == "full":
        pixels[:] = 255
    elif kind == "corner":
        pixels[0, 0] = pixels[-1, -1] = 255
    elif kind == "hole":
        pixels[10:30, 4:20] = 1
        pixels[12:23, 5:11] = 0
    elif kind == "random":
        pixels = np.random.default_rng(18).integers(0, 2, pixels.shape)
    doc = labelme(pixels)
    doc["imagePath"] = "../../no-such-file.jpg"
    assert np.array_equal(pixels > 0, decode_labelme(doc))


def test_polygon_with_hole_and_label_mapping():
    d = dict(
        imageWidth=12,
        imageHeight=12,
        shapes=[
            dict(points=[[0, 0], [11, 0], [11, 11], [0, 11]], label="road"),
            dict(shape_type="rectangle", points=[[4, 4], [7, 8]], label="island"),
        ],
    )
    with pytest.raises(ValueError, match="Unmapped"):
        decode_labelme(d)
    assert decode_labelme(d, positive=["road"], negative=["island"]).sum() == 124
    with pytest.raises(ValueError):
        decode_labelme(d, positive=["road"], negative=["road"])
    d["shapes"][0]["points"][0][0] = -1
    with pytest.raises(ValueError):
        decode_labelme(d, positive=["road"], negative=["island"])


@pytest.mark.parametrize(
    "data",
    [
        np.array([[0, 255, 1]]),
        np.array([[0, -1, 1]]),
        np.array([[2]]),
        np.zeros((2, 2, 3), dtype=np.uint8),
        np.array([[0.1]]),
        np.zeros((1, 0), int),
    ],
)
def test_invalid_masks(data):
    with pytest.raises(ValueError):
        binary(data)


def test_wrong_embedded_bounds():
    d = labelme(np.ones((5, 4), int))
    d["shapes"][0]["points"][1][0] -= 1
    with pytest.raises(ValueError):
        decode_labelme(d)


def test_empty_and_no_prediction():
    p = np.zeros((2, 3), int)
    r = p.copy()
    both = score(p, r)
    assert both["iou"] is both["dice"] is both["boundary_f1_2"] is None
    assert not both["empty_false_alarm"]
    r[1, 2] = 1
    missed = score(p, r)
    assert missed["iou"] == missed["recall"] == missed["boundary_f1_5"] == 0
    assert missed["precision"] is None
    wrong = score(r, p)
    assert wrong["empty_false_alarm"] and wrong["fp"] == 1 and wrong["iou"] is None


def test_f1_kappa_and_connectivity():
    p = np.array([[0, 1], [0, 1]])
    r = np.array([[0, 1], [1, 0]])
    result = score(p, r)
    assert (
        result["iou"] == 1 / 3 and result["precision"] == result["recall"] == result["dice"] == 0.5
    )
    assert result["kappa"] == 0
    r = np.array([[1, 1, 1, 0, 0, 1, 1, 1, 1]])
    p = np.array([[1, 0, 1, 1, 1, 1, 1, 1, 0]])
    a = [[[0, 0], [2, 0]], [[2, 0], [6, 0]], [[6, 0], [8, 0]]]
    m = score(p, r, anchors=a)["topology"]
    assert m == dict(pairs=3, broken=1, merged=1, missing=1, agreement=0)
    with pytest.raises(ValueError):
        score(p, r, anchors=[[[4, 0], [6, 0]]])
    with pytest.raises(ValueError):
        score(p, r[:, 0:5])


def test_euclidean_boundary_halo_and_exact_radius():
    a = np.zeros((1060, 45), int)
    b = a.copy()
    a[511, 12] = a[1022, 12] = 1
    b[515, 15] = b[1026, 15] = 1
    result = score(a, b, tolerances=(4, 5))
    assert result["boundary_f1_4"] == 0 and result["boundary_f1_5"] == 1


def test_frozen_manifest_and_test_contamination(tmp_path):
    cases = []
    for i in (0, 1):
        im = np.zeros((12, 8), np.uint8)
        im[:5] = 255 * i
        f = tmp_path / f"{i}.png"
        Image.fromarray(im).save(f)
        cases.append(
            dict(
                sheet=f"map{i}",
                source="manual_legacy",
                split="dev",
                policy="v1",
                prediction=f.name,
                reference=f.name,
                scan=f.name,
                prediction_sha256=digest(f),
                reference_sha256=digest(f),
                scan_sha256=digest(f),
            )
        )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(cases))
    report = evaluate_manifest(path)
    assert report["summary"]["macro_positive"]["iou"] == dict(mean=1, n=1)
    assert report["summary"]["empty"] == 1
    a, b = report["records"]
    for rows in ([a, a], [a, b | {"split": "test"}], [a, b | {"source": "assisted"}], []):
        with pytest.raises(ValueError):
            aggregate(rows)
    cases[0]["split"] = "test"
    path.write_text(json.dumps(cases))
    with pytest.raises(ValueError, match="independent"):
        evaluate_manifest(path)
    cases[0]["reference_sha256"] = "2" * 64
    path.write_text(json.dumps(cases))
    with pytest.raises(ValueError, match="hash"):
        evaluate_manifest(path)


@pytest.mark.parametrize("w,h", [(1, 1), (2304, 2304), (2305, 2400), (6450, 7650), (16384, 2048)])
def test_tiles_exact_cover_and_perimeter_first(w, h):
    plan = tiles(w, h)
    inside = False
    xs, ys = set(), set()
    for t in plan:
        if not t["sides"]:
            inside = True
        assert not inside or not t["sides"]
        x, y, x1, y1 = t["box"]
        xs.add((x, x1))
        ys.add((y, y1))
    assert len(xs) * len(ys) == len({tuple(x["box"]) for x in plan}) == len(plan)
    for intervals, length in ((xs, w), (ys, h)):
        items = sorted(intervals)
        assert items[0][0] == 0 and items[-1][1] == length
        assert all(left < r and r - left <= 2304 for left, r in items)
        assert all(items[i][1] - items[i + 1][0] >= 192 for i in range(len(items) - 1))


def test_missing_ids_and_obstacle_handling(inventory):
    inv = inventory
    note = Observation(tile_id="x0_y0", **(inv.pop("tiles")["x0_y0"] | {"roads": ["old", "plot"]}))
    doc = Plan(**inv, aliases=[dict(draft_id="old", road_id="oak")], dismissed=[])
    with pytest.raises(ValueError, match="every observed"):
        check_plan(doc, [note], (180, 120))
    doc = Plan(
        **inv,
        aliases=[dict(draft_id="old", road_id="oak")],
        dismissed=[dict(id="plot", box=None, evidence="parcel only")],
    )
    out = check_plan(doc, [note], (180, 120))
    assert out["tiles"]["x0_y0"]["roads"] == ["oak"]
    assert out["unresolved"][-1]["id"] == "plot"
    doc.roads[0].polygon[0][0] = -1
    with pytest.raises(ValueError):
        check_plan(doc, [note], (180, 120))
