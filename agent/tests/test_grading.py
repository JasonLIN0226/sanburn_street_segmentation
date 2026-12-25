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
    v2 = evaluate_manifest(path, review_px=10)
    assert v2["summary"]["review"] == dict(
        radius_px=10,
        macro_boundary_f1=dict(mean=1, n=1),
        outside_px=0,
        outside_fp_px=0,
        outside_fn_px=0,
        patch_count=0,
        patch_fp_count=0,
        patch_fn_count=0,
        patch_px=0,
        patch_fp_px=0,
        patch_fn_px=0,
    )
    with pytest.raises(ValueError, match="review radii"):
        aggregate([v2["records"][0], report["records"][1]])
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


def test_one_job_grader_ignores_edited_versions_and_keeps_references_out(
    store, queued, tmp_path, monkeypatch
):
    import shutil

    from streetops import artifacts, cli
    from streetops.contracts import Correction
    from streetops.worker import run_one

    assert run_one(store) == "review"
    draft = store.revision(queued, 1)
    ref = tmp_path / "reference.png"
    shutil.copyfile(artifacts.verify(store, queued, draft) / "mask.png", ref)
    correction = Correction(
        revision=1,
        mask_sha256=draft["mask"],
        reason="fixture",
        strokes=[dict(mode="erase", radius=4, points=[[70, 60]])],
    )
    assert artifacts.correct(store, queued, "synthetic", correction) == 2
    monkeypatch.setenv("STREETOPS_LIVE", "1")
    args = [
        "--data",
        str(store.root),
        "grade",
        queued,
        str(ref),
        "--source",
        "synthetic",
        "--policy",
        "test",
    ]
    out = tmp_path / "score.json"
    events = store.events(queued)
    obj = cli.execute(
        cli.parser().parse_args(
            args + ["--out", str(out), "--expected-scan-sha256", store.job(queued)["source"]]
        )
    )
    assert obj["latest_revision"] == 2 and obj["revision_scored"] == 1
    assert obj["scores"]["iou"] == 1 and obj["release_decision"] is None
    assert obj["scores"]["review"]["radius_px"] == 15
    assert obj["scores"]["review"]["outside_px"] == 0
    v2 = cli.execute(cli.parser().parse_args(args + ["--review-px", "20"]))
    assert v2["scores"]["review"]["radius_px"] == 20
    assert str(tmp_path) not in out.read_text()
    assert obj["scan_binding"] == "external_digest"
    assert events == store.events(queued) and store.ledger()["requests"] == 0
    with pytest.raises(FileExistsError):
        cli.execute(cli.parser().parse_args(args + ["--out", str(out)]))
    with pytest.raises(ValueError, match="does not match"):
        cli.execute(cli.parser().parse_args(args + ["--expected-scan-sha256", "0" * 64]))
    with pytest.raises(ValueError, match="outside"):
        cli.execute(cli.parser().parse_args(args + ["--out", str(store.root / "leak")]))
    anchors = tmp_path / "anchors.json"
    anchors.write_text("[[1,2]]")
    with pytest.raises(ValueError, match="Anchors"):
        cli.execute(cli.parser().parse_args(args + ["--anchors", str(anchors)]))


@pytest.mark.parametrize("tol", [0, 2, 5, 10, 15, 20])
def test_boundary_attribution_agrees_with_independent_distance_grader(tol):
    from streetops.evaluation import boundary_changes, paired_boundary_hits

    ref = np.zeros((1012, 133), bool)
    ref[20:557, 9:93] = True
    ref[755:, 25:119] = True
    old = np.roll(ref, 5, axis=0)
    alt = np.roll(ref, 6, axis=1)
    arms = [old, alt, ref, ref & False]
    y, x, hits = paired_boundary_hits(ref, arms, tol)
    changes = boundary_changes(hits)
    for row, mask in zip(changes, arms, strict=True):
        assert row["recall"] == score(mask, ref, (tol,))[f"boundary_r_{tol}"]
        assert (
            row["retained"] + row["lost"] + row["gained"] + row["missed_by_both"]
            == len(x)
            == len(y)
        )
        assert row["net"] == pytest.approx((row["recall"] - changes[0]["recall"]) * len(y))
    assert not changes[0]["lost"] and not changes[0]["gained"]
    assert changes[-1]["retained"] == 0 and changes[-2]["missed_by_both"] == 0


def test_paired_boundaries_use_the_full_grid_and_exact_radius():
    from streetops.evaluation import boundary_changes, paired_boundary_hits

    ref = np.zeros((12, 12), bool)
    ref[4, 4] = True
    old = np.zeros_like(ref)
    old[7, 8] = True
    new = np.zeros_like(ref)
    new[7, 9] = True
    y, x, hits = paired_boundary_hits(ref, [old, new], 5)
    assert list(zip(x, y, strict=True)) == [(4, 4)]
    assert hits[:, (x < 6) & (y < 6)].tolist() == [[True], [False]]
    assert boundary_changes(hits)[1]["lost"] == 1
    assert boundary_changes(paired_boundary_hits(new & False, [old, new])[2])[1]["recall"] is None
    with pytest.raises(ValueError):
        paired_boundary_hits(ref, [old[:4], new])
    with pytest.raises(ValueError):
        paired_boundary_hits(ref, [old, new], -1)


@pytest.mark.parametrize("distance", [0, 5, 6, 10, 11, 15, 16, 20, 21, 750])
def test_review_band_direction_radius_and_strip_seams(distance):
    from streetops.evaluation import REVIEW_RADII, review_bands, review_counts

    p = np.zeros((1400, 36), np.uint8)
    r = p.copy()
    p[511, 14] = 255
    r[511 + distance, 14] = 255
    levels = review_bands(p, r)
    assert levels[511, 14] == sum(distance > k for k in REVIEW_RADII)
    assert levels[511 + distance, 14] == -levels[511, 14]
    for radius in REVIEW_RADII:
        expected = int(distance > radius)
        assert review_counts(levels, radius) == dict(
            radius_px=radius,
            outside_px=2 * expected,
            outside_fp_px=expected,
            outside_fn_px=expected,
        )


def test_review_exact_disk_unequal_masks_and_empty_streets():
    p = np.zeros((600, 37), np.uint8)
    r = p.copy()
    p[511, 1] = p[0, 0] = 255
    r[523, 10] = 255  # 9-12-15 diagonal
    v = score(p, r, review_px=15)
    assert v["review"]["outside_px"] == v["review"]["outside_fp_px"] == 1
    assert v["review"]["boundary_f1"] == pytest.approx(2 / 3)
    assert v["iou"] == 0
    assert score(p, r, review_px=10)["review"]["outside_px"] == 3
    empty = 0 * p
    assert score(p, empty, review_px=20)["review"] == dict(
        radius_px=20,
        boundary_f1=None,
        outside_fp_px=2,
        outside_fn_px=0,
        outside_px=2,
        patch_count=0,
        patch_fp_count=0,
        patch_fn_count=0,
        patch_px=0,
        patch_fp_px=0,
        patch_fn_px=0,
    )
    assert score(empty, r, review_px=15)["review"]["outside_fn_px"] == 1
    assert score(empty, empty, review_px=15)["review"]["outside_px"] == 0
    with pytest.raises(ValueError, match="radius"):
        score(p, r, review_px=15.0)


def test_tolerance_cannot_turn_a_broken_link_into_a_pass():
    r = np.zeros((70, 90), bool)
    r[20:40, :] = True
    p = r.copy()
    p[:, 45] = False
    v = score(p, r, review_px=15, anchors=[[[10, 30], [70, 30]]])
    assert v["review"]["outside_px"] == 0
    assert v["review"]["boundary_f1"] == 1
    assert v["topology"]["broken"] == 1 and v["topology"]["agreement"] == 0
    assert v["changed_pixels"] == 20


@pytest.mark.parametrize("radius", [5, 10, 15, 20])
def test_disk_opening_matches_direct_boolean_disk_on_seams_and_edges(radius):
    import cv2

    from streetops.evaluation import review_patches

    p = np.zeros((1090, 180), np.uint8)
    p[:95, :87] = 255
    p[400:1000, 11 : 11 + 2 * radius] = 255
    p[480:600, 110:170] = 255
    r = np.zeros_like(p)
    r[622:741, 110:178] = 255
    r[1002:, 20:88] = 255
    stats, labels = review_patches(p, r, radius)
    dy, dx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    kernel = (dy**2 + dx**2 <= radius**2).astype(np.uint8)
    for v, tag, one, other in [(1, "fp", p, r), (2, "fn", r, p)]:
        direct = cv2.morphologyEx(
            one & ~other, cv2.MORPH_OPEN, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
        )
        assert np.array_equal(direct > 0, labels == v)
        assert int(np.count_nonzero(direct)) == stats[f"patch_{tag}_px"]
        assert stats[f"patch_{tag}_count"] == 2
    assert stats["patch_count"] == 4
    assert not labels[420:999, 11 : 11 + 2 * radius].any()
    assert stats["patch_px"] == np.count_nonzero(labels)


def test_patch_counts_separate_directions_and_exact_disk_with_no_clipping():
    from streetops.evaluation import review_patches

    y, x = np.ogrid[-15:16, -15:16]
    disk = x * x + y * y <= 15 * 15
    p = np.zeros((31, 62), bool)
    p[:, :31] = disk
    r = p[:, ::-1]
    stats, pix = review_patches(p, r, 15)
    assert stats["patch_count"] == 2
    assert np.array_equal(pix, p.astype(np.uint8) + 2 * r)
    assert review_patches(p[1:], r[1:], 15)[0]["patch_count"] == 0
    with pytest.raises(ValueError):
        review_patches(p[:20], r, 15)
    with pytest.raises(ValueError):
        review_patches(p, r, 7)
