"""Street choices, frontage checks and verified building labels are separate outcomes."""

import json
from pathlib import Path
from statistics import mean

import numpy as np
import pytest
from PIL import Image

from scripts.review_interior import bounds, check_sites, compare, evaluate, review_regions
from streetops.masks import digest

ROOT = Path(__file__).resolve().parents[1]


def test_margin_is_removed_before_matching_in_both_directions():
    r = np.zeros((60, 100), bool)
    p = r.copy()
    # One retained cell touches a prediction outside the crop, one the reverse.
    r[12, 10] = p[12, 9] = True
    p[42, 89] = r[42, 90] = True
    r[0:6, :] = p[54:, :] = True
    q, d = compare(p, r, (100, 60), tolerance=3)
    assert q["interior_ltrb"] == [10, 6, 90, 54]
    assert d.shape == (48, 80) and d[6, 0] == -1 and d[36, -1] == 1
    assert (q["missed"], q["extra"], q["reviewed"], q["predicted"]) == (1, 1, 1, 1)
    assert q["miss_rate"] == q["extra_rate"] == 1


def test_fraction_denominators_and_actual_edits():
    r = np.zeros((70, 80), bool)
    r[20:30, 10:50] = True
    pre = r.copy()
    pre[20:30, 10:20] = False
    pre[45:50, 20:40] = True
    p = r.copy()
    p[20:30, 10:15] = False
    p[45:50, 20:30] = True
    p[55, 20:30] = True
    q, d = compare(p, r, (80, 70), before=pre, tolerance=0)
    assert q["miss_rate"] == 50 / 400
    assert q["extra_rate"] == 60 / 410
    assert q["iou"] == 350 / 460
    assert q["review_edits"] == dict(
        added=100,
        added_kept=50,
        deleted=100,
        deleted_repainted=50,
        added_missed_beyond=50,
        deleted_repainted_beyond=50,
    )
    assert np.count_nonzero(d) == 110


def test_actual_history_edits_inside_uncertainty_do_not_count_as_material():
    current = np.zeros((48, 48), bool)
    current[20:28, 20:28] = True
    before = np.roll(current, 2, axis=0)
    q, _ = compare(before, current, (48, 48), tolerance=2, before=before)
    assert q["review_edits"] == dict(
        added=16,
        added_kept=0,
        deleted=16,
        deleted_repainted=16,
        added_missed_beyond=0,
        deleted_repainted_beyond=0,
    )


def test_native_tolerance_preserves_subgrid_scale_and_raw_iou():
    r = np.zeros((20, 20), bool)
    p = r.copy()
    r[6, 6] = True
    p[6, 9] = p[7, 9] = True
    q, _ = compare(p, r, (100, 100))
    assert q["missed"] == 0 and q["extra"] == 1 and q["raw_extra"] == 2
    assert q["iou"] == 0
    q, _ = compare(p, r, (100, 100), tolerance=14)
    assert q["missed"] == 1 and q["extra"] == 2


def test_missing_and_extra_do_not_turn_empty_masks_into_perfect_agreement():
    r = np.zeros((50, 50), bool)
    q, d = compare(r, r, (50, 50))
    assert q["miss_rate"] is q["extra_rate"] is q["iou"] is None
    assert review_regions({"empty": d}, (50, 50), r.shape) == []
    p = r.copy()
    p[26, 26] = True
    q, _ = compare(p, r, (50, 50))
    assert q["extra_rate"] == 1 and q["miss_rate"] is None
    q, _ = compare(r, p, (50, 50))
    assert q["miss_rate"] == 1 and q["extra_rate"] is None


def test_regions_preserve_singletons_and_count_each_variant_separately():
    x = np.zeros((64, 80), np.int8)
    y = x.copy()
    x[0, 0] = -1
    x[0, 4] = 1
    y[0, 0] = -1
    y[-1, -1] = 1
    groups = review_regions({"a": x, "b": y}, (500, 400), (80, 100))
    assert len(groups) == 2
    assert groups[0]["size"] == 2 and groups[0]["box"][:2] == [10, 8]
    assert groups[0]["counts"] == dict(a=[1, 1], b=[1, 0])
    assert groups[1]["size"] == 1 and groups[1]["counts"] == dict(a=[0, 0], b=[0, 1])
    with pytest.raises(ValueError):
        review_regions({"bad": x[:-1]}, (500, 400), (80, 100))


def test_sites_remain_separate_and_partial_margin_boxes_drop_as_a_whole():
    p = np.zeros((60, 60), bool)
    p[10, 10:20] = True
    p[22, 22] = True
    items = [
        dict(category="core", identifier="a", boxes=[[10, 10, 20, 20]]),
        dict(category="frontage", identifier="b", boxes=[[20, 20, 30, 30], [31, 31, 38, 38]]),
        dict(category="projection", identifier="c", boxes=[[5, 10, 8, 13], [10, 10, 20, 20]]),
    ]
    assert check_sites(p, items) == {
        "core": dict(sites=1, hits=1, any_overlap=1),
        "frontage": dict(sites=1, hits=0, any_overlap=1),
    }
    for bad in [
        items[:1] * 2,
        [dict(items[0], boxes=[[20, 20, 30, 30], [29, 20, 40, 30]])],
        [dict(items[0], boxes=[[0.1, 10, 12, 22]])],
    ]:
        with pytest.raises(ValueError):
            check_sites(p, bad)


def test_footprint_overlap_uses_native_mask_even_when_review_grid_is_coarse(tmp_path):
    def png(name, a):
        p = tmp_path / name
        Image.fromarray(a.astype("uint8") * 255).save(p)
        return p

    m = np.zeros((100, 100), bool)
    src = png("source.png", m)
    ref = png("reference.png", m[::5, ::5])
    m[1:5, :] = True
    m[51, 51] = True
    pred = png("pred.png", m)
    m[51, 52] = True
    footprints = png("buildings.png", m)
    assert "building_area" not in evaluate(src, ref, pred)
    sites = tmp_path / "samples.json"
    spec = dict(source_sha256=digest(src), native=[100, 100], sites=[])
    sites.write_text(json.dumps(spec))
    result = evaluate(src, ref, pred, before=ref, sites=sites, buildings=footprints)
    assert result["predicted"] == 0
    assert result["building_area"] == dict(building_px=2, overlap_px=1, fraction=0.5)
    sites.write_text(json.dumps(dict(spec, source_sha256="wrong")))
    with pytest.raises(ValueError, match="source"):
        evaluate(src, ref, pred, sites=sites)
    with pytest.raises(ValueError, match="native"):
        evaluate(src, ref, pred, buildings=ref)
    with pytest.raises(ValueError, match="exact source"):
        evaluate(src, ref, ref)


@pytest.mark.parametrize("margin", [-1, 50, 51, float("nan")])
def test_invalid_margin(margin):
    with pytest.raises(ValueError):
        bounds((50, 50), margin)


def test_rejects_distortion_mismatched_masks_and_invalid_radius():
    m = np.zeros((40, 40), bool)
    with pytest.raises(ValueError, match="Distorted"):
        compare(m, m, (80, 40))
    with pytest.raises(ValueError, match="aligned"):
        compare(m, m, (40, 40), before=m[:-1])
    with pytest.raises(ValueError, match="aligned"):
        compare(m, m[:-1], (40, 40))
    with pytest.raises(ValueError, match="tolerance"):
        compare(m, m, (40, 40), tolerance=-1)


def test_published_rates_reconstruct_from_counts_and_match_trial_costs():
    def report(name):
        return json.loads((ROOT / "evaluation" / "reports" / name).read_bytes())

    grade = report("interior-a04.json")
    sheets = grade["sheets"]
    assert sum(sheet["regions"] for sheet in sheets) == 28
    receipts = report("sol-a04.json")["total"]
    receipts["tiles"] = report("sol-a04-control.json")["total"]
    assert set(grade["summary"]) == set(receipts) == {"old", "tiles", "blind", "memo"}
    for a, entry in grade["summary"].items():
        rows = [sheet["arms"][a] for sheet in sheets]
        for q, sheet in zip(rows, sheets, strict=True):
            assert q["miss_rate"] == q["missed"] / sheet["reviewed"]
            assert q["extra_rate"] == q["extra"] / q["predicted"]
            tp = sheet["reviewed"] - q["raw_missed"]
            assert tp == q["predicted"] - q["raw_extra"]
            assert q["iou"] == tp / (sheet["reviewed"] + q["raw_extra"])
        for field in ("miss_rate", "extra_rate", "iou"):
            assert entry[field] == pytest.approx(mean(q[field] for q in rows))
        for field in ("missed", "extra"):
            assert entry[field] == sum(q[field] for q in rows)
        for field in (
            "added_kept",
            "deleted_repainted",
            "added_missed_beyond",
            "deleted_repainted_beyond",
        ):
            assert entry["edits"][field] == sum(q[field] for q in rows)
        for site, checks in entry["sites"].items():
            assert checks["sites"] == sum(sheet["sites"].get(site, 0) for sheet in sheets)
            assert checks["hits"] == sum(q.get(site + "_hits", 0) for q in rows)
        receipt = receipts[a]
        for field in ("usd", "seconds"):
            assert entry[field + "_per_draft"] == pytest.approx(
                receipt.get("with_survey_" + field, receipt[field]) / len(rows)
            )
