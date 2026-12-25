import pytest

from scripts.audit_observations import audit, native_pairs


def test_explicit_pairs_in_half_open_window_only():
    note = "42 ft [0,20] [10,20] ( 10, 20 ) [09,21] (49,79) [50,39] [10,80] (12,32] [22,44,66] [1.4,29]"
    assert native_pairs(note, [10, 20, 50, 80]) == {(10, 20), (49, 79)}


def test_nonroad_exempt_deduplicated_pairs_and_boundary_distance():
    inv = {
        "tiles": {
            "x0_y0": {"observation": "no street [2,9]", "roads": []},
            "x696_y0": {"observation": "[900,80] [1200,200] (1200,200)", "roads": ["r"]},
        },
        "roads": [{"id": "r", "polygon": [[915, 50], [1499, 50], [1499, 440], [915, 440]]}],
    }
    result = audit(inv, 3000, 500)
    assert result == dict(
        tiles=2,
        with_road_ids=1,
        with_local_pair=1,
        with_pair_near_plan=1,
        pairs_distinct_within_tile=2,
        pairs_near_plan=1,
        tolerance_native_px=15,
    )
    assert audit(inv, 3000, 500, 14)["with_pair_near_plan"] == 0
    inv["roads"] = []
    assert audit(inv, 3000, 500)["pairs_near_plan"] == 0
    with pytest.raises(ValueError, match="tolerance"):
        audit(inv, 3000, 500, -1)
    del inv["tiles"]["x0_y0"]
    with pytest.raises(ValueError, match="each required"):
        audit(inv, 3000, 500)


def test_empty_road_tile_has_no_required_anchor():
    assert (
        audit({"roads": [], "tiles": {"x0_y0": {"roads": [], "observation": "blank"}}}, 768, 768)[
            "with_road_ids"
        ]
        == 0
    )


def test_historical_observation_populations():
    import json
    from pathlib import Path

    report = json.loads(
        (
            Path(__file__).resolve().parents[1] / "evaluation/reports/observation-audit.json"
        ).read_bytes()
    )
    policy = report["policy_sha256"]
    assert policy["A02"] == policy["A03"] == policy["A03.1"] != policy["A03.2"]
    assert report["tolerance_native_px"] == 15
    rows = report["rows"]
    assert [r["version"] for r in rows] == [
        "A01",
        "A02",
        "A03",
        "A03.1",
        "A03.1",
        "November Initial",
        "A03.1",
    ]
    assert [(r["with_local_pair"], r["with_road_ids"]) for r in rows] == [
        (10, 10),
        (0, 10),
        (0, 10),
        (0, 10),
        (0, 108),
        (36, 36),
        (0, 36),
    ]
    assert [r["sheets"] for r in rows] == [1, 1, 1, 1, 9, 3, 3]
    for row in rows:
        assert (
            row["with_pair_near_plan"]
            <= row["with_local_pair"]
            <= row["with_road_ids"]
            <= row["tiles"]
        )
        assert (
            row["with_pair_near_plan"]
            <= row["pairs_near_plan"]
            <= row["pairs_distinct_within_tile"]
        )
