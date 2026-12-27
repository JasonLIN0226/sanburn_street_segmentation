"""Test the evaluation layer separately from inference."""

import numpy as np
import pytest

from scripts.grade_material import attribute, material_errors, reference_scope


def test_width_excludes_alleys_and_not_named_through_streets():
    owner = np.zeros((540, 540), np.uint16)
    owner[60:140, 30:510] = 1
    owner[186:268, 35:500] = 2
    owner[296:322, 45:172] = 3
    owner[376:406, 45:160] = 4
    owner[444:478, 45:160] = 5
    scope = reference_scope(
        owner,
        [
            dict(name=v)
            for v in ["North Street", "South Road", "North alley", "Park Street", "back access"]
        ],
    )
    assert 65 <= scope["width"] <= 95
    assert [r["reason"] for r in scope["segments"]] == [
        None,
        None,
        "side_access",
        None,
        "short_narrow",
    ]
    delta = np.zeros_like(owner, dtype=np.int8)
    delta[owner == 3] = -1
    assert not material_errors(delta, owner, scope)["miss"]
    delta[owner == 4] = -1
    delta[205:305, 250:360] = -1
    delta[340:450, 220:355] = 1
    q = material_errors(delta, owner, scope)
    assert len(q["miss"]) == 2 and q["miss"][0]["major"] and not q["miss"][1]["major"]
    assert len(q["extra"]) == 1 and q["extra"][0]["major"]


def test_alley_does_not_waive_a_building_or_thin_seam():
    owner = np.zeros((400, 600), np.uint8)
    owner[100:170, 30:560] = 1
    owner[200:238, 30:560] = 2
    scope = reference_scope(owner, [dict(name="Main"), dict(name="alley")])
    delta = np.zeros_like(owner, dtype=np.int8)
    delta[owner == 2] = -1
    delta[238:340, 310:426] = 1
    delta[60:64, 35:560] = 1
    delta[:20, :300] = 1
    events = material_errors(delta, owner, scope)
    assert not events["miss"]
    assert [e["box"] for e in events["extra"]] == [[310, 238, 426, 340]]


def test_blank_and_alignment_errors():
    owner = np.zeros((200, 240), np.uint8)
    scope = reference_scope(owner, [])
    assert scope == dict(width=None, segments=[])
    delta = np.zeros_like(owner, dtype=np.int8)
    delta[65:115, 80:145] = 1
    assert material_errors(delta, owner, scope)["extra"][0]["major"]
    with pytest.raises(ValueError):
        material_errors(owner, owner, scope)
    with pytest.raises(ValueError):
        material_errors(delta[2:], owner, scope)
    for invalid in [np.ones((40, 40), np.uint8), np.full((40, 40), -1, np.int8)]:
        with pytest.raises(ValueError):
            reference_scope(invalid, [])
        with pytest.raises(ValueError):
            material_errors(invalid.astype(np.int8), invalid, scope)


def test_stage_attribution_reports_first_and_last_error_and_native_radius():
    region = np.ones((2, 2), bool)
    box = [25, 25, 27, 27]
    old = np.zeros((60, 60), np.uint8)
    bad = old.copy()
    bad[25:27, 25:27] = 255
    half = old.copy()
    half[25, 25:27] = 255
    rows = attribute("extra", box, region, [("plan", bad), ("focus", half), ("snap", bad)])
    assert [r["first"] for r in rows] == [4, 0, 0]
    assert [r["removed"] for r in rows] == [0, 2, 0]
    assert [r["last"] for r in rows] == [2, 0, 2]
    # A near miss is still covered at exactly the benchmark tolerance.
    close = old.copy()
    close[25:27, 10] = 255
    miss = attribute("miss", box, region, [("plan", close), ("tool", old)])
    assert [r["last"] for r in miss] == [2, 2]
    with pytest.raises(ValueError):
        attribute("extra", box, region, [("only", old)])
    with pytest.raises(ValueError):
        attribute("miss", box, region, [])


def test_net_counts_include_repaired_errors():
    from scripts.grade_material import stage_totals

    owner = np.zeros((200, 250), np.uint8)
    owner[95:135, 40:210] = 1
    owner[152:171, 40:210] = 2
    gt = owner != 0
    raw = gt.copy()
    raw[30:50, 40:130] = True
    raw[owner == 2] = False
    focus = gt.copy()
    focus[95:135, 70:150] = False
    scope = reference_scope(owner, [dict(name="Main"), dict(name="back lane")])
    rows = stage_totals(
        gt,
        np.zeros_like(gt),
        owner,
        scope,
        [("raw", raw), ("focus", focus), ("final", np.uint8(gt) * 255)],
        tolerance=0,
    )
    assert [r["extra"]["area"] for r in rows] == [1800, 0, 0]
    assert rows[1]["extra"]["repaired"] == 1800
    assert rows[1]["miss"]["introduced"] == 3200 == rows[2]["miss"]["repaired"]
    assert rows[0]["miss"]["area"] == 0
    with pytest.raises(ValueError):
        stage_totals(gt, gt, owner, scope, [("bad", raw[1:])])
