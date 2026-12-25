import json

import numpy as np
import pytest
from PIL import Image

from streetops import artifacts, surface
from streetops.contracts import Correction, Decision, Sheet, check_plan
from streetops.masks import load_mask
from streetops.store import Conflict


def test_only_contiguous_dark_shores_move(inventory):
    a = np.zeros((120, 180), np.uint8)
    a[40:81, :] = 255
    original = a.copy()
    rgb = Image.new("RGB", (180, 120), "black")
    result, info = surface.inner_surface(rgb, a, inventory)
    assert info["removed_px"] > 0 and not info["fallback"]
    assert len(info["passes_px"]) == 3
    assert np.array_equal(a, original)
    assert np.all(result[43:78] == 255)
    assert np.array_equal(result[:, :6], a[:, :6]) and np.array_equal(result[:, -6:], a[:, -6:])
    assert np.all(result <= a)
    inventory["roads"][0]["fixed_edges"].append(0)
    kept, _ = surface.inner_surface(rgb, a, inventory)
    assert np.array_equal(kept[:60], a[:60])
    white = Image.new("RGB", (180, 120), "white")
    assert np.array_equal(surface.inner_surface(white, a, inventory)[0], a)
    with pytest.raises(ValueError):
        surface.inner_surface(white, a.astype(float), inventory)


def test_bridge_hole_islands_and_topology_fallback(monkeypatch):
    a = np.zeros((130, 200), np.uint8)
    a[12:108, 12:60] = 255
    a[36:40, 38:42] = 0
    a[12:108, 142:188] = 255
    a[62, 55:148] = 255
    a[12, 92] = 255
    before = surface.topology(a)
    assert before == (2, 1)
    img = Image.new("RGB", (200, 130), "black")
    result, info = surface.inner_surface(img, a, {"roads": []})
    assert surface.topology(result) == before and not info["fallback"]
    assert np.all(result[62, 55:148])

    def unsafe(out, eligible):
        out[62, 100] = 0
        return 1

    monkeypatch.setattr(surface, "trim_contiguous", unsafe)
    result, info = surface.inner_surface(img, a, {"roads": []})
    assert np.array_equal(result, a) and info["fallback"] and not info["removed_px"]


def test_ragged_edges_under_noise():
    rng = np.random.default_rng(77)
    for _ in range(24):
        a = (
            np.kron((rng.random((11, 12)) > 0.51).astype(np.uint8), np.ones((13, 13), np.uint8))
            * 255
        )
        gray = Image.fromarray(rng.integers(0, 128, size=a.shape, dtype=np.uint8))
        result, info = surface.inner_surface(gray, a, {"roads": []})
        assert surface.topology(a) == surface.topology(result)
        assert np.all(result <= a)
        assert np.count_nonzero(result != a) == info["removed_px"]


def test_nonroad_notes_do_not_hide_missing_or_aliased_ids(inventory):
    o = inventory["tiles"]["x0_y0"]
    sheet = Sheet.model_validate(
        {
            "observations": [dict(o, tile_id="x0_y0")],
            "plan": dict(
                roads=inventory["roads"],
                aliases=[],
                exclusions=[],
                unresolved=[],
                dismissed=[{"id": "yard", "evidence": "Not a road", "box": None}],
            ),
        }
    )

    def check():
        return check_plan(sheet.plan, sheet.observations, (180, 120))

    assert check()["unresolved"][0]["id"] == "yard"
    sheet.observations[0].roads.append("unmapped")
    with pytest.raises(ValueError, match="every observed"):
        check()
    sheet.observations[0].roads.pop()
    sheet.plan.dismissed[0].id = "oak"
    with pytest.raises(ValueError, match="unassigned"):
        check()
    sheet.plan.dismissed[0].id = "yard"
    from streetops.contracts import Alias

    sheet.plan.aliases = [Alias(draft_id="absent", road_id="oak")]
    with pytest.raises(ValueError, match="Alias"):
        check()


@pytest.mark.parametrize("switch", [True, False])
def test_optional_alternate_is_hash_bound_and_revisioned(
    live, scan, inventory, switch, make_alternative
):
    from dataclasses import replace

    from streetops.store import Store

    store = Store(replace(live.settings, compact=True))
    job = make_alternative(store, scan, inventory)
    record = store.revision(job)
    folder = artifacts.verify(store, job, record)
    center = load_mask(folder / "ink-center.png")
    inner = load_mask(folder / "mask.png")
    assert np.sum(center != inner) == record["meta"]["boundary_info"]["removed_px"] > 0
    kw = dict(revision=1, mask_sha256=record["mask"], reason="Prefer center", use_ink_center=True)
    with pytest.raises(ValueError):
        Correction(**kw, strokes=[{"mode": "erase", "radius": 5, "points": [[10, 40]]}])
    if switch:
        edit = Correction(**kw)
        assert artifacts.correct(store, job, "test", edit) == 2
        with pytest.raises(Conflict):
            artifacts.correct(store, job, "test", edit)
        current = store.revision(job)
        new = artifacts.verify(store, job, current)
        assert np.array_equal(load_mask(new / "mask.png"), center)
        assert np.array_equal(load_mask(folder / "mask.png"), inner)
        assert json.loads((new / "review.json").read_bytes())["edits"]["operation"] == "ink_center"
        with pytest.raises(Conflict):
            artifacts.correct(
                store,
                job,
                "test",
                Correction(**(kw | {"revision": 2, "mask_sha256": current["mask"]})),
            )
        record = current
    decision = Decision(
        revision=record["rev"],
        mask_sha256=record["mask"],
        action="approve",
        note="Fixture only",
        acknowledged=[a["id"] for a in record["meta"]["alerts"]],
        active_seconds=12,
    )
    assert artifacts.decide(store, job, "test", decision) == "approved"
    with artifacts.deliver(store, job) as bundle:
        assert artifacts.verify_bundle(bundle)["revision"] == record["rev"]
