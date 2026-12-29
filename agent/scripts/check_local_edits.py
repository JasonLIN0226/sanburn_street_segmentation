"""Probe nuisance fringes, true disconnections and local cuts on generated streets.

Run with python -m scripts.check_local_edits. A safe trunk can survive even
when a nearby detached parcel is dropped. Check the resulting geometry,
as well as the number of accepted edits. No model calls or reference data.
"""

import json
from types import SimpleNamespace

import cv2 as cv
import numpy as np
from PIL import Image

from streetops.contracts import Observation, check_plan, tiles
from streetops.corridors import CorridorSurvey, _grow, _recover_core
from streetops.focus import STEP, _draft
from streetops.geometry_memory import Edit
from streetops.region_memory import CorridorMemory
from streetops.render import render
from streetops.topology import NEIGHBORS, expansion


def pathway(before, after, trunk, name, audit):
    try:
        accepted = _grow(before, after - before, np.ones_like(before), 384, audit=audit)
    except ValueError:
        return False
    assert not (accepted > after).any() and not (accepted < before).any()
    assert expansion(before, accepted) is None
    assert not (cv.erode(trunk, NEIGHBORS) > accepted).any()
    if name in ("large_side_arm", "island_beside_street"):
        branch = cv.erode(after - trunk, NEIGHBORS)
        assert not (branch & accepted).any()
    return True


def opening_cases():
    cases = []
    for width in (14, 26, 46):
        for angle in range(0, 180, 15):
            m = cv.getRotationMatrix2D((192, 192), angle, 1)

            def turn(mask, m=m):
                return cv.warpAffine(mask, m, (384, 384), flags=cv.INTER_NEAREST)

            base = np.zeros((384, 384), np.uint8)
            base[242 : 242 + width, 65:319] = 1
            b = 192 + width // 2
            a = 192 - width // 2
            trunk = base.copy()
            trunk[92:246, a:b] = 1
            for name in (
                "continuous",
                "side_fragment",
                "thin_tip",
                "one_cell_neck",
                "detached",
                "large_side_arm",
                "island_beside_street",
            ):
                q = trunk.copy()
                if name == "side_fragment":
                    q[145, b : b + 3] = 1
                    q[143:148, b + 3 : b + 8] = 1
                if name == "thin_tip":
                    q[145, b : b + 18] = 1
                if name == "one_cell_neck":
                    q[230:242, :] = 0
                    q[230:242, 192] = 1
                if name == "detached":
                    q[230:242, :] = 0
                if name in ("large_side_arm", "island_beside_street"):
                    if name == "large_side_arm":
                        q[145, b : b + 16] = 1
                    q[129:162, b + 16 : b + 51] = 1
                before, after = turn(base), turn(q)
                veto = expansion(before, after)
                recovered = _recover_core(before, after) if veto == "pinch" else None
                main = after if recovered is None else recovered[0]
                deficit = cv.countNonZero(after - main)
                rebuild = expansion(before, main)
                guarded = rebuild
                assert not ((before > main) | (main > after)).any()
                assert deficit * 100 <= int((after - before).sum())
                if not guarded:
                    assert np.any(main > before)
                if name in ("large_side_arm", "island_beside_street", "detached", "one_cell_neck"):
                    assert guarded and recovered is None
                if name == "continuous":
                    assert veto is None and not guarded
                prior = pathway(before, after, turn(trunk), name, None)
                updated = pathway(before, after, turn(trunk), name, [])
                assert not prior or updated
                if name in ("detached", "one_cell_neck"):
                    assert not updated, (name, angle, width)
                if name in ("large_side_arm", "island_beside_street"):
                    assert prior == updated
                cases.append(dict(grow_before=prior, grow_after=updated, kind=name))
    return cases


def window_cases():
    rows = []
    for offset in range(0, 30):
        side = 960
        old = np.zeros((side, side), np.uint8)
        xs = np.arange(36, 920)
        ys = np.rint(490 + np.sin(xs / 47 + offset * 0.21) * 39 + np.cos(xs / 21) * 8).astype(int)
        pts = np.stack([xs, ys], 1).astype(np.int32)
        cv.polylines(old, [pts], False, 1, 64)
        y = ys[400]
        start = xs[400]
        stop = y + 165
        cv.rectangle(old, (start - 30, y), (start + 30, stop), 1, -1)
        zero = np.zeros_like(old)
        sheet = CorridorSurvey(
            (2 * side, 2 * side),
            old,
            zero.copy(),
            1 - zero,
            zero.copy(),
            np.int32([[[106, 450], [106, 510]], [[813, 440], [813, 500]]]),
            1.0,
            zero.copy(),
        )
        new = old.copy()
        new[y + 55 : stop + 1, start - 30 : start + 31] = 0
        # Clamped halo around the removed spur. All source changes are internal.
        rect = (start - 110, y - 20, start + 110, stop + 72)
        a, b, c, d = rect
        diff = old ^ new
        diff[b:d, a:c] = 0
        assert cv.countNonZero(diff) == 0
        size = (2 * side // STEP,) * 2
        plans = [sheet.plan(q) for q in [old, new]]
        g0, g1 = (_draft(plan, size) for plan in plans)
        delta = old - new
        u, v, w, h = cv.boundingRect(delta)
        corner = sheet.native(
            np.int32([[u, v], [u + w - 1, v], [u + w - 1, v + h - 1], [u, v + h - 1]])
        )
        target = dict(
            action="remove", box=[2 * z for z in rect], at=[2 * (u + w // 2), 2 * (v + h // 2)]
        )
        img = Image.new("RGB", sheet.size, (220, 210, 201))
        obs = [
            Observation(
                tile_id=t["id"], observation="scan", edge="bank", nonroad="building", roads=[]
            )
            for t in tiles(*img.size)
        ]
        obj = SimpleNamespace(source=img, check=lambda: None, notes=obs)
        edit = Edit(target=1, name="local spur", polygon=corner.tolist(), evidence="printed bank")
        sheet.local_edits = True
        sheet.committed = old.copy()
        mem = CorridorMemory()
        mem.surface = sheet
        mem.preview = None

        def validate(p, obs=obs, img=img):
            return check_plan(p, obs, img.size)

        raw = render(img, validate(plans[0]), trace_banks=True)[0]
        note = {}
        rev, g2 = mem.checked_patch(
            obj,
            plans[0],
            g0,
            np.zeros_like(g0),
            target,
            edit,
            validate,
            raw,
            lambda img=img: np.asarray(img.convert("L")),
            note,
        )
        assert note["local_cut"] and np.array_equal(sheet.committed, new)
        assert np.array_equal(mem.preview, render(img, validate(rev), trace_banks=True)[0])
        expected = cv.fillPoly(raw.copy(), [corner.astype(np.int32)], 0)
        assert np.array_equal(mem.preview, expected)
        assert np.array_equal(g2, _draft(rev, size))
        native_outside = (raw ^ mem.preview).copy()
        native_outside[2 * b : 2 * d, 2 * a : 2 * c] = 0
        assert not native_outside.any()
        patch = g2 ^ g0
        patch[
            b * 2 // STEP : (d * 2 + STEP - 1) // STEP, a * 2 // STEP : (c * 2 + STEP - 1) // STEP
        ] = 0
        assert not patch.any()
        change = g0 ^ g1
        total = cv.countNonZero(change)
        change[
            b * 2 // STEP : (d * 2 + STEP - 1) // STEP, a * 2 // STEP : (c * 2 + STEP - 1) // STEP
        ] = 0
        rows.append(
            dict(
                phase=offset,
                total=total,
                changed_outside=cv.countNonZero(change),
                local_changed_outside=int(patch.sum()),
                native_outside=int(native_outside.sum()),
                native_mismatch=int(cv.countNonZero(expected ^ mem.preview)),
            )
        )
    return rows


def report():
    cv.setNumThreads(1)
    cases = opening_cases()
    windows = window_cases()
    results = {}
    for name in sorted({x["kind"] for x in cases}):
        q = [e for e in cases if e["kind"] == name]
        results[name] = dict(
            cases=len(q),
            prior=sum(t["grow_before"] for t in q),
            local=sum(t["grow_after"] for t in q),
        )
    return dict(
        additions=results,
        curved_cuts=dict(
            cases=len(windows),
            prior_drift=sum(w["changed_outside"] > 0 for w in windows),
            local_drift=sum(w["local_changed_outside"] > 0 for w in windows),
            native_mismatch=sum(w["native_mismatch"] > 0 for w in windows),
        ),
    )


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
