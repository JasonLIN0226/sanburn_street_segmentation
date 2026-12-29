"""Procedural scenes and transaction checks for the editable corridor route."""

from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pytest
from PIL import Image, ImageDraw
from test_region_memory import _choice, _grid

from streetops.agent import VisionAgent
from streetops.config import Settings
from streetops.contracts import Observation, check_plan, tiles
from streetops.corridors import CorridorSurvey, _frontage, _grow, _islands, _recover_core, corridors
from streetops.focus import STEP, _draft
from streetops.geometry_memory import Edit
from streetops.perception import Unsuitable
from streetops.ranked_review import RankedGeometryMemory
from streetops.region_memory import CorridorChoice, CorridorMemory, resolve, windows
from streetops.render import render
from streetops.topology import cut, expansion

OPTIONS = dict(memory="corridor_geometry", guard="bank_alignment", street_policy="evidence")


def _box(x, y, u, v):
    return np.int32([[x, y], [u, y], [u, v], [x, v]])


def _sheet(side=400):
    mask = np.zeros((side, side), np.uint8)
    mask[190:218, 15:385] = 1
    z = np.zeros_like(mask)
    spans = np.int32([[[40, 189], [40, 218]], [[310, 189], [310, 218]]])
    return CorridorSurvey(
        (2 * side, 2 * side), mask, z.copy(), 1 - z, z.copy(), spans, 0.8, z.copy()
    )


def test_permeable_registration_gap_but_no_crossing_walls():
    sheet = _sheet()
    before = sheet.core
    patch = _box(110, 100, 135, 188)
    accepted = sheet.change(before, patch, "add")
    assert accepted[100:190, 115:135].all()
    sheet.paper[189] = 0
    with pytest.raises(ValueError, match="reachable"):
        sheet.change(before, patch, "add")
    assert not before[:190].any()


def test_addition_is_clipped_without_touching_parcels_or_isolated_space():
    sheet = _sheet()
    sheet.paper[129] = 0
    sheet.paper[148:188, 110:115] = 0
    sheet.paint[148:188, 110:115] = 1
    after = sheet.change(sheet.core, _box(110, 108, 142, 205), "add")
    assert after[152, 127] and not after[:130].any()
    assert not (after & sheet.paint).any()
    with pytest.raises(ValueError, match="reachable"):
        sheet.change(sheet.core, _box(110, 101, 137, 160), "add")


@pytest.mark.parametrize("action", ["remove", "add"])
def test_shape_and_size_veto(action):
    sheet = _sheet()
    with pytest.raises(ValueError, match="oversized"):
        sheet.change(sheet.core, _box(0, 0, 399, 399), action)
    with pytest.raises(ValueError, match="outside"):
        sheet.project([[0, 0], [125, 121], [800, 10]])
    with pytest.raises(ValueError, match="simple"):
        sheet.project([[0, 0], [125, 125], [125, 0], [0, 125]])


def test_closed_ink_island_and_floating_excess_can_be_removed():
    sheet = _sheet()
    island = _box(110, 198, 177, 210)
    before = sheet.core
    expected = cv.fillPoly(before.copy(), [island], 0)
    assert cut(before, expected, coarse=True)
    with pytest.raises(ValueError, match="cut"):
        sheet.change(before, island, "remove")
    cv.polylines(sheet.walls, [island], True, 1, 2)
    assert np.array_equal(sheet.change(before, island, "remove"), expected)
    noisy = before.copy()
    noisy[70:125, 100:135] = 1
    assert np.array_equal(sheet.change(noisy, _box(90, 60, 145, 135), "remove"), before)


def test_crossing_cut_rejected_even_with_a_distant_alternate_route():
    sheet = _sheet()
    cv.rectangle(sheet.core, (60, 70), (320, 206), 1, 12)
    band = _box(112, 182, 133, 225)
    cv.polylines(sheet.walls, [band], True, 1, 4)
    with pytest.raises(ValueError, match="severs"):
        sheet.change(sheet.core, band, "remove")


def test_irrelevant_wall_and_enclosed_space_cannot_create_a_frontage():
    shape = 480, 480
    paint = np.zeros(shape, np.uint8)
    paint[:, :120] = 1
    free = 1 - paint
    free[:, 138:147] = 0
    linked = _frontage(free, paint, 480)
    assert linked[240, 127] and not linked[240, 151]
    assert np.array_equal(_frontage(free, 0 * paint, 480), free)
    gray = np.full(shape, 207, np.uint8)
    cv.rectangle(gray, (200, 240), (300, 276), 130, 2)
    cv.line(gray, (230, 300), (370, 300), 25, 2)
    islands = _islands(gray, free, 480)
    assert islands[255, 245] and not islands[311, 245]


def test_rejected_patch_reopens_actual_local_box_in_the_right_direction():
    sheet = _sheet()
    answer = _choice([])
    answer["changes"] = [
        dict(view=0, action="remove", polygon=_box(260, 451, 321, 610).tolist(), evidence="bank")
    ]
    plan, _, risks, changes = resolve(sheet, [], [[0, 0, 800, 800]], answer)
    assert changes != ["applied"] and plan.unresolved[0].box[2] < 360
    assert 208 <= risks["remove"][0][0] <= 260
    assert risks["add"] == [[0, 0]]
    assert np.array_equal(sheet.committed, sheet.core)


def test_scattered_ids_are_seen_without_duplicate_local_views():
    sheet = _sheet()
    sheet.size = (5600, 8140)
    locs = [(x, y) for x in (240, 1400, 3600, 5300) for y in (160, 1610, 3670, 5810, 7850)]
    regions = [dict(at=[x, y], box=[x - 30, y - 90, x + 30, y + 90]) for x, y in locs]
    boxes = windows(sheet, regions)
    assert boxes[0] == (0, 0, *sheet.size)
    assert len(boxes) == len(set(boxes)) <= 11
    assert all(any(a <= x < c and b <= y < d for a, b, c, d in boxes[1:]) for x, y in locs)
    assert boxes == windows(sheet, regions)


def test_contract_and_fallback(monkeypatch):
    assert Settings.load(**OPTIONS).compact
    with pytest.raises(ValueError):
        Settings.load(**(OPTIONS | {"guard": "off"}))
    assert CorridorChoice.model_validate(_choice([44])).keep == [44]
    with pytest.raises(ValueError):
        CorridorChoice.model_validate(_choice([49]))
    with pytest.raises(Unsuitable):
        corridors(Image.new("RGB", (720, 900)))
    events = []
    agent = VisionAgent(
        Image.new("RGB", (2120, 2140), "white"),
        None,
        lambda k, *a: events.append(k),
        lambda: None,
        **OPTIONS,
    )
    monkeypatch.setattr(RankedGeometryMemory, "trace", lambda self, agent: "complete")
    assert agent.compact() == "complete"
    assert type(agent.geometry) is RankedGeometryMemory
    assert "perception_fallback" in events and "observed" not in events


def _notes(image):
    return [
        Observation(tile_id=t["id"], observation="scan", edge="print", nonroad="building", roads=[])
        for t in tiles(*image.size)
    ]


@pytest.mark.parametrize("angle", [0, 36, 82])
def test_wide_and_narrow_arms_do_not_cross_printed_blocks(angle):
    im, expected, roi = _grid(angle, wider=90)
    sheet = corridors(im)
    regions = list(sheet.regions())
    plan, _, _, _ = resolve(
        sheet, regions, windows(sheet, regions), _choice([r["id"] for r in regions])
    )
    mask = render(im, check_plan(plan, _notes(im), im.size), trace_banks=True)[0] != 0
    assert not np.any(mask & roi & (cv.distanceTransform(np.uint8(~expected), cv.DIST_L2, 5) > 15))
    assert (expected & ~mask & roi).sum() < 0.04 * (expected & roi).sum()


@pytest.mark.parametrize("obstacle", ["open", "one_side", "wall", "protected"])
@pytest.mark.parametrize("local", [False, True])
def test_review_restores_only_a_supported_arm_inside_an_exclusion(obstacle, local):
    sheet = _sheet()
    sheet.local_edits = local
    sheet.core.fill(0)
    sheet.core[45:350, 45:355] = 1
    sheet.core[90:305, 90:310] = 0
    sheet.committed = sheet.core.copy()
    sheet.paper[90:305, 90:310] = 0
    sheet.paper[90:129, 175:217] = 1
    image = Image.new("RGB", sheet.size, (230, 220, 205))
    draw = ImageDraw.Draw(image)
    opening = [(350, 180), (350, 258), (434, 258), (434, 180)]
    if obstacle == "wall":
        opening.append(opening[0])
    if obstacle == "one_side":
        opening.pop()
    draw.line(opening, fill=(20, 20, 20), width=3)
    agent = SimpleNamespace(source=image, notes=_notes(image), check=lambda: None)
    mem = CorridorMemory()
    mem.surface = sheet
    mem.preview = None
    plan = sheet.plan(sheet.committed)
    assert len(plan.exclusions) == 1
    inventory = check_plan(plan, agent.notes, sheet.size)
    mask = render(image, inventory, trace_banks=True)[0]
    grid = np.zeros((800 // STEP, 800 // STEP), np.uint8)
    draft = _draft(plan, grid.shape)
    located = dict(box=[85, 55, 750, 745], at=[392, 215], action="add")
    edit = Edit(
        target=1, name="arm", evidence="printed entrance", polygon=_box(350, 164, 432, 256).tolist()
    )
    info = {}

    def validate(p):
        check_plan(p, agent.notes, sheet.size)

    def apply():
        return mem.checked_patch(
            agent,
            plan,
            draft,
            grid,
            located,
            edit,
            validate,
            mask,
            lambda: np.asarray(image.convert("L")),
            info,
        )

    if obstacle == "protected":
        mem.protected.add((392, 224))
    if obstacle != "open":
        with pytest.raises(
            ValueError,
            match={"wall": "Wall separates", "one_side": "bracketing", "protected": "protected"}[
                obstacle
            ],
        ):
            apply()
        assert np.array_equal(sheet.committed, sheet.core) and mem.preview is None
        return
    revised, updated = apply()
    assert info["support"][0]["paired_banks"]
    assert len(revised.exclusions) == 1 and updated[54, 98] and not updated[111, 98]
    assert mem.preview[215, 392] and not mask[215, 392]
    assert not np.any(mem.preview[290:530, 200:590])


@pytest.mark.parametrize("angle", [0, 36, 55])
def test_local_scan_retains_a_narrow_street_under_detached_print(angle):
    im, _, _ = _grid()
    draw = ImageDraw.Draw(im)
    # Replace one solid block with two facades and an overprinted street.
    draw.rectangle((675, 600, 729, 815), fill=(225, 219, 204))
    for x in (674, 730):
        draw.line((x, 600, x, 815), fill=(32, 29, 25), width=6)
    for y in (670, 689, 708, 727):
        draw.line((680, y, 725, y), fill=(32, 29, 25), width=4)
        draw.line((703, y - 5, 703, y + 5), fill=(32, 29, 25), width=4)
    middle = Image.new("L", im.size)
    ImageDraw.Draw(middle).rectangle((692, 615, 715, 800), fill=255)
    sheet = corridors(im.rotate(angle, Image.Resampling.BICUBIC, fillcolor=(225, 219, 204)))
    all_ids = range(1, int(sheet.ids.max()) + 1)
    pool = sheet.mask(list(all_ids))
    probe = (
        cv.resize(
            np.asarray(middle.rotate(angle)), pool.shape[::-1], interpolation=cv.INTER_NEAREST
        )
        > 0
    )
    assert len(sheet.pairs) > 16 and pool[probe].mean() > 0.96
    assert not np.any(pool & sheet.paint)


@pytest.mark.parametrize(
    "mode", ["corridor_geometry", "local_corridors", "barrier_corridors", "confirmed_corridors"]
)
def test_replay_checks_the_raster_used_to_make_a_decision(monkeypatch, mode):
    import streetops.corridors as scan
    import streetops.region_memory as rm
    from scripts.draft_gate import first_mask

    calls, events = [], []

    def ask(step, guide, content, tools, budget):
        result = dict(
            name=tools[0]["name"],
            arguments=(
                _choice([])
                if step == "perception.0"
                else dict(missing="none", excess="none", add=[], remove=[], unresolved=[])
            ),
        )
        calls.append(dict(step=step, state="done", result=result))
        return result

    monkeypatch.setattr(rm, "corridors", lambda *args: _sheet())
    monkeypatch.setattr(scan, "corridors", lambda *args: _sheet())
    im = Image.new("RGB", (800, 800), "white")
    agent = VisionAgent(
        im,
        SimpleNamespace(call=ask),
        lambda kind, data, *a: events.append(dict(kind=kind, data=data)),
        lambda: None,
        **(OPTIONS | {"memory": mode}),
    )
    assert agent.compact()["roads"]
    assert [r["step"] for r in calls] == ["perception.0", "geometry_review.0"]
    assert agent.geometry.surface is None and agent.geometry.preview is None
    mask = first_mask(calls, events, mode, im.size, source=im)
    assert mask[405, 400] and not mask[310, 400]
    receipt = next(e["data"] for e in events if e["kind"] == "perception")
    assert len(receipt["geometry"]) == 6
    assert receipt.get("confirm_cuts", False) == (mode == "confirmed_corridors")
    alternate = {
        "local_corridors": "corridor_geometry",
        "confirmed_corridors": "barrier_corridors",
    }.get(mode, "local_corridors")
    with pytest.raises(ValueError, match="Changed local edit policy"):
        first_mask(calls, events, alternate, im.size, source=im)
    other = _sheet()
    other.paper[120, 120] = 0
    monkeypatch.setattr(scan, "corridors", lambda *args: other)
    with pytest.raises(ValueError, match="Changed local geometry"):
        first_mask(calls, events, mode, im.size, source=im)


def test_absent_region_with_repeated_frontages_is_reopened_not_auto_filled(monkeypatch):
    sheet = _sheet()
    sheet.ids[42:190, 154:181] = 1
    sheet.paint[42:190, 140:154] = sheet.paint[42:190, 181:197] = 1
    sheet.pairs = np.int32([[[153, y], [181, y]] for y in (65, 108, 142)])
    mask = cv.resize(sheet.core, sheet.size, interpolation=cv.INTER_NEAREST)
    mem = CorridorMemory()
    mem.surface = sheet
    mem.probes = {}
    monkeypatch.setattr(RankedGeometryMemory, "risks", lambda *a, **kw: ([], None))
    risks, _ = mem.risks(None, None, mask)
    assert len(risks) == 1 and risks[0][1:] == ("add", [334, 216], "declined_frontage")
    assert not mask[216, 334]
    sheet.paint[:, 181:] = 0
    assert mem.risks(None, None, mask)[0] == []


@pytest.mark.parametrize("turn", range(4))
def test_only_the_fringe_is_discarded_and_the_old_network_is_immutable(turn):
    base = np.zeros((384, 384), np.uint8)
    base[242:268, 65:319] = 1
    full = base.copy()
    full[92:246, 179:205] = 1
    proposed = full.copy()
    proposed[145, 205:208] = 1
    proposed[143:148, 208:213] = 1
    before, extended, after = [
        np.ascontiguousarray(np.rot90(q, turn)) for q in (base, full, proposed)
    ]
    assert expansion(before, after) == "pinch"
    with pytest.raises(ValueError, match="pinch"):
        _grow(before, after - before, np.ones_like(before), 384)
    audit = []
    revised = _grow(before, after - before, np.ones_like(before), 384, audit=audit)
    assert audit == [dict(proposed=3928, trimmed=28, reason="pinch")]
    assert np.array_equal(revised, extended)
    assert expansion(before, revised) is None and before.sum() == base.sum()


@pytest.mark.parametrize("case", ["large", "neck", "island", "plain", "long"])
def test_recovery_cannot_erase_a_real_side_arm_or_invent_a_connection(case):
    before = _sheet().core
    proposed = before.copy()
    proposed[28:193, 100:166] = 1
    if case == "neck":
        proposed[177:190] = 0
        proposed[177:190, 135] = 1
    if case == "large":
        proposed[93, 166:173] = 1
        # Less than one percent by area but has a material interior.
        proposed[90:97, 173:180] = 1
    if case == "island":
        proposed[90:118, 238:272] = 1
    if case == "long":
        proposed[93, 166:297] = 1
    assert _recover_core(before, proposed) is None


def test_native_cut_checks_the_snapped_junction_and_spurious_empty_network():
    sheet = _sheet()
    before = np.repeat(np.repeat(sheet.core, 2, 0), 2, 1) * 255
    sheet.committed = sheet.core.copy()
    # On the grid the edit would shave a wide shoulder. After edge fit this
    # part of the through street has narrowed to the width of the edit.
    sheet.change(sheet.core, _box(170, 190, 200, 198), "remove")
    before[398:436, 345:395] = 0
    after = before.copy()
    after[380:398, 340:401] = 0
    sheet.walls[180:235, 155:210] = 1
    with pytest.raises(ValueError, match="severs"):
        sheet.check_rendered_cut(before, after, cv.boundingRect(before ^ after))
    with pytest.raises(ValueError, match="empties"):
        sheet.check_rendered_cut(before, 0 * before, cv.boundingRect(before))


@pytest.mark.parametrize("action", ["add", "remove"])
@pytest.mark.parametrize("reject", [True, False])
def test_local_review_is_atomic_and_preserves_nonlocal_points(action, reject):
    sheet = _sheet()
    sheet.local_edits = True
    if action == "remove":
        sheet.core[200:330, 188:214] = 1
    sheet.committed = sheet.core.copy()
    source = Image.new("RGB", sheet.size, (226, 221, 207))
    draw = ImageDraw.Draw(source)
    draw.line([(376, 436), (376, 658), (426, 658), (426, 436)], fill=(20, 20, 20), width=3)
    agent = SimpleNamespace(source=source, notes=_notes(source), check=lambda: None)
    mem = CorridorMemory()
    mem.surface = sheet
    mem.preview = None
    plan = sheet.plan(sheet.core)
    original = plan.model_dump()

    def validate(p):
        return check_plan(p, agent.notes, sheet.size)

    mask = render(source, validate(plan), trace_banks=True)[0]
    paint = np.zeros((800 // STEP, 800 // STEP), np.uint8)
    draft = _draft(plan, paint.shape)
    locate = dict(box=[292, 340, 514, 742], at=[312, 359] if reject else [402, 560], action=action)
    polygon = _box(376, 414, 426, 658) if action == "add" else _box(369, 486, 434, 688)
    edit = Edit(target=1, name="spur", polygon=polygon.tolist(), evidence="facing banks")
    info = {}

    def apply():
        return mem.checked_patch(
            agent,
            plan,
            draft,
            paint,
            locate,
            edit,
            validate,
            mask,
            lambda: np.asarray(source.convert("L")),
            info,
        )

    if reject:
        with pytest.raises(ValueError, match="Anchor"):
            apply()
        assert np.array_equal(sheet.committed, sheet.core)
        assert mem.preview is None
    else:
        next_plan, changed = apply()
        assert info["local_add" if action == "add" else "local_cut"]
        assert bool(mem.preview[560, 402]) == (action == "add")
        assert bool(changed[560 // STEP, 402 // STEP]) == (action == "add")
        assert bool(sheet.committed[280, 201]) == (action == "add")
        diff = mask ^ mem.preview
        diff[340:742, 292:514] = 0
        assert not diff.any()
        assert np.array_equal(render(source, validate(next_plan), trace_banks=True)[0], mem.preview)
    assert plan.model_dump() == original


@pytest.mark.parametrize("bank, gap", [(True, True), (True, False), (False, True), (False, False)])
def test_only_printed_and_preexisting_barriers_can_discount_a_snapped_bridge(bank, gap):
    sheet = _sheet()
    sheet.committed = sheet.core.copy()
    if gap:
        sheet.committed[190:218, 190:194] = 0
    if bank:
        sheet.walls[165:235, 190:194] = 1
    sheet.paint[185:225, 164:212] = 1
    before = np.repeat(np.repeat(sheet.core, 2, 0), 2, 1) * 255
    after = before.copy()
    after[380:436, 370:405] = 0
    bounds = cv.boundingRect(before ^ after)
    if bank and gap:
        sheet.check_rendered_cut(before, after, bounds)
    else:
        with pytest.raises(ValueError, match="severs"):
            sheet.check_rendered_cut(before, after, bounds)


def test_local_add_keeps_ring_hierarchy_when_the_new_part_has_a_hole():
    sheet = _sheet()
    sheet.committed = sheet.core.copy()
    change = sheet.core.copy()
    change[112:201, 114:174] = 1
    change[128:159, 129:153] = 0
    assert sheet.overlay(change) is None


@pytest.mark.parametrize("mode", ["clear", "paper", "bank", "short", "edge", "already_present"])
def test_internal_bank_is_a_review_hint_and_never_a_mask_mutation(mode):
    sheet = _sheet()
    sheet.committed = sheet.core.copy()
    if mode != "clear":
        y = 190 if mode == "edge" else 204
        xs = slice(200, 203) if mode == "short" else slice(160, 240)
        if mode != "paper":
            sheet.walls[y, xs] = 1
        if mode != "already_present":
            sheet.committed[y, xs] = 0
    preview = cv.resize(sheet.core * 255, sheet.size, interpolation=cv.INTER_NEAREST)
    snapshot = preview.copy()
    risk = sheet.internal_bank(preview)
    assert np.array_equal(preview, snapshot)
    if mode == "bank":
        area, at = risk
        assert area > 0 and 320 <= at[0] <= 478 and at[1] == 408
    else:
        assert risk is None


def test_internal_bank_retains_one_window_and_one_independent_review():
    import json

    from streetops.ranked_review import _nominations, _views

    size = (3600, 3500)
    hints = [
        dict(at=[500, 600], action="remove", score=330000, check="visual_probe"),
        dict(at=[3050, 3000], action="remove", score=100000, check="visual_probe"),
        dict(at=[950, 2950], action="remove", score=500, check="internal_bank"),
        dict(at=[1980, 1600], action="add", score=500, check="open_question"),
    ]
    selected = _nominations(hints, size)
    assert len(selected) == 3
    assert [r["at"] for r in selected if r["action"] == "remove"] == [[950, 2950], [500, 600]]
    t = next(_views(None, None, selected))
    info = json.loads(t["text"])["targets"]
    assert sum("inspect" in row for row in info) == 1
    assert info[1]["target"] == 2 and "clean scan" in info[1]["inspect"]


@pytest.mark.parametrize("defect", ["fleck", "full arm", "slim exit", "many", "bare"])
def test_ink_seam_removal_preserves_through_routes_and_sizable_survivors(defect):
    from streetops.corridors import _can_trim

    old = np.zeros((300, 300), np.uint8)
    old[12:58, :] = 1
    old[58:220, 68:230] = 1
    new = old.copy()
    new[58:220] = 0
    if defect in ("fleck", "bare"):
        new[213:215, 100:156] = 1
    if defect == "full arm":
        new[203:216, 120:132] = 1
    if defect == "slim exit":
        new[212:214, 133:] = 1
        old[212:214, 133:] = 1
    if defect == "many":
        new[110:160:6, 95:210] = 1
    ink = np.zeros_like(old) if defect == "bare" else old.copy()
    with pytest.raises(ValueError):
        _can_trim(old, new, ink, 0 * ink, 2000)
    if defect == "fleck":
        keep = new.copy()
        _can_trim(old, new, ink, 0 * ink, 2000, barriers=True)
        assert np.array_equal(new, keep)
    else:
        with pytest.raises(ValueError):
            _can_trim(old, new, ink, 0 * ink, 2000, barriers=True)


@pytest.mark.parametrize("angle", range(0, 180, 15))
def test_grouping_padding_is_not_evidence_for_a_short_mark(angle):
    sheet = _sheet()
    transform = cv.getRotationMatrix2D((200, 200), angle, 1.0)

    def turn(m):
        return cv.warpAffine(m, transform, (400, 400), flags=cv.INTER_NEAREST)

    preview = cv.resize(turn(sheet.core) * 255, sheet.size, interpolation=cv.INTER_NEAREST)
    for length in (2, 60):
        ink = np.zeros_like(sheet.core)
        ink[199:202, 200 : 200 + length] = 1
        sheet.walls = turn(ink)
        sheet.committed = turn(sheet.core) & (1 - sheet.walls)
        risk = sheet.internal_bank(preview)
        if length == 2:
            assert risk is None
        else:
            assert risk and np.linalg.norm(np.array(risk[1]) - [400, 400]) < 100


def _enclosure():
    sheet = _sheet(800)
    # A loop over a continuous street. Its two mouths are unprinted.
    old = sheet.core
    old[76:164, 107:293] = old[164:190, 110:130] = old[164:190, 270:290] = 1
    sheet.walls = cv.dilate(old, np.ones((3, 3), np.uint8)) - old
    sheet.confirm_cuts = sheet.barriers = sheet.local_edits = True
    return sheet, _box(96, 70, 304, 189)


def test_cut_memory_uses_separate_views_and_shared_street_area():
    sheet, poly = _enclosure()
    change = dict(
        action="remove",
        view=0,
        evidence="Inside perimeter",
        polygon=(poly * 2.5).astype(int).tolist(),
    )
    boxes = [[0, 0, 800, 800]]
    req = dict(_choice([]), changes=[change])
    _, _, _, states = resolve(sheet, [], boxes, req)
    assert states == ["Unverified cut across a street"]
    assert len(sheet.refused) == 1
    assert sheet.agreement(poly, boxes[0]) == 0
    local = [80, 50, 700, 530]
    assert sheet.agreement(poly, local) > 0.95
    assert sheet.agreement(_box(110, 110, 220, 150), local) < 0.5
    assert sheet.agreement(_box(60, 225, 90, 255), local) == 0
    resolve(sheet, [], boxes, _choice([]))
    assert not sheet.refused


@pytest.mark.parametrize(
    "case", ["surrounded", "open", "through", "gap", "color_only", "port", "disconnected"]
)
def test_confirmed_pocket_still_rejects_lost_connections_and_unprinted_exits(case):
    from streetops.corridors import _can_trim

    sheet, poly = _enclosure()
    old = sheet.core.copy()
    walls = sheet.walls.copy()
    paint = sheet.paint.copy()
    if case == "open":
        walls[70:170] = 0
    if case == "through":
        old[190:218, 194:205] = 0
    if case == "gap":
        old[164:190, 110:290] = 1
    if case == "color_only":
        paint = walls.copy()
        walls[:] = 0
    if case == "port":
        old[:76, 170:216] = 1
    if case == "disconnected":
        old[100:126, 36:68] = 1
    new = old.copy()
    new[:190] = 0
    proof = []
    if case == "surrounded":
        with pytest.raises(ValueError, match="Unverified cut"):
            sheet.change(old, poly, "remove")
        assert np.array_equal(sheet.change(old, poly, "remove", pocket=proof), new)
        assert len(proof) == 1 and proof[0]["support"] > 0.8
        assert proof[0]["opening"] < proof[0]["diameter"]
    else:
        with pytest.raises(ValueError, match="severs" if case == "through" else ".*"):
            _can_trim(old, new, walls, paint, 400, barriers=True, pocket=proof)


@pytest.mark.parametrize(
    "case",
    ["match", "same_view", "different_surface", "no_history", "probe", "disabled", "no_source"],
)
def test_only_corroborated_printed_pocket_can_be_cut_in_review(case):
    sheet, poly = _enclosure()
    view = [68, 60, 700, 600]
    image = Image.new("RGB", sheet.size, (230, 220, 205))
    agent = SimpleNamespace(source=image, notes=_notes(image), check=lambda: None)
    sheet.committed = sheet.core.copy()
    if case != "no_history":
        prior = _box(170, 140, 203, 164) if case == "different_surface" else poly
        sheet.refused = [(prior, tuple(view) if case == "same_view" else (0, 0, 800, 800))]
    if case == "disabled":
        sheet.confirm_cuts = False
    if case == "no_source":
        sheet.walls[:] = 0
    mem = CorridorMemory()
    mem.surface = sheet
    mem.preview = None
    plan = sheet.plan(sheet.committed)

    def valid(p):
        return check_plan(p, agent.notes, sheet.size)

    mask = render(image, valid(plan), trace_banks=True)[0]
    ink = np.zeros((1600 // STEP, 1600 // STEP), np.uint8)
    located = dict(
        box=view,
        at=[397, 248],
        action="remove",
        check="visual_probe" if case == "probe" else "internal_bank",
    )
    edit = Edit(
        target=1, name="edge", evidence="outside printed street", polygon=(poly * 2).tolist()
    )
    info = {}

    def apply():
        return mem.checked_patch(
            agent,
            plan,
            _draft(plan, ink.shape),
            ink,
            located,
            edit,
            valid,
            mask,
            lambda: np.asarray(image.convert("L")),
            info,
        )

    if case != "match":
        with pytest.raises(ValueError, match="Unverified|perimeter"):
            apply()
        assert np.array_equal(sheet.committed, sheet.core) and mem.preview is None
        return
    revised, _ = apply()
    assert info["confirmation"]["overlap"] == 1
    assert len(info["confirmation"]["checks"]) == 2
    assert mask[248, 397] and not mem.preview[248, 397]
    assert np.all(mem.preview[404, 100:700])
    assert len(revised.exclusions) == len(plan.exclusions) + 1


@pytest.mark.parametrize("angle", [0, 37, 45, 90, 133, 135])
@pytest.mark.parametrize("kind", ["pocket", "traffic_island", "thin", "severed"])
def test_confirmation_respects_islands_and_diagonal_openings(angle, kind):
    from streetops.corridors import _can_trim

    after = np.zeros((600, 600), np.uint8)
    after[374:441, 77:523] = 1
    removed = np.zeros_like(after)
    removed[152:321, 132:468] = 1
    removed[318:374, 156:196] = removed[318:374, 403:443] = 1
    if kind == "traffic_island":
        removed[200:274, 237:366] = 0
    elif kind == "thin":
        removed[150:272] = 0
    elif kind == "severed":
        after[374:441, 258:331] = 0
    before = after | removed
    ink = cv.dilate(before, np.ones((5, 5), np.uint8)) - before
    rotation = cv.getRotationMatrix2D((300, 300), angle, 1)

    def rotate(a):
        return cv.warpAffine(a, rotation, (600, 600), flags=cv.INTER_NEAREST)

    old, new, walls = map(rotate, (before, after, ink))
    proof = []

    def check(*, retry=True):
        return _can_trim(
            old,
            new,
            walls,
            np.zeros_like(walls),
            1200,
            barriers=True,
            preserve_loops=True,
            pocket=proof if retry else None,
        )

    if kind == "pocket":
        check()
        assert len(proof) == 1 and proof[0]["support"] >= 0.8
        return
    reason = {"traffic_island": "protected loop", "thin": "Opening", "severed": "severs"}[kind]
    with pytest.raises(ValueError, match=reason):
        check()
    if kind == "traffic_island":
        with pytest.raises(ValueError, match=reason):
            check(retry=False)
