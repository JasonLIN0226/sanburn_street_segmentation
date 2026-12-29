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
from streetops.corridors import CorridorSurvey, _frontage, _islands, corridors
from streetops.focus import STEP, _draft
from streetops.geometry_memory import Edit
from streetops.perception import Unsuitable
from streetops.ranked_review import RankedGeometryMemory
from streetops.region_memory import CorridorChoice, CorridorMemory, resolve, windows
from streetops.render import render
from streetops.topology import cut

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
def test_review_restores_only_a_supported_arm_inside_an_exclusion(obstacle):
    sheet = _sheet()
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


def test_replay_checks_the_raster_used_to_make_a_decision(monkeypatch):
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
        **OPTIONS,
    )
    assert agent.compact()["roads"]
    assert [r["step"] for r in calls] == ["perception.0", "geometry_review.0"]
    assert agent.geometry.surface is None and agent.geometry.preview is None
    mask = first_mask(calls, events, "corridor_geometry", im.size, source=im)
    assert mask[405, 400] and not mask[310, 400]
    receipt = next(e["data"] for e in events if e["kind"] == "perception")
    assert len(receipt["geometry"]) == 6
    other = _sheet()
    other.paper[120, 120] = 0
    monkeypatch.setattr(scan, "corridors", lambda *args: other)
    with pytest.raises(ValueError, match="Changed local geometry"):
        first_mask(calls, events, "corridor_geometry", im.size, source=im)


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
