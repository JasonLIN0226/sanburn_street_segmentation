"""Only verified walls may constrain a printed bank."""

import cv2
import numpy as np
import pytest
from PIL import Image

from streetops.config import Settings
from streetops.frontage import limit_frontage
from streetops.surface import topology


def scene(*, color=True, ink=True, fixed=False, elevated=False):
    rgb = np.full((480, 600, 3), (243, 240, 220), np.uint8)
    if color:
        rgb[60:420, 280:480] = [226, 165, 177]
    if ink:
        rgb[60:420, 278:283] = 25
    mask = np.zeros(rgb.shape[:2], np.uint8)
    ring = [[110, 60], [416, 60], [416, 419], [110, 419]]
    cv2.fillPoly(mask, [np.int32(ring)], 255)
    road = dict(
        polygon=ring,
        radius=9,
        fixed_edges=[0, 1, 2] if fixed else [0, 2],
        id="test",
        evidence="elevated street over warehouses" if elevated else "Building fronts",
    )
    return rgb, mask, {"roads": [road]}


@pytest.mark.parametrize("rotations", range(4))
def test_wall_constrains_street_at_different_orientations(rotations):
    rgb, mask, inv = scene()
    rgb[60:420, 369:375] = 0  # also see unrelated interior ink
    road = inv["roads"][0]
    for _ in range(rotations):
        road["polygon"] = [[y, mask.shape[1] - 1 - x] for x, y in road["polygon"]]
        rgb, mask = np.rot90(rgb), np.rot90(mask)
    out, edits = limit_frontage(Image.fromarray(rgb), mask, inv)
    assert len(edits) == 1 and edits[0]["edge"] == 1
    assert topology(mask) == topology(out)
    assert not np.any(out > mask)
    assert np.count_nonzero(mask != out) == edits[0]["removed"]
    assert np.rot90(out, -rotations)[200, 270] == 255
    assert np.rot90(out, -rotations)[200, 292] == 0


@pytest.mark.parametrize(
    "key,value", [("ink", False), ("color", False), ("fixed", True), ("elevated", True)]
)
def test_no_action_on_tint_or_line_alone_or_protected_segments(key, value):
    rgb, mask, inv = scene(**{key: value})
    out, edits = limit_frontage(Image.fromarray(rgb), mask, inv)
    assert out is mask and not edits


def test_no_cut_on_empty_or_bad_grid(tmp_path):
    rgb, mask, inv = scene()
    mask[:] = 0
    img = Image.fromarray(rgb)
    assert not limit_frontage(img, mask, inv)[1]
    with pytest.raises(ValueError, match="aligned"):
        limit_frontage(img, mask[:1], inv)
    with pytest.raises(ValueError, match="evidence"):
        Settings(tmp_path, guard="frontage")
    assert Settings(tmp_path, guard="frontage", street_policy="evidence").guard == "frontage"


def test_no_cut_on_local_disconnection():
    rgb, mask, inv = scene()
    mask[225:240, 416:580] = 255
    out, edits = limit_frontage(Image.fromarray(rgb), mask, inv)
    assert out is mask and not edits


@pytest.mark.parametrize(
    "evidence,permitted",
    [
        ("Approach ending near a bridge", True),
        ("Iron bridge across the canal", False),
        ("Deck", False),
        ("Overpass", False),
    ],
)
def test_strict_automatic_frontage_requires_banks_even_near_a_bridge(evidence, permitted):
    for ink in (False, True):
        rgb, mask, inv = scene(ink=ink)
        inv["roads"][0]["evidence"] = evidence
        protected, edits = limit_frontage(Image.fromarray(rgb), mask, inv, strict=True)
        assert bool(edits) == (ink and permitted)
        assert not np.any(protected > mask)
