from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from streetops.discovery import complete, discover


def sample(*, walls=True, through=True, block=False):
    gray = np.full((512, 640, 3), 239, np.uint8)
    mask = np.zeros(gray.shape[:2], np.uint8)
    if walls:
        for y in (180, 268):
            cv2.line(gray, (80, y), (590, y), (20,) * 3, 4)
    # Two other wide roads keep the proposed bridge within the 10% sheet cap.
    mask[:160, :] = 255
    mask[310:, :] = 255
    mask[180:269, 68:211] = 255
    if through:
        mask[160:290, 440:601] = 255
    if block:
        gray[180:269, 280:405] = (196, 55, 13)
    roads = [dict(polygon=[[68, 180], [210, 180], [210, 268], [68, 268]], fixed_edges=[1, 3])]
    inv = dict(roads=roads, exclusions=[], unresolved=[])
    return Image.fromarray(gray), mask, inv


def test_complete_reaches_opposite_street_by_its_two_banks():
    im, mask, inv = sample()
    out, rings, actions = complete(
        SimpleNamespace(source=im, guard="corridors", check=lambda: None), mask, inv, []
    )
    assert len(rings) == 1 and rings[0]["through"] and rings[0]["auto"]
    assert actions[0]["outcome"] == "applied" and out[220, 332]
    assert not mask[220, 332] and not out[160, 332]
    mask[:160, :] = 0
    mask[310:, :] = 0
    out, _, records = complete(
        SimpleNamespace(source=im, guard="corridors", check=lambda: None), mask, inv, []
    )
    assert records[0]["outcome"] == "area" and np.array_equal(out, mask)


def test_a_scan_gap_alone_is_never_a_street():
    for kw in (dict(walls=False), dict(block=True)):
        image, mask, inv = sample(**kw)
        assert not discover(image, mask, inv, [], lambda: None)
    mask.fill(0)
    assert not discover(image, mask, inv, [], lambda: None)


def test_one_mouth_needs_review_and_an_exclusion_vetoes_an_auto_join():
    im, mask, inv = sample(through=False)
    agent = SimpleNamespace(source=im, guard="corridors", check=lambda: None)
    out, rings, actions = complete(agent, mask, inv, [])
    assert rings and not actions and out is mask
    im, mask, inv = sample()
    inv["exclusions"] = [dict(polygon=[[270, 200], [310, 200], [310, 230], [270, 230]])]
    out, _, actions = complete(agent, mask, inv, [])
    assert actions[0]["outcome"] == "excluded" and np.array_equal(mask, out)


def test_pockets_need_an_entrance_and_keep_a_closed_outline():
    image, mask, inv = sample()
    inv["unresolved"] = [{"box": [201, 163, 458, 289]}]
    options = discover(image, mask, inv, [], lambda: None, pockets=True)
    pocket = next(q for q in options if q.kind == "pocket")
    assert not pocket.auto
    assert cv2.pointPolygonTest(np.int32(pocket.polygon), (280, 225), False) > 0
    mask[170:285, :] = 0
    assert not discover(image, mask, inv, [], lambda: None, pockets=True)
