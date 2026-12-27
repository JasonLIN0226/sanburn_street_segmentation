"""Independent corridor discovery and narrow, exclusion-safe edits."""

import cv2
import numpy as np
import pytest
from PIL import Image

from streetops import passages


def blocks():
    a = np.full((1200, 1200, 3), [240, 235, 210], np.uint8)
    mask = np.zeros(a.shape[:2], np.uint8)
    mask[:, :310] = mask[:, 890:] = 255
    a[:560, 310:890] = a[638:, 310:890] = [232, 162, 169]
    a[557:563, 310:890] = a[635:641, 310:890] = 35
    return a, mask


def test_open_printed_passage():
    rgb, mask = blocks()
    out, added, seen = passages.connect(Image.fromarray(rgb), mask, {})
    assert seen and len(added) == 1
    assert np.all(out[598, :])
    assert not out[547, 600] and not out[653, 600]
    assert not (mask > out).any() and not mask[598, 600]
    assert cv2.connectedComponents(out)[0] == 2


@pytest.mark.parametrize("why", ["cap", "closed", "wall", "tint", "draft", "narrow", "ban"])
def test_do_not_autofill_ambiguous_ink(why):
    a, mask = blocks()
    inv = {}
    if why == "cap":
        mask[:, :310] = 0
    if why == "closed":
        a[557:641, 320:329] = 15
    if why == "wall":
        a[557:641, 580:590] = 5
    if why == "tint":
        a[565:635, 312:885] = [234, 153, 151]
    if why == "draft":
        mask[:] = 0
    if why == "narrow":
        a[635:641, 310:890] = a[647:653, 310:890]
    if why == "ban":
        inv = {"exclusions": [dict(polygon=[[590, 575], [600, 575], [600, 630], [590, 630]])]}
    out, added, _ = passages.connect(Image.fromarray(a), mask, inv)
    assert not added and out is mask


def test_skip_uniform_and_small_inputs():
    for size in (81, 600):
        assert not passages.passages(
            Image.new("RGB", (size, size)), np.ones((size, size), np.uint8), {}
        )
