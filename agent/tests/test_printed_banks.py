"""Source priority across the instruction, trace, and mask stages."""

import cv2
import numpy as np
import pytest
from PIL import Image

from scripts.a03.agent import policy
from streetops.render import render, snap


@pytest.mark.parametrize("stage", ["read", "plan", "compact", "grouped", "review"])
def test_all_routes_prioritize_observed_banks(stage):
    guide = policy(stage)
    for phrase in (
        "ALWAYS outranks",
        "BOTH sides of the gap",
        "last supported tips",
        "Do not straighten",
    ):
        assert phrase in guide
    assert "extend BOTH banks" not in guide and "Carry that strip" not in guide
    if stage in ("plan", "grouped", "compact"):
        assert "two distinct street-wall corners" in guide
        assert "do not establish an exit" in guide
        assert "unbounded apron" in guide


def faint_bend(gray, sign=1):
    image = np.full((120, 341), 210, np.uint8)
    x = np.arange(20, 321)
    y = 40 + sign * np.rint(10 * np.sin(np.linspace(0, np.pi, len(x)))).astype(int)
    cv2.polylines(image, [np.int32(np.c_[x, y])], False, gray, 2)
    return image, y


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("gray", [165, 175, 182])
def test_faint_continuous_bank_wins_over_shorter_chord(gray, sign, reverse):
    image, target = faint_bend(gray, sign)
    blurred = cv2.GaussianBlur(image, (3, 3), 0.6)
    a, b = (20, 40), (320, 40)
    if reverse:
        a, b = b, a
        target = target[::-1]
    legacy, _ = snap(blurred, a, b, 12, 0.022)
    traced, _ = snap(blurred, a, b, 12, 0.022, trace=True)
    assert np.mean(np.abs(legacy[:, 1] - target)) > 4
    assert np.max(np.abs(traced[:, 1] - target)) <= 1
    assert tuple(traced[0]) == a and tuple(traced[-1]) == b


@pytest.mark.parametrize(
    "mark", ["blank", "parallel", "letters", "dashes", "gap", "clear", "crossing"]
)
def test_unanchored_or_fragmentary_ink_cannot_relax_the_distance_prior(mark):
    image, _ = faint_bend(172)
    if mark == "blank":
        image.fill(210)
    if mark == "parallel":
        image.fill(210)
        image[48:51, :] = 174
    if mark == "letters":
        image.fill(210)
        cv2.putText(image, "ROAD", (70, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, 85, 2)
    if mark == "dashes":
        image[:, np.arange(image.shape[1]) % 18 < 7] = 210
    if mark == "gap":
        image[:, 160:195] = 210
    if mark == "clear":
        image[39:42] = 60
    if mark == "crossing":
        image.fill(210)
        cv2.line(image, (140, 0), (180, 80), 16, 3)
    blurred = cv2.GaussianBlur(image, (3, 3), 0.6)
    args = blurred, (20, 40), (320, 40), 12, 0.022
    assert np.array_equal(snap(*args)[0], snap(*args, trace=True)[0])


def test_only_printed_road_segments_use_the_second_pass():
    image, _ = faint_bend(170)
    scan = Image.fromarray(image).convert("RGB")
    road = dict(
        id="bank",
        name="Arc",
        evidence="Bend",
        continuation="None",
        exits=[],
        radius=12,
        fixed_edges=[1, 2, 3],
        polygon=[[20, 40], [320, 40], [320, 100], [20, 100]],
    )
    inv = dict(roads=[road], exclusions=[], unresolved=[])
    stats = {}
    before, *_ = render(scan, inv)
    after, *_ = render(scan, inv, trace_banks=True, trace_stats=stats)
    assert before[44, 170] and not after[44, 170]
    assert stats == dict(checked=1, changed=1)
    assert np.array_equal(after, render(scan, inv, trace_banks=True)[0])
    road["fixed_edges"].append(0)
    assert np.array_equal(
        render(scan, inv, trace_banks=True, trace_stats=stats)[0], render(scan, inv)[0]
    )
    assert stats == dict(checked=0, changed=0)
