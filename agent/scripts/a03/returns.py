"""Check a long junction edge for a missing return bank on the native scan.

Only an existing inferred edge is replaceable. The opposite bank, mouths
on two separate streets and continuous ink must agree. Do not use text,
the map name, a remembered street width or a previous version's answer.
"""

from itertools import combinations
from math import dist

import cv2
import numpy as np

from streetops.junctions import ink_support


def collapsed(r, i, size):
    """A single inferred crossing occupying at least a fifth of the perimeter."""
    ring = np.int32(r.polygon)
    length = dist(ring[i], ring[(i + 1) % len(ring)])
    return length >= max(90, 0.05 * max(size), 4 * r.radius, cv2.arcLength(ring, True) / 5)


def _anchors(plan, road, origin, target, axis, normal, span, far):
    result = []
    for other in plan.roads:
        if road.id == other.id:
            continue
        fixed = set(other.fixed_edges)
        for i, point in enumerate(other.polygon):
            if i in fixed and (i - 1) % len(other.polygon) in fixed:
                continue
            p = np.array(point)
            along = (p - origin) @ axis
            offset = (p - origin) @ normal
            projected = (target - origin) @ normal * along / ((target - origin) @ axis)
            if (
                0.02 * span < along < 0.98 * span
                and offset - projected < 0.02 * span
                and 0.05 * span < far - offset < 0.3 * span
            ):
                result.append((along, offset, other.id, p))
                if len(result) > 40:
                    return []
    return sorted(result, key=lambda row: row[0])


def _pair(gray, anchors, span):
    """Two separate mouths should anchor the same approximately parallel stroke."""
    choices = []
    for first, second in combinations(anchors, 2):
        start, x, road, a = first
        end, y, other, b = second
        stride = end - start
        if road == other or start > 0.3 * span or stride < 0.25 * span or abs(x - y) > 0.1 * stride:
            continue
        support = ink_support(gray, a, b, 4, 145)
        if support >= 0.8 and ink_support(gray, a, b, 10, 145) >= 0.95:
            choices.append((support, stride, first, second))
    if not choices:
        return None
    choices.sort(key=lambda row: row[:2], reverse=True)
    score, _, first, second = choices[0]
    # Two comparable but laterally distinct strokes are ambiguous.
    for other, _, p, q in choices[1:]:
        if score - other < 0.10 and max(abs(first[1] - p[1]), abs(second[1] - q[1])) > 12:
            return None
    return first, second


def _last_ink(gray, start, end, radius):
    """Find where an anchored stroke ends. Never snap across a gap to later dark text."""
    delta = end - start
    length = np.linalg.norm(delta)
    if not 48 <= length <= 2048:
        return None
    axis = delta / length
    normal = np.array([-axis[1], axis[0]])
    mid = start + np.arange(int(length))[:, None] * axis
    grid = mid[:, None] + np.arange(-radius, radius + 1)[None, :, None] * normal
    cols, rows = np.rint(grid).astype(int).T
    values = gray[rows.clip(0, gray.shape[0] - 1), cols.clip(0, gray.shape[1] - 1)]
    ink = values < 145
    dark = ink.any(axis=0)
    gaps = np.flatnonzero(np.convolve((~dark).astype(int), np.ones(10), "valid") == 10)
    if not len(gaps) or gaps[0] < 36 or dark[: gaps[0]].mean() < 0.90:
        return None
    i = int(gaps[0] - 1)
    offsets = np.flatnonzero(ink[:, i]) - radius
    return np.rint(mid[i] + np.median(offsets) * normal).astype(int)


def _complete(gray, plan, road, start, end, axis, normal, opposite):
    span = (end - start) @ axis
    far = (opposite - start) @ normal
    if far <= 0:
        return None
    anchors = _anchors(plan, road, start, end, axis, normal, span, far)
    found = _pair(gray, anchors, span)
    if not found:
        return None
    first, second = found
    p, q = first[-1], second[-1]
    if second[0] >= 0.70 * span:
        # The opposite stroke was recovered between two facing corners.
        return [p, q], ["junction", None, "junction"]
    # One bank disappears near an open end. Require a second contact of
    # the same side street, a surviving stroke and an opposite printed tip.
    width = far - second[1]
    if abs((end - start) @ normal - far) > 0.15 * width:
        return None
    # Measure a real free tip of the remaining bank. No extrapolation
    # if the supposed opposite end is itself just an inferred vertex.
    if ink_support(gray, end, end - axis * min(width, span / 5), 8, 145) < 0.75:
        return None
    other_side = [
        a
        for a in anchors
        if a[2] == second[2]
        and 8 < a[0] - second[0] < width
        and abs(a[1] - second[1]) < 0.12 * width
    ]
    if len(other_side) != 1:
        return None
    r = other_side[0][-1]
    tip = np.rint(r + ((end - r) @ axis) * axis).astype(int)
    if np.any(tip < 0) or np.any(tip >= gray.shape[::-1]):
        return None
    last = _last_ink(gray, r, tip, max(4, min(12, road.radius)))
    if last is None or dist(last, tip) > 2.5 * width or dist(last, tip) < 15:
        return None
    if not 0.8 * width < dist(tip, end) < 1.2 * width:
        return None
    return [p, q, r, last, tip], ["junction", None, "junction", None, "width", "cap"]


def recover(gray, plan, road, i):
    """Return inserted points and the type of every replacement span, or abstain."""
    pts = np.array(road.polygon)
    a, b = pts[i], pts[(i + 1) % len(pts)]
    radius = min(12, max(3, road.radius))
    if ink_support(gray, a, b, radius, 145) >= 0.4:
        return None
    span = np.linalg.norm(b - a)
    # Establish the tangent from the longest supported opposite segment.
    best = 0
    axis = None
    opposite = None
    for j, start in enumerate(pts):
        if j in road.fixed_edges:
            continue
        end = pts[(j + 1) % len(pts)]
        length = dist(start, end)
        if length < 0.35 * span or length <= best or (start - end) @ (b - a) < 0.93 * span * length:
            continue
        if ink_support(gray, start, end, radius, 145) >= 0.85:
            best = length
            axis = (start - end) / length
            opposite = start
    if axis is None:
        return None
    normal = np.array([-axis[1], axis[0]]) * np.sign(cv2.contourArea(np.int32(pts), oriented=True))
    reverse = (b - a) @ normal < 0
    if reverse:
        a, b, axis = b, a, -axis
    match = _complete(gray, plan, road, a, b, axis, normal, opposite)
    if match is None:
        return None
    extra, tags = match
    if reverse:
        extra = extra[::-1]
        tags = tags[::-1]
    return np.array(extra).tolist(), tags
