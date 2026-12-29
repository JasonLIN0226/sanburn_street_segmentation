"""Verify additions on the same native pixels the renderer will publish.

The model chooses the surface. This check may abstain, never synthesize an
extension. A later proposal cannot acquire support from an earlier one.
"""

from __future__ import annotations

import cv2
import numpy as np

from .focus import STEP
from .render import _fit, padded_box


def _reachable(old, added, ink, radius):
    """Dark walls block travel, even across an otherwise paper-coloured parcel."""
    wall = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    paper = (old | added) & (1 - wall)
    n, labels = cv2.connectedComponents(paper, connectivity=4)
    # A sliver of blue on the far side of a wall is not an open street mouth.
    deep = cv2.distanceTransform(old, cv2.DIST_L2, 5) > radius
    linked = np.zeros(n, bool)
    linked[labels[deep]] = True
    stranded = np.uint8((added & paper) & ~linked[labels])
    # The small closed counters of letters and numerals are also islands.
    return cv2.distanceTransform(np.pad(stranded, 1), cv2.DIST_L2, 5).max() <= radius


def _longest(mask):
    """Longest consecutive run on a circular contour."""
    if mask.all():
        return len(mask)
    gaps = np.flatnonzero(~mask)
    return int(np.diff(np.r_[gaps, gaps[0] + len(mask)]).max()) - 1


def _two_banks(rim, mouth, supported, radius):
    """An open-ended branch needs paired print beyond its street contact."""
    if len(mouth) < 2 * radius:
        return False
    direction = cv2.fitLine(mouth, cv2.DIST_L2, 0, 0.01, 0.01).reshape(-1)[:2]
    relative = rim - mouth.mean(axis=0)
    along = relative @ direction
    depth = relative @ np.array([-direction[1], direction[0]])
    if depth.mean() < 0:
        depth = -depth
    # Matched depth intervals prevent a single curved stroke, alternating
    # dashes or the end cap from impersonating two continuous banks.
    bins = np.floor(depth / radius).astype(int)
    last = int(bins.max()) - 1
    if last < 4:
        return False
    left = bins[supported & (along < -radius)]
    right = bins[supported & (along > radius)]
    matched = np.intersect1d(left, right)
    return bool(np.count_nonzero((matched > 0) & (matched <= last)) >= last * 0.75)


def _evidence(component, street, stroke, radius, *, corridor=False):
    rim = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0][:, 0]
    coords = rim[:, 1], rim[:, 0]
    edge, pen = street[coords], stroke[coords]
    adjoining = edge <= 2
    contact = rim[adjoining & (pen > radius)]
    enclosed = 0
    if len(contact) >= 3:
        hull = cv2.fillConvexPoly(np.zeros_like(component), cv2.convexHull(contact), 1)
        enclosed = cv2.countNonZero(hull & component)
    # Only score the newly exposed outer boundary. Look along it for continuous
    # print. A few characters, hatch marks or dashed pipes cannot prove a bank.
    exposed = edge > radius
    window = 4 * radius + 1
    near = np.pad(np.float32(pen <= radius / 2), window // 2, mode="wrap")
    continuous = np.convolve(near, np.ones(window), mode="valid") >= 0.9 * window
    result = dict(
        area=cv2.countNonZero(component),
        rim=len(rim),
        adjoining=int(adjoining.sum()),
        mouth=len(contact),
        enclosed=enclosed,
        exposed=int(exposed.sum()),
        supported=int((exposed & continuous).sum()),
        # Count the physical length of a gap-free run. Counting only window
        # centres would discard half a window at each end of a real bank.
        longest=_longest(exposed & (pen <= radius / 2)),
    )
    if corridor:
        result["paired_banks"] = _two_banks(rim, contact, exposed & continuous, radius)
    return result


def _check_paper(old, added, ink, radius, evidence, *, corridor=False):
    if not _reachable(old, added, ink, radius):
        raise ValueError("Wall separates new paper from street")
    street = cv2.distanceTransform(1 - old, cv2.DIST_L2, 5)
    stroke = cv2.distanceTransform(1 - ink, cv2.DIST_L2, 5)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(added)
    found = False
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        # Ignore only tiny raster fragments separated from the main addition.
        if area < STEP**2 * 15:
            continue
        found = True
        sl = np.s_[y : y + h, x : x + w]
        p = _evidence(np.uint8(labels[sl] == i), street[sl], stroke[sl], radius, corridor=corridor)
        evidence.append(p)
        # A broad attachment or flanking approaches distinguish filling a recess
        # from starting a new branch. Check each piece, not the pooled polygon.
        if p["mouth"] < radius or (
            3 * p["adjoining"] < p["rim"]
            and 3 * p["enclosed"] < p["area"]
            and not p.get("paired_banks")
        ):
            raise ValueError("No open, bracketing street contact")
        # Recesses bracketed on several sides need not have all of their
        # perimeter printed. Still demand one uninterrupted run at the scale
        # of this component, not a sum of scattered ink fragments.
        flanked = 3 * p["enclosed"] >= 2 * p["area"]
        long_bank = p["longest"] >= max(4 * radius, np.sqrt(p["area"]) / 4)
        if 2 * p["supported"] < p["exposed"] and not (flanked and long_bank):
            raise ValueError("Unsupported outer frontage")
    if not found:
        raise ValueError("No material snapped addition")


def check_addition(gray, preview, old, revised, target, protected, evidence):
    """Check the proposed snapped union against the unmodified review preview."""
    if len(old.exclusions) != len(revised.exclusions):
        raise ValueError("Would release a previous exclusion")
    road = revised.roads[-1].model_dump()
    radius = max(STEP, road["radius"])
    ring = _fit(gray, road, 0.022, [], trace_banks=True)
    a, b, c, d = padded_box(road["polygon"], gray.shape[::-1], pad=4 * radius)
    origin = np.int32([a, b])
    before = np.uint8(preview[b:d, a:c] != 0)
    added = cv2.fillPoly(np.zeros_like(before), [ring - origin], 1) & (1 - before)
    for exclusion in revised.exclusions:
        cut = exclusion.model_dump()
        x, y, u, v = padded_box(cut["polygon"], gray.shape[::-1], pad=cut["radius"])
        if x < c and y < d and u > a and v > b:
            cv2.fillPoly(added, [_fit(gray, cut, 0.035, []) - origin], 0)
    for x, y in protected:
        if a <= x < c and b <= y < d and added[y - b, x - a]:
            raise ValueError("Snap covers a protected point")
    x, y, w, h = cv2.boundingRect(added)
    left, top, right, bottom = target["box"]
    if not (left <= x + a and top <= y + b and x + a + w <= right and y + b + h <= bottom):
        raise ValueError("Snapped addition leaves the view")
    local = gray[b:d, a:c]
    ink = np.uint8(local < min(165, float(np.percentile(local, 80)) - 40))
    _check_paper(before, added, ink, radius, evidence)
