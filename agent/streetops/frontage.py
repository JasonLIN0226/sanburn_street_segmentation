"""Locate a supporting printed wall inside an over-wide proposed street."""

import cv2
import numpy as np

from .surface import topology


def _paper(rgb, mask):
    """Estimate this scan's paper cast from bright parts of the proposed streets."""
    sample = rgb[::12, ::12][mask[::12, ::12] != 0]
    if len(sample) < 64:
        return None
    lab = cv2.cvtColor(sample[:, None], cv2.COLOR_RGB2LAB)[:, 0]
    return np.median(lab[lab[:, 0] >= np.median(lab[:, 0])], axis=0)


def _wall(rgb, mask, a, b, sign, radius, paper):
    # A rectified strip, sampled every four pixels along a bank and two across.
    tangent = b - a
    length = np.linalg.norm(tangent)
    if length < 100:
        return
    tangent = tangent / length
    normal = np.array([-tangent[1], tangent[0]]) * sign
    inset = max(18, radius + 5)
    depth = min(480, length * 0.65)
    dist = np.arange(-inset, depth + 54, 2)
    along = np.arange(4, length - 3, 4)
    pts = a + along[:, None, None] * tangent + dist[None, :, None] * normal
    grid = np.float32(pts)
    stripe = cv2.remap(mask, grid, None, cv2.INTER_NEAREST) != 0
    exterior = ~stripe[:, 0]
    if exterior.mean() < 0.65:
        return
    patch = cv2.remap(rgb, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).astype(np.float32)
    light = lab[:, :, 0]
    tint = np.linalg.norm(lab[:, :, 1:] - paper[1:].astype(np.float32), axis=2)
    paint = np.float32((tint >= 9) & (light > 85))
    density = cv2.blur(paint, (9, 3))
    # A long dark stroke must divide paint on the block side from paper on
    # the street side. Leave enough road beyond the wall for a through way.
    wall = (light < paper[0] - 32) & (light < cv2.blur(light, (13, 1)) - 16)
    # Color changes luminance too. A stroke has to be a trough relative to
    # BOTH sides, including the darker, painted side.
    shoulder = cv2.dilate(light, np.ones((1, 5), np.uint8))
    wall &= light + 18 < np.minimum(np.roll(shoulder, 5, 1), np.roll(shoulder, -5, 1))
    wall &= (dist >= inset) & (dist <= depth)
    wall &= (np.roll(density, 7, axis=1) > 0.55) & (np.roll(density, -7, axis=1) < 0.2)
    wall &= stripe & np.roll(stripe, -20, axis=1) & exterior[:, None]
    # Safeguard against crossing a blank driveway or the far side of the street.
    band = dist >= 0
    wall &= (paint * band).cumsum(1) >= 0.50 * (dist / 2)
    wall &= ((~stripe) & (dist > inset)).cumsum(1) == 0
    ok = wall.any(axis=1)
    if ok.mean() < 0.55:
        return
    # Read outward from clear road paper. A row of houses may present
    # several stronger internal party walls before the true frontage.
    hit = dist[::-1][wall[:, ::-1].argmax(axis=1)]
    # Fit a single straight wall robustly, then require distributed ink support.
    ids = np.flatnonzero(ok)
    third = max(1, len(ids) // 3)
    left, right = ids[:third], ids[-third:]
    slope = (np.median(hit[right]) - np.median(hit[left])) / (
        np.median(along[right]) - np.median(along[left])
    )
    if abs(slope) > 0.23:
        return
    intercept = np.median((hit - slope * along)[ok])
    line = intercept + slope * along
    near = ok & (np.abs(hit - line) <= 9)
    if near.mean() < 0.58 or min(s.mean() for s in np.array_split(near, 4)) < 0.32:
        return
    slope, intercept = np.polyfit(along[near], hit[near], 1)
    # Stop at the tested endpoints rather than extrapolating across a junction.
    lo, hi = along[near][[0, -1]]
    first, last = intercept + slope * lo, intercept + slope * hi
    a, b = a + lo * tangent, a + hi * tangent
    if min(first, last) < radius or max(first, last) > depth + 10:
        return
    cut = [a - inset * normal, b - inset * normal, b + last * normal, a + first * normal]
    return np.int32(np.rint(cut))


def limit_frontage(image, mask, inventory, check=lambda: None):
    """Only cut from a printed side. Revert the whole pass on topology changes."""
    if mask.shape != image.size[::-1] or mask.dtype != np.uint8:
        raise ValueError("Expected aligned street mask")
    rgb = np.asarray(image if image.mode == "RGB" else image.convert("RGB"))
    paper = _paper(rgb, mask)
    if paper is None:
        return mask, []
    out = mask.copy()
    accepted = []
    for road in inventory["roads"]:
        check()
        if "elevated" in (road.get("evidence", "") + " " + road.get("continuation", "")).lower():
            continue
        ring = np.int32(road["polygon"])
        sign = np.sign(cv2.contourArea(ring, oriented=True))
        if not sign:
            continue
        for i, a in enumerate(ring):
            if i and i % 64 == 0:
                check()
            if i in road["fixed_edges"]:
                continue
            cut = _wall(rgb, mask, a, ring[(i + 1) % len(ring)], sign, road["radius"], paper)
            if cut is None:
                continue
            x, y, w, h = cv2.boundingRect(cut)
            left, top = max(x - 50, 0), max(y - 50, 0)
            crop = out[top : y + h + 50, left : x + w + 50]
            candidate = crop.copy()
            cv2.fillPoly(candidate, [cut - np.int32((left, top))], 0)
            if topology(candidate) != topology(crop):
                continue
            removed = cv2.countNonZero(crop) - cv2.countNonZero(candidate)
            if removed < 1024:
                continue
            crop[:] = candidate
            accepted.append(dict(edge=i, label=road["id"], wall=cut[2:].tolist(), removed=removed))
    if not accepted or topology(out) != topology(mask):
        return mask, []
    return out, accepted
