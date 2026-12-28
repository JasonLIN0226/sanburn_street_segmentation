"""Read local solid strokes at surveyed cross sections. No road or mask decisions."""

from __future__ import annotations

import math

import cv2
import numpy as np


def _sample(image, xy):
    # Crop only this neighbourhood. Never repeat boundary pixels outside a scan.
    pos = np.rint(xy).astype(np.int32)
    x0, y0 = pos.min(axis=(0, 1))
    x1, y1 = pos.max(axis=(0, 1)) + 1
    if x0 < 0 or y0 < 0 or x1 > image.width or y1 > image.height:
        return None
    rgb = np.asarray(image.crop((int(x0), int(y0), int(x1), int(y1))).convert("RGB"))
    return rgb[pos[..., 1] - y0, pos[..., 0] - x0]


def _stroke(image, end, normal, along, radius):
    """Search local straight lines in a small oriented strip around one end."""
    half = len(along) // 2
    margin = radius + half // 4 + 9
    band = np.arange(-margin, margin + 1)
    strip = _sample(image, end + along[:, None, :] + band[None, :, None] * normal)
    if strip is None:
        return None
    gray = cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY)
    # Merge small gaps across the pen, never along its direction of travel.
    black = gray < min(165, float(np.percentile(gray, 80)) - 45)
    # Score a stroke once at its midline. The two edges of a thick pen
    # mark are not two different competing banks.
    solid = cv2.morphologyEx(black.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
    idx = np.arange(gray.shape[1])
    before = np.maximum.accumulate(np.where(solid, -1, idx), axis=1)
    after = np.minimum.accumulate(np.where(solid, len(idx), idx)[:, ::-1], axis=1)[:, ::-1]
    mid = (solid > 0) & (after - before <= 18) & (abs(2 * idx - before - after) <= 1)
    dark = cv2.dilate(mid.astype(np.uint8), np.ones((1, 5), np.uint8))
    offset = np.arange(-radius, radius + 1)
    offset = offset[dark[half, margin + offset] > 0]
    if not len(offset):
        return None
    rise = np.arange(-(half // 4), half // 4 + 1)
    t = np.linspace(-1, 1, len(along))
    positions = margin + np.rint(rise[:, None] * t).astype(int)
    row = np.arange(len(along))
    cols = positions[:, None, :] + offset[None, :, None]
    hits = dark[row, cols]
    scores = hits.mean(axis=2)
    if scores.max() < 0.93:
        return None
    # Among equally complete runs prefer the best match to the central axis.
    i, j = np.unravel_index((scores + mid[row, cols].mean(axis=2) * 0.06).argmax(), scores.shape)
    run = hits[i, j]
    if min(part.mean() for part in np.array_split(run, 12)) < 0.72 or not (run[0] and run[-1]):
        return None
    # Is there a competing line? Even an equally long dark feature must not
    # break the tie between a frontage, an interior track or a double ruling.
    if np.any(scores[:, abs(offset - offset[j]) > 6] >= 0.80):
        return None
    x = cols[i, j]
    if dark[row, x].mean() < 0.93 or black[row, x].mean() < 0.7:
        return None
    return np.asarray([end + along[k] + normal * (x[k] - margin) for k in (0, -1)])


def measure_pair(image, section):
    """Return two short measured segments or nothing. Never extend past the evidence."""
    a, b = np.asarray(sorted((section.a, section.b)), float)
    width = math.dist(a, b)
    if not 32 <= width <= min(1024, min(image.size) / 2):
        return None
    n = (b - a) / width
    half = min(128, max(48, round(width * 0.45)))
    # A corner can invalidate the longer run. A shorter measurement must
    # independently pass all tests, and covers only its own endpoints.
    result = _measure_at(image, a, b, n, width, half)
    if result is None and half > 64:
        return _measure_at(image, a, b, n, width, 64)
    return result


def _measure_at(image, a, b, n, width, half):
    along = np.arange(-half, half + 1)[:, None] * np.array([-n[1], n[0]])
    radius = max(5, min(28, round(width * 0.10)))
    left = _stroke(image, a, n, along, radius)
    if left is None:
        return None
    right = _stroke(image, b, n, along, radius)
    if right is None:
        return None
    widths = (right - left) @ n
    if abs(widths[0] - widths[1]) > min(width * 0.12, half * 0.14):
        return None
    # Inspect the space between them. Avoid heavily tinted blocks and possible
    # rail tracks. A clear interior alone cannot demonstrate street access.
    roots = np.linspace(left[0], left[1], 49)
    ends = np.linspace(right[0], right[1], 49)
    inset = 7 / min(widths)
    s = np.linspace(inset, 1 - inset, round(width))[None, :, None]
    strip = _sample(image, roots[:, None, :] + (ends - roots)[:, None, :] * s)
    if strip is None:
        return None
    gray = cv2.cvtColor(strip, cv2.COLOR_RGB2GRAY)
    dark = gray < min(165, float(np.percentile(gray, 80)) - 45)
    if dark.mean() > 0.13 or (np.ptp(strip, axis=2) > 48).mean() > 0.12:
        return None
    if cv2.dilate(dark.astype(np.uint8), np.ones((1, 7), np.uint8)).mean(axis=0).max() > 0.94:
        return None
    return np.rint([left, right]).astype(int).tolist()


def bank_evidence(image, sections, check):
    """Favour distinct, wide, continuous stretches, with a bounded planning receipt."""
    unique = {}
    for section, _ in sections:
        key = tuple(sorted((tuple(section.a), tuple(section.b))))
        unique.setdefault(key, section)
    candidates = []
    for section in unique.values():
        check()
        pair = measure_pair(image, section)
        if pair:
            strength = min(math.dist(*line) for line in pair) * math.dist(section.a, section.b)
            candidates.append((-strength, pair, section.road_id))
    rows, used = [], []
    for _, pair, road in sorted(candidates):
        centers = np.mean(pair, axis=1)
        if any(
            max(math.dist(a, b) for a, b in zip(centers, order, strict=True)) < 48
            for prev in used
            for order in (prev, prev[::-1])
        ):
            continue
        used.append(centers)
        rows.append([road, *(start + end for start, end in pair)])
        if len(rows) == 12:
            break
    return dict(tested=len(unique), paired=len(candidates), runs=rows)


def plan_advice(evidence):
    fields = dict(
        detail_use="Reuse the full survey and native views. Where both solid banks agree with a measured straight segment, do not zoom just to measure it again. Group distinct uncertainties. Recheck road identity through crossings and branches. Zoom for any unresolved turn, junction, wall or exit. Submit when resolved."
    )
    if evidence["runs"]:
        fields.update(
            native_ink=evidence["runs"],
            key="Each [survey ID, segment, segment] is a local pair of solid strokes near a section. Each segment is native [x1,y1,x2,y2]. Check road identity and actual banks on the scan. These short samples do not determine access, turns or endpoints. Never extrapolate them across corners or assume an unlisted street is missing.",
        )
    return fields
