"""Rebuild a single proposed street from printed evidence inside its own footprint.

No votes, labels or sheet identifiers enter the fit. A new shape still needs a new
semantic decision. The image can narrow a candidate, never create a longer road.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .stencil import _window


@dataclass
class Fit:
    polygon: list[list[int]]
    mouths: list
    method: str
    conflict_px: int = 0


def _bodies(rgb, street, proposal):
    """Dense paint or solid black fill, corroborated by a printed edge.

    A bare thin stroke, isolated glyph or global paper cast is insufficient.
    Operate at scan resolution: the outer margin of a wide street matters.
    """
    light, a, b = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB))
    road = (street > 0) | (proposal > 0)
    bright = road & (light >= np.percentile(light[road], 60))
    paper = np.median(light[bright])
    chroma = np.hypot(*(v.astype(np.float32) - np.float32(np.median(v[bright])) for v in (a, b)))
    color = (chroma >= max(9, 3 * np.percentile(chroma[bright], 65))) & (light > 65)
    ink = light < paper - 65
    density = cv2.boxFilter(np.uint8(color | ink), cv2.CV_16U, (13, 13), normalize=False)
    dense = np.uint8(density >= 100)
    dense = cv2.morphologyEx(
        dense, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    )
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dense, connectivity=8)
    hazard = np.zeros_like(dense)
    candidates = np.unique(labels[(proposal > 0) & (street == 0)])
    for k in candidates:
        if not k:
            continue
        x, y, w, h, area = stats[k]
        if min(w, h) < 12 or area < 360:
            continue
        roi = np.s_[y : y + h, x : x + w]
        zone = labels[roi] == k
        if (zone & (proposal[roi] > 0) & (street[roi] == 0)).sum() < 64:
            continue
        portion = np.uint8(zone)
        # Long scanner strips, letters, railway rails and round hydrant dots are
        # not buildings. A dark uncoloured mass needs a broad, filled rectangle.
        if max(w, h) > 12 * min(w, h) and min(w, h) < 30:
            continue
        if (color[roi] & zone).sum() < 0.10 * area:
            side = cv2.minAreaRect(cv2.findNonZero(portion))[1]
            if min(side) < 18 or area < 0.83 * (side[0] + 1) * (side[1] + 1):
                continue
        edge = portion - cv2.erode(portion, np.ones((9, 9), np.uint8), borderValue=0)
        nearby = cv2.dilate(np.uint8(ink[roi]), np.ones((9, 9), np.uint8))
        if cv2.countNonZero(edge & nearby) < 0.12 * cv2.countNonZero(edge):
            continue
        hazard[roi] |= portion
    # Faded fills can have less chroma than an ordinary dense building. Only
    # admit this weaker colour cue INSIDE a closed ink cell. Reconstitute the
    # whole face so the mask cannot snake between letters printed within it.
    stroke = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, np.ones((15, 15), np.uint8))
    walls = cv2.morphologyEx(
        np.uint8((light < paper - 40) & (stroke > 20)), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
    )
    _, labels, stats, _ = cv2.connectedComponentsWithStats(1 - walls, connectivity=4)
    faint = max(5, 2 * np.percentile(chroma[bright], 65))
    for k in np.unique(labels[(proposal > 0) & (street == 0)]):
        if not k:
            continue
        x, y, w, h, size = stats[k]
        if (
            x == 0
            or y == 0
            or x + w >= light.shape[1]
            or y + h >= light.shape[0]
            or min(w, h) < 16
            or max(w, h) > 900
            or size < max(256, 0.30 * w * h)
        ):
            continue
        sl = np.s_[y : y + h, x : x + w]
        zone = labels[sl] == k
        if (chroma[sl][zone] >= faint).mean() < 0.60:
            continue
        hull = cv2.convexHull(cv2.findNonZero(np.uint8(zone)))
        rect = cv2.minAreaRect(hull)
        if cv2.contourArea(hull) >= 0.85 * np.prod(rect[1]):
            cv2.fillConvexPoly(hazard[sl], np.int32(np.rint(cv2.boxPoints(rect))), 1)
        else:
            hazard[sl] |= zone
    return hazard


def _outline(bits, initial, forbidden, origin, shape):
    """Fit one simple ring, then check its raster, including simplification error."""
    contours, hierarchy = cv2.findContours(bits, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None or len(contours) != 1:
        return
    for tolerance in (1.25, 2.5, 4):
        poly = cv2.approxPolyDP(contours[0], tolerance, True).reshape(-1, 2)
        if not 3 <= len(poly) <= 48:
            continue
        ring = (poly + origin).tolist()
        if not _window(ring, shape):
            continue
        raster = np.zeros_like(bits)
        cv2.fillPoly(raster, [poly], 1)
        if (raster & forbidden).any():
            continue
        # A one-pixel raster seam on a long oblique edge is rounded differently
        # after a vertex is inserted. Retain the original envelope at write time.
        if (raster > cv2.dilate(initial, np.ones((3, 3), np.uint8))).any():
            continue
        return ring


def _bank_samples(gray, cap, origin, length):
    """Return separate sight lines for each bank and mark unsampled paper."""
    a, b, unit, width = cap
    across = (b - a) / width
    stations = np.arange(0, length, 4)
    offsets = np.arange(-14, 15)
    for bank in (a, b):
        sample = bank - origin + stations[:, None, None] * unit + offsets[:, None] * across
        x, y = np.int32(np.rint(sample)).transpose(2, 0, 1)
        inside = ((x >= 0) & (y >= 0) & (x < gray.shape[1]) & (y < gray.shape[0])).all(1)
        strip = gray[y.clip(0, gray.shape[0] - 1), x.clip(0, gray.shape[1] - 1)].astype(np.int16)
        # A local trough, not darkness of the page edge or a solid wash.
        evidence = inside & (
            np.minimum(strip[:, :5].max(1), strip[:, -5:].max(1)) - strip[:, 5:-5].min(1) > 30
        )
        yield stations, inside, evidence


def _breaks(gray, cap, origin, length, *, visible=False):
    """Distinguish a physical end from the limit of the field of view."""
    for stations, inside, evidence in _bank_samples(gray, cap, origin, length):
        runs = cv2.morphologyEx(
            np.uint8(evidence[:, None]), cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8)
        )
        for lo, hi in np.flatnonzero(np.diff(np.int8(np.r_[False, runs[:, 0], False]))).reshape(
            -1, 2
        ):
            if (
                hi - lo >= 16
                and evidence[lo:hi].mean() >= 0.75
                and hi + 8 <= len(stations)
                and not evidence[hi : hi + 8].any()
                and (not visible or inside[hi : hi + 8].all())
            ):
                yield float(stations[hi - 1])


def end_evidence(image, shape, cap, fit):
    """Find a positive anchor for the retained end, independent of the vote.

    A collision explains where to stop growing. It does not by itself establish
    that a street reaches the obstacle. Sample the proposed length, never the
    discarded suffix. A clipped bank is unknown, not a visible end.
    """
    if len(fit.mouths) == 2:
        return "second_mouth"
    roi, origin = _window(fit.polygon, shape)
    box = (roi[1].start, roi[0].start, roi[1].stop, roi[0].stop)
    gray = np.asarray(image.crop(box).convert("L"))
    a, b, unit, width = cap
    axis = np.array([b[1] - a[1], a[0] - b[0]])
    length = np.max((np.float64(fit.polygon) - a) @ (axis / (axis @ unit)))
    # Reuse the same 16 stations and 75% ink criterion as a printed stop.
    # The two banks must be present over the same run near the proposed end.
    signals = []
    for stations, _, seen in _bank_samples(gray, cap, origin, length):
        tail = seen[stations >= length - max(64, width)]
        if len(tail) < 16:
            break
        signals.append(np.convolve(tail, np.ones(16), "valid") >= 12)
    if len(signals) == 2 and (signals[0] & signals[1]).any():
        return "paired_banks"
    if any(abs(z - length) <= 8 for z in _breaks(gray, cap, origin, length + 48, visible=True)):
        return "printed_end"
    return "unconfirmed"


def limit_fit(image, mask, polygon, cap, fit, max_pixels):
    """Offer a physically supported prefix when the full action exceeds the cap."""
    if not fit.polygon or len(fit.mouths) != 1:
        return fit
    roi, origin = _window(polygon, mask.shape)
    old = mask[roi]
    fill = np.zeros(old.shape, np.uint8)
    cv2.fillPoly(fill, [np.int32(fit.polygon) - origin], 1)
    if np.count_nonzero(fill & (old == 0)) <= max_pixels:
        return fit
    a, b, unit, width = cap
    normal = np.array([b[1] - a[1], a[0] - b[0]])
    along = normal / (normal @ unit)
    box = (roi[1].start, roi[0].start, roi[1].stop, roi[0].stop)
    gray = np.asarray(image.crop(box).convert("L"))
    length = np.max((np.float64(fit.polygon) - a) @ along)
    x0, y0 = a - origin
    yy, xx = np.ogrid[: old.shape[0], : old.shape[1]]
    distance = (xx - x0) * along[0] + (yy - y0) * along[1]
    forbidden = cv2.erode(1 - fill, np.ones((3, 3), np.uint8))
    for stop in sorted(_breaks(gray, cap, origin, length), reverse=True)[:16]:
        if stop < max(96, width):
            break
        short = fill & (distance <= stop)
        if np.count_nonzero(short & (old == 0)) > max_pixels:
            continue
        revised = _outline(short, fill, forbidden, origin, mask.shape)
        if revised:
            return Fit(revised, fit.mouths, "bank_end", fit.conflict_px)
    return fit


def rebuild(image, mask, polygon, cap, through):
    window = _window(polygon, mask.shape)
    if not window or image.size != mask.shape[::-1]:
        raise ValueError("Invalid reconstruction window")
    roi, origin = window
    street = mask[roi]
    box = (roi[1].start, roi[0].start, roi[1].stop, roi[0].stop)
    fill = np.zeros(street.shape, np.uint8)
    cv2.fillPoly(fill, [np.int32(polygon) - origin], 1)
    a, b, unit, width = cap
    across = (b - a) / width
    normal = np.array([across[1], -across[0]])
    along = normal / (normal @ unit)
    length = np.max((np.float64(polygon) - a) @ along)
    start = np.rint([a, b]).astype(int).tolist()
    ports = [start]
    if through:
        ports.append(np.rint(np.float64(start) + unit * (length - 12)).astype(int).tolist())
    # Read an extra halo for wall closure only. It never enlarges the writable area.
    left, top, right, bottom = box
    lo, hi = max(0, left - 128), max(0, top - 128)
    u, v = min(image.width, right + 128), min(image.height, bottom + 128)
    context = np.s_[top - hi : bottom - hi, left - lo : right - lo]
    region = mask[hi:v, lo:u]
    proposal = np.zeros(region.shape, np.uint8)
    proposal[context] = fill
    bodies = _bodies(np.asarray(image.crop((lo, hi, u, v)).convert("RGB")), region, proposal)[
        context
    ]
    intrusion = (bodies > 0) & (fill != 0) & (street == 0)
    count = int(intrusion.sum())
    if not count:
        return Fit(polygon, ports, "original")
    y, x = np.nonzero(intrusion)
    hits = np.column_stack([x, y]) + origin - a
    stations = hits @ along
    distances = (hits - stations[:, None] * unit) @ across
    protected = cv2.dilate(bodies, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    # Narrow only at a flank. A central obstruction is not permission to
    # trace a detour into a courtyard or through the far side of the block.
    if ((distances < width * 0.30) | (distances > width * 0.70)).all():
        revised = _outline(fill & (1 - protected), fill, bodies, origin, mask.shape)
        if revised:
            return Fit(revised, ports, "follow_wall", count)
    stop = float(stations.min()) - 10
    if stop >= max(96, 0.95 * width):
        # Intersect a half-plane with the original raster, including tapered ends.
        x0, y0 = a - origin
        yy, xx = np.ogrid[: fill.shape[0], : fill.shape[1]]
        short = (xx - x0) * along[0] + (yy - y0) * along[1] <= stop
        revised = _outline(fill & short, fill, bodies, origin, mask.shape)
        if revised:
            return Fit(revised, [start], "stop_before_wall", count)
    return Fit([], [], "obstructed", count)
