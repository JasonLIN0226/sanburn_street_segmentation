"""Locate a supporting printed wall inside an over-wide proposed street."""

import cv2
import numpy as np

from . import topology as network
from .surface import topology

BANK_STEP = 4


def _paper(rgb, mask):
    """Estimate this scan's paper cast from bright parts of the proposed streets."""
    sample = rgb[::12, ::12][mask[::12, ::12] != 0]
    if len(sample) < 64:
        return None
    lab = cv2.cvtColor(sample[:, None], cv2.COLOR_RGB2LAB)[:, 0]
    return np.median(lab[lab[:, 0] >= np.median(lab[:, 0])], axis=0)


def _wall(rgb, mask, a, b, sign, radius, paper, strict=False):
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
    along = np.arange(BANK_STEP, length - 3, BANK_STEP)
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
    if strict:
        # Two strong buildings on either side can dominate the fit. Never
        # trim across a passage where clear street paper runs all the way
        # through that wall. Let the final pass fit each solid side separately.
        reach = intercept + slope * along + inset
        through = (dist >= 0) & (dist <= reach[:, None])
        obstacle = (tint >= 9) | (light < paper[0] - 32)
        clear = (along > lo) & (along < hi) & ~(obstacle & through).any(axis=1)
        if (clear[1:] & clear[:-1]).any():
            return
    first, last = intercept + slope * lo, intercept + slope * hi
    a, b = a + lo * tangent, a + hi * tangent
    if min(first, last) < radius or max(first, last) > depth + 10:
        return
    cut = [a - inset * normal, b - inset * normal, b + last * normal, a + first * normal]
    return np.int32(np.rint(cut))


def _shorter_cut(crop, candidate, wall, origin, ports):
    """Keep an extra measured sample at each shoulder of a pinched cut.

    A slanted line can leave a thin tooth at either end. Only shorten along
    this same wall. Keep both the depth and all connectivity tests fixed.
    """
    a, b = np.float64(wall)
    size = np.linalg.norm(b - a)
    if size <= 2 * BANK_STEP:
        return
    axis = (b - a) / size
    y, x = np.nonzero(crop != candidate)
    stations = (x + origin[0] - a[0]) * axis[0] + (y + origin[1] - a[1]) * axis[1]
    active = (stations >= BANK_STEP) & (stations <= size - BANK_STEP)
    if active.all() or active.sum() < 1024:
        return
    fitted = crop.copy()
    fitted[y[active], x[active]] = 0
    if topology(crop) != topology(fitted) or network.cut(crop, fitted, ports=ports, origin=origin):
        return
    ends = np.rint([a + axis * BANK_STEP, b - axis * BANK_STEP]).astype(int)
    return fitted, ends


def _free_banks(ring, road, *, combine):
    """Redundant vertices on an exactly straight bank are not physical endpoints.

    Preserve the inventory and its indices. Concatenate only forward, nonzero
    segments without a fixed edge, exit endpoint or turn at their meeting point.
    Keep the original edge order on older policies.
    """
    fixed = set(road["fixed_edges"])
    n = len(ring)
    internal = set()
    if combine:
        anchors = {tuple(p) for e in road.get("exits", ()) for p in e.get("endpoints") or ()}
        vectors = np.roll(ring, -1, axis=0).astype(np.int64) - ring
        for i, (x, y) in enumerate(vectors):
            if i in fixed or (i - 1) % n in fixed or tuple(ring[i]) in anchors:
                continue
            dx, dy = vectors[i - 1]
            if dx * y == dy * x and dx * x + dy * y > 0:
                internal.add(i)
    for i, start in enumerate(ring):
        if i in fixed or i in internal:
            continue
        end = (i + 1) % n
        while end in internal:
            end = (end + 1) % n
        yield i, start, ring[end]


def limit_frontage(image, mask, inventory, check=lambda: None, *, strict=False):
    """Only cut from a printed side. Revert the whole pass on topology changes."""
    if mask.shape != image.size[::-1] or mask.dtype != np.uint8:
        raise ValueError("Expected aligned street mask")
    rgb = np.asarray(image if image.mode == "RGB" else image.convert("RGB"))
    paper = _paper(rgb, mask)
    if paper is None:
        return mask, []
    out = mask.copy()
    accepted = []
    ports = list(network.protected_ports(inventory["roads"])) if strict else []
    decks = list(network.decks(inventory["roads"], explicit=True)) if strict else []
    for road in inventory["roads"]:
        check()
        if "elevated" in (road.get("evidence", "") + " " + road.get("continuation", "")).lower():
            continue
        ring = np.int32(road["polygon"])
        sign = np.sign(cv2.contourArea(ring, oriented=True))
        if not sign:
            continue
        for k, (i, a, b) in enumerate(_free_banks(ring, road, combine=strict)):
            if k and k % 64 == 0:
                check()
            cut = _wall(rgb, mask, a, b, sign, road["radius"], paper, strict)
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
            wall, log = cut[2:], {}
            if strict:
                from .stencil import _overlaps

                origin = np.int32([left, top])
                if decks and _overlaps(crop ^ candidate, origin, decks):
                    continue
                reason = network.cut(crop, candidate, ports=ports, origin=origin)
                if reason == "pinch":
                    shorter = _shorter_cut(crop, candidate, wall, origin, ports)
                    if shorter is None:
                        continue
                    log = dict(recovery="shorter_span", envelope=cut.tolist())
                    candidate, wall = shorter
                    removed = cv2.countNonZero(crop ^ candidate)
                elif reason:
                    continue
            crop[:] = candidate
            accepted.append(
                dict(edge=i, label=road["id"], wall=wall.tolist(), removed=removed, **log)
            )
    if not accepted or topology(out) != topology(mask):
        return mask, []
    return out, accepted


def fit_enclosure(image, polygon):
    """Repair letter-shaped notches only when all four straight printed walls agree."""
    poly = np.int32(polygon)
    rect = cv2.minAreaRect(poly)
    width, height = rect[1]
    area = cv2.contourArea(poly)
    if min(width, height) < 30 or area < 0.70 * width * height:
        return polygon
    corners = cv2.boxPoints(rect).astype(float)
    direction = np.roll(corners, -1, axis=0) - corners
    unit = direction / np.linalg.norm(direction, axis=1)[:, None]
    normal = np.column_stack([unit[:, 1], -unit[:, 0]]) * np.sign(
        cv2.contourArea(np.float32(corners), oriented=True)
    )
    x, y, w, h = cv2.boundingRect(poly)
    left, top = max(0, x - 35), max(0, y - 35)
    source = np.asarray(
        image.crop(
            (left, top, min(image.width, x + w + 35), min(image.height, y + h + 35))
        ).convert("L")
    )
    origin = [left, top]
    shift = []
    offset = np.arange(-9, 19)
    for a, d, n in zip(corners, direction, normal, strict=True):
        grid = a + np.linspace(0.05, 0.95, 48)[:, None, None] * d + offset[:, None] * n - origin
        if (grid < 0).any() or (grid >= source.shape[::-1]).any():
            return polygon
        light = cv2.remap(source, np.float32(grid), None, cv2.INTER_LINEAR).astype(np.float32)
        side = np.minimum(light[:, :6].max(1), light[:, -7:].max(1))
        dip = side[:, None] - light[:, 7:-7]
        strength = (dip > 27).mean(0)
        i = np.argmax(strength + np.minimum(dip, 75).mean(0) / 300)
        if strength[i] < 0.70 or min(np.mean(p > 27) for p in np.array_split(dip[:, i], 3)) < 0.50:
            return polygon
        shift.append(n * offset[i + 7])
    moved = np.int32(np.rint(corners + shift + np.roll(shift, 1, axis=0)))
    if not area < cv2.contourArea(moved) <= area * 1.65 or not cv2.isContourConvex(moved):
        return polygon
    return moved.tolist()


def _shoulder(rgb, mask, a, b, sign, radius, paper):
    """Require a pale missing strip up to the FIRST printed wall with color beyond."""
    length = np.linalg.norm(b - a)
    if length < 150:
        return
    u = (b - a) / length
    n = sign * np.array([u[1], -u[0]])
    limit = min(96, length * 0.35)
    along = np.arange(6, length - 6, 5)
    dist = np.arange(-34, limit + 51, 2)
    grid = np.float32(a + along[:, None, None] * u + dist[:, None] * n)
    if (grid < 0).any() or (grid >= mask.shape[::-1]).any():
        return
    road = cv2.remap(mask, grid, None, cv2.INTER_NEAREST) > 0
    # Most of the registered inner side must still be street. A boundary
    # internal to a junction or an island cannot seed an outward expansion.
    present = road[:, 0] & road[:, 9] & ~road[:, -1]
    if present.mean() < 0.72:
        return
    patch = cv2.remap(rgb, grid, None, cv2.INTER_LINEAR)
    lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[:, :, 0]
    painted = (np.linalg.norm(lab[:, :, 1:] - paper[1:], axis=2) > 9) & (L > 80)
    shoulders = cv2.dilate(L, np.ones((1, 5), np.uint8))
    stroke = (L < paper[0] - 32) & (
        L + 19 < np.minimum(np.roll(shoulders, 5, 1), np.roll(shoulders, -5, 1))
    )
    stroke &= (dist >= -12) & (dist <= limit)
    hit = stroke.argmax(1)
    d = dist[hit]
    # A nearer bank beats a brighter or more regular one farther away.
    ok = present & stroke.any(1) & (d >= max(12, radius))
    q = np.arange(len(hit))
    after = painted[q[:, None], hit[:, None] + np.arange(5, 17)]
    ok &= (after.mean(1) >= 0.62) & ~road[q, hit + 4]
    gap = (dist[None, :] >= -6) & (dist[None, :] < d[:, None] - 5)
    ok &= (gap & painted).sum(1) <= 0.08 * gap.sum(1)
    if ok.mean() < 0.64:
        return
    slope, intercept = np.polyfit(along[ok], d[ok], 1)
    near = ok & (abs(d - (intercept + slope * along)) < 7)
    if (
        abs(slope) > 0.20
        or near.mean() < 0.60
        or min(s.mean() for s in np.array_split(near, 4)) < 0.39
    ):
        return
    # Do not interpolate across a doorway or an unverified strip in a long face.
    if np.max(np.diff(along[near])) > min(60, 0.15 * length):
        return
    slope, intercept = np.polyfit(along[near], d[near], 1)
    lo, hi = along[near][[0, -1]]
    first, last = intercept + slope * lo - 2, intercept + slope * hi - 2
    if min(first, last) < 8 or max(first, last) > limit:
        return
    # A real obstruction at any substantial part of the fitted strip vetoes it.
    band = (dist[None, :] >= 6) & (dist[None, :] < intercept + slope * along[:, None] - 5)
    support = (along >= lo) & (along <= hi)
    if (
        not (band & support[:, None]).any()
        or painted[band & support[:, None]].mean() > 0.035
        or ((stroke & band).any(1) & support).sum() > 0.08 * support.sum()
    ):
        return
    p, r = a + lo * u, a + hi * u
    return np.int32(np.rint([p - 15 * n, r - 15 * n, r + last * n, p + first * n]))


def shoulders(image, mask, roads, check=lambda: None):
    """Recover supported width without lengthening streets, inferring exits or crossing a junction."""
    rgb = np.asarray(image if image.mode == "RGB" else image.convert("RGB"))
    paper = _paper(rgb, mask)
    if paper is None:
        return
    for r in roads:
        check()
        ring = np.int32(r["polygon"])
        sign = np.sign(cv2.contourArea(ring, oriented=True))
        fixed = set(r.get("fixed_edges", ()))
        width = {e["index"] for e in r.get("inferred_edges", ()) if e["via"] == "width"}
        if not sign:
            continue
        for i, a in enumerate(ring):
            if i in fixed - width:
                continue
            if i and i % 64 == 0:
                check()
            region = _shoulder(
                rgb, mask, a, ring[(i + 1) % len(ring)], sign, r.get("radius", 0), paper
            )
            if region is not None:
                yield region.tolist()


def _ink_samples(rgb, points, n):
    """Return two-sided stroke evidence and the darkest native sample."""
    scan = np.float32(points[:, None] + np.arange(-12, 13)[:, None] * n)
    stripe = cv2.remap(rgb, scan, None, cv2.INTER_LINEAR)
    gray = cv2.cvtColor(stripe, cv2.COLOR_RGB2GRAY).astype(np.float32)
    margin = np.minimum(gray[:, :5].max(1), gray[:, -5:].max(1))
    mark = gray[:, 8:-8].min(1)
    return mark + 36 < margin, mark


def _solid_spans(rgb, mask, a, b, sign, radius, paper):
    """Measure each local stroke between an occupied frontage and unpainted street.

    The longitudinal samples locate a wall. A second test at native resolution
    proves the ink continues between samples. Never bridge a blank stretch.
    """
    length = np.linalg.norm(b - a)
    if length < 120:
        return
    u = (b - a) / length
    n = np.array([-u[1], u[0]]) * sign
    pad = max(18, radius + 6)
    depth = min(192, length / 2)
    station = np.arange(6, length - 5, BANK_STEP)
    offset = np.arange(-pad, depth + 68, 2)
    grid = np.float32(a + station[:, None, None] * u + offset[:, None] * n)
    road = cv2.remap(mask, grid, None, cv2.INTER_NEAREST) != 0
    exposed = ~road[:, 0] & road[:, pad]
    if exposed.sum() * BANK_STEP < 96:
        return
    patch = cv2.remap(rgb, grid, None, cv2.INTER_LINEAR)
    lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).astype(np.float32)
    light = lab[:, :, 0]
    # Robust to the paper cast and to a small drift in colouring along one block.
    color = cv2.blur(lab[:, :, 1:], (5, 3))
    tint = np.linalg.norm(color - paper[1:].astype(np.float32), axis=2)
    side = cv2.dilate(light, np.ones((1, 5), np.uint8))
    dark = np.minimum(np.roll(side, 5, 1), np.roll(side, -5, 1)) - light
    target = (offset >= pad) & (offset <= depth) & (dark >= 32)
    target &= (light < paper[0] - 44) & exposed[:, None]
    # The near side must have a pigmented body. The far side must open onto
    # clear street paper, including a second independent sample further in.
    exterior = np.roll(tint, 7, 1)
    interior = np.maximum(np.roll(tint, -8, 1), np.roll(tint, -17, 1))
    target &= (exterior >= 7) & (interior <= 5) & (exterior >= interior + 5)
    painted = ((tint >= 6) & (offset >= 0) & (light > 70)).cumsum(axis=1)
    target &= painted >= 0.6 * (offset / 2)
    target &= ((~road) & (offset >= pad)).cumsum(axis=1) == 0
    target &= np.roll(road, -28, 1)
    valid = target.any(axis=1)
    if valid.sum() * BANK_STEP < 96:
        return
    hits = offset[np.where(target, dark, -1).argmax(axis=1)]
    # Fit each contiguous reach separately. Do not extrapolate through a corner.
    ids = np.flatnonzero(valid)
    breaks = (np.diff(ids) > 5) | (np.abs(np.diff(hits[ids])) > 14)
    spans = np.split(ids, np.flatnonzero(breaks) + 1)
    for run in sorted(spans, key=len, reverse=True):
        if len(run) * BANK_STEP < 96:
            break
        t = station[run]
        d = hits[run]
        slope, base = np.polyfit(t, d, 1)
        near = abs(d - slope * t - base) <= 5
        if near.sum() * BANK_STEP < 96:
            continue
        t, d = t[near], d[near]
        if len(t) < 0.70 * (t[-1] - t[0]) / BANK_STEP or np.diff(t).max() > 20:
            continue
        slope, base = np.polyfit(t, d, 1)
        if abs(slope) > 0.23 or min(slope * t + base) < pad - 2:
            continue
        s = np.arange(t[0], t[-1] + 1)
        points = a + s[:, None] * u + (slope * s + base)[:, None] * n
        ink, _ = _ink_samples(rgb, points, n)
        observed = np.flatnonzero(ink)
        if len(observed) < 0.94 * len(points) or np.diff(observed).max() > 4:
            continue
        # Retreat to supported endpoints and retain the stroke as a separate
        # boundary. Only test pixels already belonging to this street.
        bounds = observed[[0, -1]]
        outer = a + s[bounds, None] * u - pad * n
        ring = np.int32(np.rint(np.vstack([outer, points[bounds[::-1]]])))
        yield ring.tolist(), len(observed)


def verify_frontages(image, mask, inventory, locked, check=lambda: None):
    """Last, conservative trim. Preserve voting decisions, crossings and exits."""
    from .stencil import PolygonEdit, _commit

    rgb = np.asarray(image if image.mode == "RGB" else image.convert("RGB"))
    paper = _paper(rgb, mask)
    if paper is None:
        return mask, []
    roads = inventory["roads"]
    ports = list(network.protected_ports(roads))
    options = []
    for j, road in enumerate(roads):
        check()
        if next(network.decks([road]), None) is not None:
            continue
        ring = np.int32(road["polygon"])
        sign = np.sign(cv2.contourArea(ring, oriented=True))
        if not sign:
            continue
        for k, (i, a, b) in enumerate(_free_banks(ring, road, combine=True)):
            if k and k % 64 == 0:
                check()
            for polygon, strength in _solid_spans(rgb, mask, a, b, sign, road["radius"], paper):
                options.append((strength, j, i, polygon))
    if not options:
        return mask, []
    out = mask.copy()
    area = cv2.countNonZero(mask)
    remaining = area * 0.03
    edits = []
    for strength, j, i, polygon in sorted(options, key=lambda v: -v[0])[:16]:
        check()
        protected = list(locked) + [r["polygon"] for k, r in enumerate(roads) if k != j]
        edit = PolygonEdit("remove", "solid_wall", polygon)
        outcome, pixels = _commit(
            out, edit, (), protected, min(remaining, area * 0.015), baseline=mask, ports=ports
        )
        if outcome == "deck":
            outcome = "protected"
        if outcome == "applied":
            remaining -= pixels
        edits.append(
            dict(
                label=roads[j]["id"],
                edge=i,
                polygon=polygon,
                ink_samples=strength,
                pixels=pixels,
                outcome=outcome,
            )
        )
    if topology(out) != topology(mask):
        for e in edits:
            if e["outcome"] == "applied":
                e.update(outcome="topology", pixels=0)
        return mask, edits
    return out, edits
