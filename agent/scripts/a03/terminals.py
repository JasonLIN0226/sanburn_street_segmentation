"""Check proposed street endings against paired stroke tips and adjacent unmarked paper."""

from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

from streetops.contracts import Issue, Plan
from streetops.render import padded_box

from .alignment import _simple_change
from .margins import _clear


def _end(gray, start, tip, radius):
    """Last coherent stroke on a bounded approach, followed only by blank paper."""
    delta = tip - start
    length = np.linalg.norm(delta)
    if not 160 <= length <= 3200:
        return None
    perp = np.array([-delta[1], delta[0]]) / length
    distances = np.linspace(0, length, 1 + int(length))
    centers = start + (distances / length)[:, None] * delta
    offsets = np.arange(-radius, radius + 1)
    xy = np.rint(centers[:, None] + offsets[None, :, None] * perp).astype(int)
    if np.any(xy < 0) or np.any(xy >= np.array(gray.shape[::-1])):
        return None
    # Check the next few radii as well. A stroke returning past the proposed
    # cap can be the far anchor of a crossing. Do not shorten that segment.
    look = np.arange(1, 1 + max(75, 3 * radius))
    beyond = tip + look[:, None] * (delta / length)
    ahead = np.rint(beyond[:, None] + offsets[None, :, None] * perp).astype(int)
    if np.any(ahead < 0) or np.any(ahead >= np.array(gray.shape[::-1])):
        return None
    values = gray[xy[..., 1], xy[..., 0]]
    dark = values < 135
    hits = dark.sum(axis=1) >= 2
    # Require a solid final reach. Ignore isolated flecks on old paper.
    sustained = np.flatnonzero(np.convolve(hits.astype(int), np.ones(48, int), "valid") >= 46)
    if not len(sustained):
        return None
    pos = int(sustained[-1] + 47)
    while not hits[pos]:
        pos -= 1
    if len(hits) - pos < max(48, 3 * radius) or pos < 90:
        return None
    if hits[pos - 89 : pos + 1].mean() < 0.92 or hits[pos + 1 :].mean() > 0.02:
        return None
    tail = np.vstack((values[pos + 6 :], gray[ahead[..., 1], ahead[..., 0]]))
    # Faded paper can be darker than a faint line on a white scan.
    threshold = np.clip(np.median(tail, axis=1) - 30, 135, 175)
    returns = tail.min(axis=1) < threshold
    if np.any(np.convolve(returns.astype(int), np.ones(8, int), "valid") >= 4):
        return None
    edges = dark[pos - 8 : pos + 1]
    # Avoid choosing between multiple endpoints. Estimate the local stroke centre.
    runs = np.count_nonzero(np.diff(np.pad(edges, ((0, 0), (1, 1))), axis=1), axis=1)
    if np.count_nonzero(runs == 2) < 7:
        return None
    shift = float(np.median(np.nonzero(edges)[1]) - radius)
    if abs(shift) > radius - 2:
        return None
    return np.rint(centers[pos] + shift * perp).astype(np.int32)


def _measure(gray, road, i, shared, others):
    pts = np.array(road.polygon, np.int32)
    n = len(pts)
    if n < 4 or (i - 1) % n in road.fixed_edges or (i + 1) % n in road.fixed_edges:
        return None
    ids = np.arange(i - 1, i + 3) % n
    a, b, c, d = pts[ids]
    protected = {tuple(pt) for e in road.exits for pt in (e.endpoints or [])}
    if any(tuple(pt) in protected or tuple(pt) in shared for pt in (b, c)):
        return None
    width = np.linalg.norm(c - b)
    if width < 36 or width > 1500:
        return None
    legs = np.float64([b - a, c - d])
    lengths = np.linalg.norm(legs, axis=1)
    direction = legs / lengths[:, None]
    if direction[0] @ direction[1] < 0.985 or abs(direction[0] @ (c - b)) > 0.38 * width:
        return None
    radius = int(min(30, 0.2 * width, max(10, 3 * road.radius)))
    u, v = _end(gray, a, b, radius), _end(gray, d, c, radius)
    if u is None or v is None:
        return None
    removed = np.linalg.norm([b - u, c - v], axis=1)
    if min(removed) < 0.24 * width or abs(removed[0] - removed[1]) > 0.32 * width:
        return None
    if not 0.86 * width <= np.linalg.norm(v - u) <= 1.14 * width:
        return None
    quad = np.int32([u, b, c, v])
    if not cv2.isContourConvex(quad) or not _clear(gray, quad, others, inspect_cap=True):
        return None
    new = pts.copy()
    new[ids[1:3]] = [u, v]
    if not _simple_change(pts, new, ids[:3]) or cv2.contourArea(new) >= cv2.contourArea(pts):
        return None
    return new, quad


def _free_tip(gray, start, tip, reach):
    """Require a real incoming stroke, then unprinted paper past this exact tip."""
    vec = tip - start
    length = np.linalg.norm(vec)
    if length < 32:
        return False
    axis = vec / length
    norm = np.array([-axis[1], axis[0]])
    t = np.arange(-min(80, int(length)), reach + 1)
    grid = tip + t[:, None] * axis
    xy = np.rint(grid[:, None, :] + np.arange(-6, 7)[None, :, None] * norm).astype(int)
    if np.any(xy < 0) or np.any(xy >= np.array(gray.shape[::-1])):
        return False
    strip = gray[xy[:, :, 1], xy[:, :, 0]]
    near = strip.min(axis=1)
    if (near[t < 0] < 145).mean() < 0.84 or (near[(t >= -8) & (t <= 0)] < 148).sum() < 3:
        return False
    # Both the path and the area beyond it must be empty, including faint strokes.
    past = strip[t > 7]
    threshold = np.clip(np.median(past, axis=1) - 30, 135, 175)
    mark = past < threshold[:, None]
    if not mark.any():
        return True
    # Permit one compact paper speck, never a line, dashes or a second fragment.
    rows, cols = np.nonzero(mark)
    return bool(np.ptp(rows) < 7 and np.ptp(cols) < 7 and len(rows) <= 30)


def _unprinted_corner(gray, road, i, shared, others):
    n = len(road.polygon)
    fixed = set(road.fixed_edges)
    if n < 5 or (i + 1) % n not in fixed or {(i - 1) % n, (i + 2) % n} & fixed:
        return None
    pts = np.int32(road.polygon)
    a, b, c, d, e = pts[np.arange(i - 1, i + 4) % n]
    if any(tuple(p) in shared for p in (b, c, d)):
        return None
    protected = {tuple(pt) for ex in road.exits for pt in (ex.endpoints or [])}
    if any(tuple(p) in protected for p in (b, c, d)):
        return None
    # Look in both directions. b-c is an extension of the first bank.
    u, v = b - a, d - e
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    if u @ v < 0.97:
        return None
    if (c - d) @ v > (c - b) @ u:
        a, b, d, e = e, d, b, a
        u, v = v, u
    extension, cap = np.linalg.norm(c - b), np.linalg.norm(c - d)
    if not 25 <= cap <= 750 or not max(22, road.radius * 2) <= extension <= min(1.8 * cap, 500):
        return None
    if (c - b) @ u < 0.975 * extension or abs((c - d) @ v) > 0.36 * cap:
        return None
    if not _free_tip(gray, a, b, int(extension) + 35) or not _free_tip(gray, e, d, 55):
        return None
    # Reject clipping into a barrier, another polygon or an occupied junction.
    if not _clear(gray, np.int32([b, c, c, d]), others, inspect_cap=True):
        return None
    idx = (i + 1) % n
    keep = [j for j in range(n) if j != idx]
    new = pts[keep]
    area = cv2.contourArea(pts)
    if not 0.77 * area <= cv2.contourArea(new) < area:
        return None
    if not _simple_change(pts, new, [(idx - 1) % len(new)]):
        return None
    return new, [j for j, orig in enumerate(keep) if orig in fixed], np.int32([b, c, d])


def verify_terminals(image, plan: Plan, check=lambda: None):
    """Change only paired, unshared, non-exit tips of validated street polygons."""
    repeats = Counter(tuple(p) for r in [*plan.roads, *plan.exclusions] for p in r.polygon)
    shared = {pt for pt, n in repeats.items() if n > 1}
    used = {i.id for i in [*plan.unresolved, *plan.dismissed]}
    gray = None
    count = 0
    out = plan.model_copy(deep=True)
    for road in out.roads:
        check()
        if len(out.unresolved) + len(out.dismissed) >= 200:
            break
        if not road.fixed_edges or not 4 <= road.radius <= 16:
            continue
        if gray is None:
            gray = np.asarray(image.convert("L"))
        others = [r for r in out.roads if r.id != road.id] + out.exclusions
        tagged = road.inferences()
        for i in road.fixed_edges:
            # A planned turn or width-supported missing side is not a free cap.
            # The start of the other fixed edge can precede it in ring order.
            if i in tagged or (i + 1) % len(road.polygon) in tagged:
                continue
            found = _measure(gray, road, i, shared, others)
            if found is not None:
                points, region = found
                first, last = region[[0, 3]].tolist()
                prefix = "paired-end"
                message = (
                    f"Verify printed tips of {road.id}. Both strokes stop before the proposed cap. "
                    f"Source tips {[first, last]}, original cap {region[1:3].tolist()}. Inspect the unpainted area."
                )
            else:
                corner = _unprinted_corner(gray, road, i, shared, others)
                if corner is None:
                    continue
                points, road.fixed_edges, region = corner
                first, extra, last = region.tolist()
                prefix = "staggered"
                message = (
                    f"Review {road.id}. The two printed banks end at {first} and {last}. "
                    f"Held the proposed corner at {extra} over blank paper. "
                    "The fixed closing segment is not a printed street bank."
                )
            shared.update((tuple(first), tuple(last)))
            road.polygon = points.tolist()
            ident = next(f"{prefix}-{j}" for j in range(201) if f"{prefix}-{j}" not in used)
            used.add(ident)
            out.unresolved.append(
                Issue(id=ident, evidence=message, box=padded_box(region.tolist(), image.size, 50))
            )
            count += 1
            break
    return (out, count) if count else (plan, 0)
