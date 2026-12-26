"""Measure paired bank endings in the source even when a model calls a cap observed."""

from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

from .alignment import _simple_change
from .contracts import Issue, Plan
from .margins import _clear
from .render import padded_box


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
        for i in road.fixed_edges:
            found = _measure(gray, road, i, shared, others)
            if found is None:
                continue
            points, quad = found
            shared.update(tuple(pt) for pt in quad[[0, 3]])
            road.polygon = points.tolist()
            ident = next(f"paired-end-{j}" for j in range(201) if f"paired-end-{j}" not in used)
            used.add(ident)
            message = (
                f"Verify printed tips of {road.id}. Both strokes stop before the proposed cap. "
                f"Source tips {quad[[0, 3]].tolist()}, original cap {quad[1:3].tolist()}. Inspect the unpainted area."
            )
            out.unresolved.append(
                Issue(id=ident, evidence=message, box=padded_box(quad.tolist(), image.size, 50))
            )
            count += 1
            break
    return (out, count) if count else (plan, 0)
