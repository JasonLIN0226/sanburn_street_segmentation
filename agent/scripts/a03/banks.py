"""Recover a continuous printed bank that strays outside the local snap band.

Never search for a continuation into empty paper. Endpoints, shared junctions,
exits, inferred spans and sharp turns are anchors. On ambiguous ink keep the
validated proposal. All distances refer to the unscaled source.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from streetops.contracts import Issue, Plan, check_plan
from streetops.render import padded_box, path

from .alignment import _simple_change


@dataclass
class Stroke:
    points: np.ndarray
    before: float
    after: float
    shift: int
    paired: bool = False


def _banks(road, shared):
    """Split the cyclic ring at every fixed edge, shared corner and sharp turn."""
    points = np.asarray(road.polygon, dtype=float)
    n = len(points)
    fixed = set(road.fixed_edges)
    exits = {tuple(p) for e in road.exits for p in (e.endpoints or [])}
    legs = np.roll(points, -1, axis=0) - points
    direction = legs / np.linalg.norm(legs, axis=1)[:, None]
    bends = np.sum(direction * np.roll(direction, 1, axis=0), axis=1) < 0.83
    breaks = [
        i
        for i, pt in enumerate(road.polygon)
        if i in fixed
        or (i - 1) % n in fixed
        or bends[i]
        or tuple(pt) in shared
        or tuple(pt) in exits
    ]
    if len(breaks) < 2:
        return
    for i, j in zip(breaks, breaks[1:] + [breaks[0] + n], strict=True):
        if i not in fixed and j - i <= 48:
            yield np.arange(i, j + 1) % n


def _longest(yes):
    edges = np.flatnonzero(np.diff(np.r_[False, yes, False]))
    return int((edges[1::2] - edges[::2]).max(initial=0))


def _distinct_bank(primary, secondary, shift, alternative, far, radius):
    """Do not confuse paired pen strokes with two equally plausible street banks."""
    # When there really are two alternatives, prefer neither by default.
    # A thin parallel echo farther from the proposal must be substantially
    # less continuous and lighter than the near stroke to override this veto.
    same_side = np.sign(shift[far]) == np.sign(alternative[far])
    spacing = np.abs(alternative[far]) - np.abs(shift[far])
    close = same_side & (spacing >= 10) & (spacing <= 2 * radius)
    continuous = (primary[far] < 145).mean() >= 0.98
    weaker = (secondary[far] < 145).mean() < 0.94
    return bool(
        continuous
        and weaker
        and close.mean() >= 0.85
        and secondary[far].mean() - primary[far].mean() >= 10
    )


def _follow(gray, seed, radius, band):
    """Trace only between supported anchors in a monotone cross-section frame."""
    chord = seed[-1].astype(float) - seed[0]
    length = np.linalg.norm(chord)
    if not 180 <= length <= 3200 or band < 2 * radius:
        return None
    along = chord / length
    normal = np.array([-along[1], along[0]])
    xy = seed - seed[0]
    t = xy @ along
    if np.any(np.diff(t) < 0.60 * np.linalg.norm(np.diff(seed, axis=0), axis=1)):
        return None
    u = np.linspace(0, length, int(length) + 1)
    center = seed[0] + u[:, None] * along + np.interp(u, t, xy @ normal)[:, None] * normal
    offsets = np.arange(-band, band + 1)
    samples = np.rint(center[:, None, :] + offsets[None, :, None] * normal).astype(np.int32)
    x, y = samples[..., 0], samples[..., 1]
    h, w = gray.shape
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    ink = np.full(inside.shape, 255, np.uint8)
    ink[inside] = gray[y[inside], x[inside]]
    narrow = np.abs(offsets) <= radius
    old = ink[:, narrow].min(axis=1) < 145
    if old.mean() > 0.87 or _longest(~old) < 24 or min(old[:24].mean(), old[-24:].mean()) < 0.8:
        return None
    # A saturated black stroke scores the same as any other strong stroke.
    # Limit the endpoints to the narrow original band. Only the interior can move.
    cost = np.clip((ink.astype(float) - 65) / 120, 0, 1) + 0.0015 * np.abs(offsets)
    cost[0, ~narrow] = cost[-1, ~narrow] = np.inf
    row = np.arange(len(u))
    selected = path(cost)
    printed = ink[row, selected] < 145
    if printed.mean() < 0.96 or _longest(~printed) > 6:
        return None
    delta = offsets[selected]
    if max(abs(delta)) >= band - 1 or _longest(abs(delta) > radius) < 36:
        return None
    # Veto a competing stroke unless it is a weaker echo of the same bank.
    far = abs(delta) > radius + 4
    if not far.any():
        return None
    second = cost.copy()
    second[far[:, None] & (np.abs(offsets[None, :] - delta[:, None]) < 10)] += 1
    other = path(second)
    strong_alternative = (
        np.mean((ink[row, other][far] < 145) & (np.abs(other - selected)[far] >= 10)) > 0.8
    )
    if strong_alternative and not _distinct_bank(
        ink[row, selected], ink[row, other], delta, offsets[other], far, radius
    ):
        return None
    track = samples[row, selected].copy()
    track[0], track[-1] = seed[0], seed[-1]
    # Only commit a small number of geometrically meaningful bends. Snap
    # handles the remaining sub-radius offsets against the original scan.
    fitted = cv2.approxPolyDP(track, min(4.0, radius * 0.6), False).reshape(-1, 2)
    if len(fitted) < 2 or len(fitted) > 64 or not np.array_equal(fitted[[0, -1]], seed[[0, -1]]):
        return None
    return Stroke(
        fitted,
        float(old.mean()),
        float(printed.mean()),
        int(abs(delta).max()),
        bool(strong_alternative),
    )


def _splice(road, ids, stroke):
    """Replace exactly one run, carrying every remaining directed edge marker with it."""
    points = np.int32(road.polygon)
    n = len(points)
    keep = np.arange(ids[-1], ids[-1] + n - len(ids) + 1) % n
    start = stroke.points[:-1]
    new = np.concatenate([start, points[keep]])
    if len(new) < 3 or len(new) > 384 or len(set(map(tuple, new))) != len(new):
        return None
    if not _simple_change(points, new, np.arange(len(start))):
        return None
    if abs(cv2.contourArea(new) - cv2.contourArea(points)) > 0.15 * cv2.contourArea(points):
        return None
    candidate = road.model_copy(deep=True)
    candidate.polygon = new.tolist()
    candidate.fixed_edges = [
        i + len(start) for i, key in enumerate(keep) if key in road.fixed_edges
    ]
    return candidate


def trace_banks(image, plan: Plan, notes, check=lambda: None):
    """Work on a copy, never change an exclusion or accept an invalid inventory."""
    out = plan.model_copy(deep=True)
    gray = None
    repeated = Counter(tuple(p) for r in [*out.roads, *out.exclusions] for p in r.polygon)
    shared = {point for point, m in repeated.items() if m > 1}
    used = {i.id for i in [*out.unresolved, *out.dismissed]}
    changes = 0
    budget = 16_000_000
    for index, road in enumerate(out.roads):
        check()
        if not 4 <= road.radius <= 16 or len(out.unresolved) + len(out.dismissed) >= 200:
            continue
        points = np.int32(road.polygon)
        width = 2 * cv2.contourArea(points) / max(cv2.arcLength(points, True), 1)
        for ids in _banks(road, shared):
            length = np.linalg.norm(points[ids[0]] - points[ids[-1]])
            band = min(96, int(width * 0.35), int(length * 0.24), road.radius * 10)
            if not 180 <= length <= 3200 or band < 2 * road.radius:
                continue
            size = (int(length) + 1) * (2 * band + 1)
            if size > budget:
                continue
            budget -= size
            if gray is None:
                gray = np.asarray(image.convert("L"))
            stroke = _follow(gray, points[ids], road.radius, band)
            if stroke is None:
                continue
            candidate = _splice(road, ids, stroke)
            if candidate is None:
                continue
            out.roads[index] = candidate
            loc = padded_box(np.vstack([points[ids], stroke.points]).tolist(), image.size, 30)
            prefix = "paired-stroke" if stroke.paired else "stroke"
            key = next(f"{prefix}-{k}" for k in range(201) if f"{prefix}-{k}" not in used)
            qualifier = " Lighter parallel line nearby." if stroke.paired else ""
            message = (
                f"Review {road.id}. Followed continuous ink between {points[ids[0]].tolist()} and {points[ids[-1]].tolist()}. "
                f"Maximum shift {stroke.shift} px. Local ink support {stroke.before:.2f} to {stroke.after:.2f}. Check the original bank.{qualifier}"
            )
            out.unresolved.append(Issue(id=key, evidence=message, box=loc))
            used.add(key)
            changes += 1
            break
    if changes:
        try:
            check_plan(out, notes, image.size)
        except ValueError:
            return plan, 0
    return (out, changes) if changes else (plan, 0)
