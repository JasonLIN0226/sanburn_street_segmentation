"""Inspect isolated runs of unsupported vertices against the printed source."""

from __future__ import annotations

from collections import Counter
from itertools import chain

import cv2
import numpy as np

from . import contracts
from .contracts import Issue, Observation, Plan, native_pairs
from .junctions import ink_support
from .render import padded_box


def _unsupported(gray, road):
    """Only inspect short runs bracketing an inferred cap. Indices can wrap at zero."""
    pts = np.asarray(road.polygon, np.int32)
    n = len(pts)
    radius = max(5, min(road.radius, 12))
    h, w = gray.shape
    missing = np.array(
        [
            gray[
                max(0, y - radius) : min(h, y + radius + 1),
                max(0, x - radius) : min(w, x + radius + 1),
            ].min()
            >= 130
            for x, y in pts
        ]
    )
    for first in np.flatnonzero(missing & ~np.roll(missing, 1)):
        k = 1
        while k < n and missing[(first + k) % n]:
            k += 1
        if not 3 <= k <= 6 or k + 2 > n:
            continue
        ids = (np.arange(k + 2) + first - 1) % n
        printed = np.array([i not in road.fixed_edges for i in ids[:-1]])
        if not (printed[0] and printed[-1] and np.sum(printed) >= 3 and np.sum(~printed) == 1):
            continue
        if any((pts[t].tolist() in (e.endpoints or [])) for e in road.exits for t in ids[1:-1]):
            continue
        yield ids, printed


def _paired(road):
    """A pair of tips can be on decorative ink. Check the full strokes instead."""
    pts = np.int32(road.polygon)
    n = len(pts)
    if n < 4:
        return
    fixed = set(road.fixed_edges)
    for i in sorted(fixed):
        ids = (np.arange(4) + i - 1) % n
        if ids[0] in fixed and ids[2] in fixed:
            continue
        if any(road.polygon[t] in (e.endpoints or []) for e in road.exits for t in ids[1:-1]):
            continue
        a, u, v, b = pts[ids]
        directions = np.array([u - a, v - b], np.float64)
        lengths = np.linalg.norm(directions, axis=1)
        if min(lengths) < 100 or np.linalg.norm(v - u) < 32:
            continue
        directions /= lengths[:, None]
        if directions[0] @ directions[1] < np.cos(np.deg2rad(5)):
            continue
        # One side may have been marked inferred. Both still have to fit
        # measured ink up to their proposed endpoints to qualify.
        yield ids, np.array([True, False, True])


def _printed_ends(gray, points, delta):
    """Require a perpendicular cap at two coincident ends, with blank paper beyond."""
    a, u, v, b = points.astype(np.float64)
    width = np.linalg.norm(v - u)
    legs = np.array([u - a, v - b])
    sizes = np.linalg.norm(legs, axis=1)
    if min(sizes) < max(width, np.linalg.norm(delta), 100):
        return False
    unit = legs / sizes[:, None]
    if unit[0] @ unit[1] < np.cos(np.deg2rad(3)) or max(abs(unit @ ((v - u) / width))) > 0.10:
        return False
    for base, tip, direction in zip((a, b), (u, v), unit, strict=True):
        beyond = tip + direction * 80
        if np.any(beyond < 0) or np.any(beyond >= gray.shape[::-1]):
            return False
        if ink_support(gray, base, tip, 5, 145) < 0.9:
            return False
        if ink_support(gray, tip - direction * 64, tip, 5, 145) < 0.9:
            return False
        if ink_support(gray, tip + direction * 6, beyond, 5, 145) > 0.10:
            return False
    return True


def _match(gray, pts, printed):
    """Test a rigid single-axis error. Keep the two surrounding anchors pinned."""
    h, w = gray.shape
    span = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    if min(span[printed]) < 30:
        return
    bound = int(min(768, min(gray.shape) * 0.1, max(span)))
    if bound < 48:
        return
    x0, y0 = np.maximum(pts.min(0) - bound - 16, 0)
    x1, y1 = np.minimum(pts.max(0) + bound + 17, [w, h])
    if (x1 - x0) * (y1 - y0) > 10000000:
        return
    lum = gray[y0:y1, x0:x1]
    dist = cv2.distanceTransform(np.uint8(lum >= 125), cv2.DIST_L2, 3)
    t = np.linspace(0.03, 0.97, 64, dtype=np.float32)[None, :, None]
    base = (pts[:-1, None, :] * (1 - t) + pts[1:, None, :] * t)[printed] - [x0, y0]
    gain = np.ones((len(pts) - 1, 64, 1), dtype=np.float32)
    gain[0] = t[0]
    gain[-1] = 1 - t[0]

    # Translate the middle edges as a unit. On the two end edges, ramp
    # displacement from zero at the anchors to the full offset at the tips.
    def support(deltas):
        query = np.rint(base + gain[printed] * deltas[:, None, None, :]).astype(np.int32)
        xx = query[:, :, :, 0]
        yy = query[:, :, :, 1]
        ok = (xx >= 0) & (xx < x1 - x0) & (yy >= 0) & (yy < y1 - y0)
        distances = dist[np.clip(yy, 0, y1 - y0 - 1), np.clip(xx, 0, x1 - x0 - 1)]
        scores = np.maximum(0, 1 - distances / 10) * ok
        per_edge = scores.mean(axis=-1)
        # A lone high-scoring stroke cannot carry the other banks.
        return (per_edge.mean(axis=1) + per_edge.min(axis=1)) * 0.5, per_edge

    steps = np.arange(-bound, bound + 1, 2, dtype=np.int32)
    offsets = np.vstack(
        (np.column_stack([steps, steps * 0]), np.column_stack([steps * 0, steps]), [[0, 0]])
    )
    scores, per = support(offsets)
    if max(per[-1]) > 0.3:
        return
    best = int(scores.argmax())
    if scores[best] < 0.8:
        return
    tied = offsets[scores >= scores[best] - 0.001]
    # Use the centre of a thick line. Separate equal peaks are ambiguous.
    delta = np.rint(np.median(tied, axis=0)).astype(int)
    if max(abs(delta)) < 32 or all(delta) or np.max(np.abs(tied - delta)) > 16:
        return
    separated = np.max(np.abs(offsets - delta), axis=1) > 32
    other = scores[separated].max(initial=0)
    fine = delta + np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
    fine = fine[(fine == 0).any(axis=1)]
    fscore, fper = support(fine)
    b = fscore.argmax()
    return fine[b], fscore[b], fper[b].min(), other, max(per[-1])


def _simple_change(old, new, changed):
    """Reject orientation flips and contacts with non-neighbouring edges."""
    if cv2.contourArea(old, oriented=True) * cv2.contourArea(new, oriented=True) <= 0:
        return False
    a = new.astype(np.int64)
    b = np.roll(a, -1, axis=0)

    def side(u, v, t):
        delta = v - u
        rel = t - u
        return np.sign(delta[..., 0] * rel[..., 1] - delta[..., 1] * rel[..., 0])

    for i in changed:
        u, v = a[i], b[i]
        overlaps = np.all(
            (np.minimum(a, b) <= np.maximum(u, v)) & (np.maximum(a, b) >= np.minimum(u, v)), axis=1
        )
        overlaps[(i + np.arange(-1, 2)) % len(new)] = False
        if np.any(
            overlaps & (side(u, v, a) * side(u, v, b) <= 0) & (side(a, b, u) * side(a, b, v) <= 0)
        ):
            return False
    return True


def _only_blank_change(gray, old, new, *, paired=False):
    """Require a substantial reduction in empty paper with negligible growth."""
    both = np.vstack((old, new))
    if np.any(both < 0) or np.any(both >= np.array(gray.shape[::-1])):
        return False
    x, y, w, h = cv2.boundingRect(both)
    if w * h > 10_000_000:
        return False

    def fill(poly):
        plane = np.zeros((h, w), np.uint8)
        cv2.fillPoly(plane, [poly - np.int32([x, y])], 1)
        return plane > 0

    before = fill(old)
    after = fill(new)
    removed = before & ~after
    n = int(removed.sum())
    added = after & ~before
    if n < 100 or added.sum() > (0.5 if paired else 0.01) * n:
        return False
    patch = gray[y : y + h, x : x + w]
    if paired:
        # An oblique shift can replace a triangular sliver on the other
        # bank. Both sides must be sparse and the net change a reduction.
        return bool(
            np.mean(patch[removed] < 125) < 0.1
            and (not added.any() or np.mean(patch[added] < 125) < 0.1)
        )
    return bool(np.mean(patch[removed] < 125) < 0.03)


def align_tips(image, plan: Plan, notes: list[Observation]) -> tuple[Plan, int]:
    """Propose one source-backed shift per road. Preserve notes for human review."""
    windows = {t["id"]: t["box"] for t in contracts.tiles(*image.size)}
    aliases = {a.draft_id: a.road_id for a in plan.aliases}
    records = {}
    for note in notes:
        pairs = native_pairs(note.observation + " " + note.edge, windows[note.tile_id])
        if len(pairs) >= 2:
            for rid in note.roads:
                records.setdefault(aliases.get(rid, rid), []).append(pairs)
    if not records:
        return plan, 0
    # Junctions shared with another polygon must not be moved unilaterally.
    frequency = Counter(tuple(p) for r in [*plan.roads, *plan.exclusions] for p in r.polygon)
    out = plan.model_copy(deep=True)
    gray = np.asarray(image.convert("L"))
    used = {i.id for i in [*out.unresolved, *out.dismissed]}
    hits = 0
    attempts = 0
    for road in out.roads:
        if len(out.unresolved) + len(out.dismissed) >= 200:
            break
        if road.id not in records:
            continue
        pts = np.array(road.polygon, np.int32)
        contextual = road.inferences()
        for ids, flags in chain(_unsupported(gray, road), _paired(road)):
            if any(i in contextual for i in ids[:-1]):
                continue
            movable = ids[1:-1]
            tips = set(map(tuple, pts[movable]))
            if any(frequency[t] > 1 for t in tips) or not any(
                tips <= rec for rec in records[road.id]
            ):
                continue
            if attempts >= 12:
                return out, hits
            attempts += 1
            result = _match(gray, pts[ids], flags)
            if result is None:
                continue
            delta, score, low, other, initial = result
            if score < 0.8 or low < 0.70 or score - other < 0.2:
                continue
            new = pts.copy()
            new[movable] += delta
            if any(frequency[tuple(point)] for point in new[movable]):
                continue
            paired = len(movable) == 2
            if paired and (
                low < 0.90 or score - other < 0.25 or not _printed_ends(gray, new[ids], delta)
            ):
                continue
            if not _simple_change(pts, new, ids[:-1]) or not _only_blank_change(
                gray, pts, new, paired=paired
            ):
                continue
            if any(
                np.linalg.norm(new[u] - new[v]) < 24 for u, v in zip(ids[:-1], ids[1:], strict=True)
            ):
                continue
            old_box = padded_box(np.vstack((pts[movable], new[movable])).tolist(), image.size)
            ident = next(
                f"bank-alignment-{i}" for i in range(201) if f"bank-alignment-{i}" not in used
            )
            used.add(ident)
            evidence = (
                f"Inspect {road.id}. Shifted {len(movable)} connected vertices by {delta.tolist()} native pixels. "
                f"Maximum initial bank support {initial:.2f}. Minimum proposed support {low:.2f}. "
                f"Original tips: {pts[movable].tolist()}. Confirm the bank and terminal cap."
            )
            frequency.update(map(tuple, new[movable]))
            road.polygon = new.tolist()
            out.unresolved.append(Issue(id=ident, evidence=evidence, box=old_box))
            hits += 1
            break
    return out, hits
