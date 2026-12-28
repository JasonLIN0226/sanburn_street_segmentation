"""Bounded edits to a rendered street union, in native pixel coordinates."""

from dataclasses import asdict, dataclass
from itertools import combinations, islice
from typing import Literal

import cv2
import numpy as np
from PIL import Image

from . import topology
from .render import _simple_change


@dataclass(frozen=True)
class PolygonEdit:
    action: Literal["add", "remove"]
    evidence: str
    polygon: list[list[int]]


@dataclass(frozen=True)
class Link(PolygonEdit):
    """A reviewed extension cannot grow beyond its original envelope."""

    mouths: list
    envelope: list


def _window(ring, shape):
    if not 3 <= len(ring) <= 48:
        return
    a = np.asarray(ring)
    if (
        a.dtype.kind not in "iu"
        or a.shape != (len(ring), 2)
        or a.min() < 0
        or np.any(a.max(axis=0) >= shape[::-1])
        or len(np.unique(a, axis=0)) != len(a)
    ):
        return
    poly = np.int32(a)
    x, y, w, h = cv2.boundingRect(poly)
    if w * h > 5_000_000 or not _simple_change(poly, poly, range(len(poly))):
        return
    left, top = max(x - 64, 0), max(y - 64, 0)
    return np.s_[top : min(y + h + 64, shape[0]), left : min(x + w + 64, shape[1])], np.int32(
        [left, top]
    )


def _overlaps(bits, origin, rings):
    plane = np.zeros_like(bits)
    for ring in rings:
        # Separate draws take the union even when two exclusions overlap.
        cv2.fillPoly(plane, [np.int32(ring) - origin], 255)
    return bool(cv2.countNonZero(plane & bits))


def _intact(before, after):
    """Each local foreground component must still have one connected survivor."""
    old, labels = cv2.connectedComponents(before, connectivity=8)
    new, remaining = cv2.connectedComponents(after, connectivity=8)
    if old != new:
        return False
    # Equal counts alone miss a deletion paired with a split.
    keep = np.bincount(labels[remaining > 0], minlength=old)
    return bool(np.all(keep[1:] > 0))


def _envelope(ring, shape, origin):
    """Rasterize at fixed coordinates before slicing.

    OpenCV clips lines to its target before sampling their slope. Rendering a long
    diagonal separately in two crops can otherwise move pixels after review.
    """
    vertices = np.int32(ring)
    x, y, w, h = cv2.boundingRect(vertices)
    if not 0 < w * h <= 5_000_000:
        raise ValueError("Invalid link envelope")
    native = np.zeros((h, w), np.uint8)
    cv2.fillPoly(native, [vertices - np.int32([x, y])], 255)
    plane = np.zeros(shape, np.uint8)
    u, v = np.int32([x, y]) - origin
    a, b = max(0, u), max(0, v)
    c, d = min(shape[1], u + w), min(shape[0], v + h)
    if a < c and b < d:
        plane[b:d, a:c] = native[b - v : d - v, a - u : c - u]
    return plane


def footprint(edit, old, origin):
    """One raster convention for the model preview, dry run and final write."""
    fill = np.zeros(old.shape, np.uint8)
    cv2.fillPoly(fill, [np.int32(edit.polygon) - origin], 255)
    if isinstance(edit, Link):
        if edit.polygon != edit.envelope:
            fill &= _envelope(edit.envelope, old.shape, origin)
    delta = (~old if edit.action == "add" else old) & fill
    if isinstance(edit, Link):
        # Fitted banks often leave one-pixel flecks behind the entrance. Never
        # paint them. Multiple material fragments must fail the topology check.
        n, labels, stats, _ = cv2.connectedComponentsWithStats(delta, connectivity=4)
        if n > 2:
            areas = stats[1:, cv2.CC_STAT_AREA]
            largest = int(np.argmax(areas))
            if areas.sum() - areas[largest] < min(64, areas[largest] * 0.01):
                delta[labels != largest + 1] = 0
    return delta


def _commit(
    mask,
    edit,
    exclusions,
    decks,
    limit,
    *,
    baseline=None,
    ports=(),
    write=True,
    frontage=False,
    seed=None,
):
    area = _window(edit.polygon, mask.shape)
    if not area or edit.action not in {"add", "remove"}:
        return "invalid", 0
    if isinstance(edit, Link) and (
        edit.action != "add" or _window(edit.envelope, mask.shape) is None
    ):
        return "invalid", 0
    if seed is not None:
        # A better supported wall can stop short of one end of a verified room.
        # Check the UNION as one transaction. The hull only bounds a work buffer.
        if (
            baseline is None
            or edit.action != "remove"
            or edit.evidence != "solid_wall"
            or seed.action != "remove"
            or seed.evidence != "closed_ink"
            or not _window(seed.polygon, mask.shape)
        ):
            return "invalid", 0
        bounds = cv2.convexHull(
            np.vstack([np.int32(edit.polygon), np.int32(seed.polygon)])
        ).reshape(-1, 2)
        area = _window(bounds.tolist(), mask.shape)
        if not area:
            return "area", 0
    roi, origin = area
    old = mask[roi]
    adding = edit.action == "add"

    def change(patch):
        bits = footprint(edit, patch, origin)
        if seed is not None:
            bits |= footprint(seed, patch, origin)
        return bits

    delta = change(old)
    strict = baseline is not None
    if strict and write and not np.array_equal(delta, change(baseline[roi])):
        return "overlap", 0
    count = cv2.countNonZero(delta)
    if not 64 <= count <= limit:
        return "area", 0
    if adding:
        if _overlaps(delta, origin, exclusions):
            return "excluded", 0
        if strict:
            if not isinstance(edit, Link):
                return "mouth", 0
            if decks and _overlaps(cv2.dilate(delta, topology.NEIGHBORS), origin, decks):
                return "deck", 0
            if reason := topology.join(old, old | delta, edit.mouths, origin):
                return reason, 0
        elif (
            cv2.connectedComponents(delta | old, connectivity=8)[0]
            > cv2.connectedComponents(old, connectivity=8)[0]
        ):
            return "detached", 0
    else:
        if _overlaps(delta, origin, decks):
            return "deck", 0
        if strict:
            if reason := topology.cut(
                old,
                old & ~delta,
                ports=ports,
                origin=origin,
                island=edit.evidence == "closed_ink" and not frontage,
            ):
                return reason, 0
        elif not _intact(old, old & ~delta):
            return "break", 0
    if not write:
        return "eligible", count
    old[delta != 0] = 255 if adding else 0
    return "applied", count


def apply(
    mask,
    edits,
    roads,
    exclusions,
    check=lambda: None,
    *,
    overrides=None,
    frontages=(),
    strict=False,
    preview=False,
):
    """Apply a bounded transaction to a copy. A rejected polygon changes no pixels."""
    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError("Expected a native byte mask")
    if not edits:
        return mask, []
    if len(edits) > 16:
        raise ValueError("Polygon edit limit exceeded")
    out = mask if preview else mask.copy()
    ports = list(topology.protected_ports(roads)) if strict else ()
    remaining = cv2.countNonZero(mask) * 0.10
    decks = [
        r["polygon"]
        for r in roads
        if any(
            word in (r.get("evidence", "") + " " + r.get("continuation", "")).lower()
            for word in ("elevated", "bridge", "viaduct", "overpass", "deck")
        )
    ]
    elevated = [
        r["polygon"]
        for r in roads
        if any(
            word in (r.get("evidence", "") + " " + r.get("continuation", "")).lower()
            for word in ("elevated", "viaduct", "overpass")
        )
    ]
    if strict:
        decks = list(topology.decks(roads))
        elevated = list(topology.decks(roads, explicit=True))
    log = []
    for i, edit in sorted(enumerate(edits), key=lambda pair: pair[1].action == "remove"):
        check()
        permitted = (overrides or {}).get(i)
        active = exclusions
        if permitted is not None:
            if (
                not 0 <= permitted < len(exclusions)
                or edit.action != "add"
                or edit.evidence not in {"cross_cut", "approach"}
            ):
                raise ValueError("Bad scope for exclusion review")
            active = [ring for j, ring in enumerate(exclusions) if j != permitted]
        protected = decks
        if (
            (i in frontages or (strict and preview))
            and edit.action == "remove"
            and edit.evidence == "closed_ink"
        ):
            win = _window(edit.polygon, mask.shape)
            if win:
                roi, origin = win
                area = np.zeros_like(mask[roi])
                cv2.fillPoly(area, [np.int32(edit.polygon) - origin], 255)
                # At preflight this is only an opportunity. A signed frontage
                # decision is required before using the exception on write.
                # A meaningful part of the same printed body must be outside
                # the ORIGINAL road. Islands or fully covered decks stay protected.
                if cv2.countNonZero(area & ~mask[roi]) >= 0.20 * cv2.countNonZero(area):
                    protected = elevated
        state, count = _commit(
            out,
            edit,
            active,
            protected,
            remaining,
            baseline=mask if strict else None,
            ports=ports,
            write=not preview,
            frontage=i in frontages,
        )
        if not preview:
            remaining -= count
        log.append(dict(**asdict(edit), outcome=state, pixels=count))
        if permitted is not None:
            log[-1]["reviewed_exclusion"] = permitted
    return out, log


def _caps(roads):
    for i, r in enumerate(roads):
        pts = np.asarray(r["polygon"], float)
        for e in r.get("inferred_edges", []):
            if e["via"] != "junction":
                continue
            j = e["index"]
            a, b = pts[j], pts[(j + 1) % len(pts)]
            length = np.linalg.norm(b - a)
            if 32 <= length <= 900:
                yield i, a, b, length


def seams(image, mask, roads):
    """Two independently estimated ends provide the four anchors for a join."""
    ends = list(_caps(roads))
    if len(ends) > 400:
        return
    for (i, a, b, l1), (j, c, d, l2) in combinations(ends, 2):
        if i == j or abs(l1 - l2) > min(l1, l2) * 0.24:
            continue
        if np.dot(b - a, d - c) < 0:
            c, d = d, c
        gap = min(44, 0.22 * min(l1, l2))
        if max(abs(a - c).max(), abs(b - d).max()) > gap:
            continue
        poly = np.int32([a, b, d, c])
        if not cv2.isContourConvex(poly) or cv2.contourArea(poly) < 64:
            continue
        # Both banks must already exist on opposite sides. A join is not a
        # continuation from a single endpoint, even on unmarked paper.
        normal = np.array([a[1] - b[1], b[0] - a[0]]) / l1
        if np.dot(normal, c - a) < 0:
            normal = -normal
        u = np.linspace(0.07, 0.93, 33)[:, None]
        lo = a + u * (b - a)
        hi = c + u * (d - c)
        pts = np.rint([lo - 9 * normal, hi + 9 * normal, (lo + hi) * 0.5]).astype(int)
        if (pts < 0).any() or (pts >= mask.shape[::-1]).any():
            continue
        left, right, mid = (mask[pts[..., 1], pts[..., 0]] > 0).mean(axis=1)
        if min(left, right) < 0.91 or mid > 0.3:
            continue
        x, y, w, h = cv2.boundingRect(poly)
        left, top = max(0, x - 30), max(0, y - 30)
        box = image.crop(
            (left, top, min(image.width, x + w + 30), min(image.height, y + h + 30))
        ).convert("RGB")
        colors = cv2.cvtColor(np.asarray(box), cv2.COLOR_RGB2LAB)
        footprint = np.zeros(colors.shape[:2], np.uint8)
        cv2.fillConvexPoly(footprint, poly - np.int32([left, top]), 1)
        central = colors[footprint > 0].astype(float)
        around = colors[mask[top : top + box.height, left : left + box.width] != 0].astype(float)
        if not len(around):
            continue
        if (central[:, 0] < 125).mean() > 0.20 or (
            np.linalg.norm(central[:, 1:] - np.median(around[:, 1:], axis=0), axis=1) > 10
        ).mean() > 0.12:
            continue
        yield PolygonEdit("add", "paired_caps", poly.tolist())


def cells(image, mask, check=lambda: None):
    """Find bounded painted interiors using printed walls, including internal islands."""
    stride = 3
    small = mask[1::stride, 1::stride]
    if min(small.shape) < 25 or not small.any():
        return
    rgb = image.resize(small.shape[::-1], Image.Resampling.BOX).convert("RGB")
    lab = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2LAB)
    light = lab[:, :, 0]
    road = small > 0
    paper = np.median(lab[road & (light >= np.median(light[road]))], axis=0)
    ink = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8))
    wall = cv2.morphologyEx(
        np.uint8((ink >= 25) & (light < paper[0] - 34)), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    )
    _, labels, stats, _ = cv2.connectedComponentsWithStats(1 - wall, connectivity=4)
    # The exterior of the page and large cells are never local building edits.
    x, y, w, h, size = stats.T
    ids = np.flatnonzero(
        (x >= 2)
        & (y >= 2)
        & (x + w < small.shape[1] - 1)
        & (y + h < small.shape[0] - 1)
        & (w >= 10)
        & (h >= 10)
        & (w <= 300)
        & (h <= 300)
        & (size >= 180)
        & (size >= w * h * 0.26)
    )
    choices = []
    for j, k in enumerate(ids):
        if j % 200 == 0:
            check()
        sl = np.s_[y[k] : y[k] + h[k], x[k] : x[k] + w[k]]
        part = labels[sl] == k
        overlap = part & road[sl]
        pixels = int(overlap.sum())
        if pixels < 90:
            continue
        chroma = np.linalg.norm(
            lab[sl][:, :, 1:].astype(np.float32) - paper[1:].astype(np.float32), axis=2
        )
        color = (chroma > 10) & (light[sl] > 80)
        if color[part].mean() < 0.74 or color[overlap].mean() < 0.68:
            continue
        contour = max(
            cv2.findContours(np.uint8(part), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
            key=cv2.contourArea,
        )
        ring = cv2.approxPolyDP(contour, 1.3, True).reshape(-1, 2)
        if not 3 <= len(ring) <= 36:
            continue
        interior = np.zeros_like(part, dtype=np.uint8)
        cv2.fillPoly(interior, [ring], 1)
        # Never turn a weakly connected colored border into a filled cut over paper.
        if (part & (interior != 0)).sum() < 0.80 * interior.sum():
            continue
        points = np.rint(
            (ring + [x[k] + 0.5, y[k] + 0.5]) * np.array(image.size) / small.shape[::-1] - 0.5
        ).astype(int)
        choices.append((pixels, PolygonEdit("remove", "closed_ink", points.tolist())))
    for _, q in sorted(choices, key=lambda v: -v[0])[:10]:
        yield q


def repair(image, mask, inventory, exclusions, check=lambda: None):
    if image.size != mask.shape[::-1]:
        raise ValueError("Misaligned draft")
    if not mask.any():
        return mask, []
    roads = inventory["roads"]
    edits = list(islice(seams(image, mask, roads), 6))
    edits.extend(cells(image, mask, check))
    return apply(mask, edits, roads, exclusions, check)
