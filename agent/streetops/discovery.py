"""Propose complete, bounded street footprints from unclaimed scan evidence."""

from dataclasses import asdict, dataclass
from itertools import islice

import cv2
import numpy as np
from PIL import Image

from .focus import STEP, _paint
from .stencil import PolygonEdit, _window, apply


@dataclass
class Proposal:
    kind: str
    polygon: list[list[int]]
    support: list[float]
    through: bool
    tint: float
    barrier: bool
    lead: bool
    auto: bool = False

    @property
    def score(self):
        return (
            2 * self.auto + self.through + self.lead + sum(self.support) - self.tint - self.barrier
        )


def _near(ring, issues):
    x, y, w, h = cv2.boundingRect(np.int32(ring))
    for i in issues:
        if i.get("box"):
            left, t, r, b = i["box"]
            if left < x + w and x < r and t < y + h and y < b:
                return True
    return False


def _caps(roads):
    """Outward direction is the mean of the two flanking edge directions."""
    for r in roads:
        pts = np.asarray(r["polygon"], float)
        for j in r.get("fixed_edges", []):
            u, a, b, v = pts[[(j + k) % len(pts) for k in (-1, 0, 1, 2)]]
            width = np.linalg.norm(b - a)
            if not 36 <= width <= 720:
                continue
            edges = np.array([a - u, b - v])
            lengths = np.linalg.norm(edges, axis=1)
            if lengths.min() < 16:
                continue
            sides = edges / lengths[:, None]
            if np.dot(*sides) < 0.86:
                continue
            direction = sides.mean(0)
            if abs(direction @ (b - a)) < width * 0.58:
                yield a, b, direction / np.linalg.norm(direction), width


def _fields(image, mask):
    draft = np.uint8(mask[::STEP, ::STEP] > 0)
    color = _paint(image, draft)
    light = np.asarray(image.resize(draft.shape[::-1], Image.Resampling.BOX).convert("L"))
    ridges = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, np.ones((7, 7), np.uint8))
    dark = np.uint8(ridges >= 18)
    return draft, color, dark, cv2.dilate(dark, np.ones((5, 5), np.uint8))


def _project(cap, fields, issues):
    a, b, unit, width = cap
    road, paint, dark, edge = fields
    # Include both banks, a street-width interior and the approach just behind the stop.
    offsets = np.r_[0, np.linspace(0.12, 0.88, 11), 1]
    lengths = np.arange(-24, min(3700, 14 * width), 8)
    grid = (a + offsets[:, None] * (b - a))[None, :, :] + lengths[:, None, None] * unit
    x, y = np.rint(grid / STEP).astype(int).transpose(2, 0, 1)
    h, w = road.shape
    inside = ((x >= 0) & (x < w) & (y >= 0) & (y < h)).all(1)
    end = int(np.flatnonzero(~inside)[0]) if not inside.all() else len(x)
    if end < 14:
        return
    x, y = x[:end], y[:end]
    street = road[y, x][:, 1:-1].mean(1)
    if street[:3].mean() < 0.76 or street[6:10].mean() > 0.22:
        return
    reach = np.flatnonzero(street[8:] > 0.7)
    through = bool(len(reach))
    if through:
        end = 8 + int(reach[0]) + 1
    if end < 14 or lengths[end - 1] < max(72, 0.65 * width):
        return
    central = y[4:end, 1:-1], x[4:end, 1:-1]
    walls = edge[y[4:end, [0, -1]], x[4:end, [0, -1]]].mean(0)
    tint = paint[central].mean()
    barrier = bool((dark[central].mean(1) > 0.82).any())
    if max(walls) < 0.55 or tint > 0.15 or street[4:end].mean() > 0.24:
        return
    ring = (
        np.rint(grid[np.ix_([1, end - 1], [0, -1])][[0, 1, 1, 0], [0, 0, 1, 1]])
        .astype(int)
        .tolist()
    )
    lead = _near(ring, issues)
    if min(walls) < 0.3 and not lead:
        return
    return Proposal(
        "projection",
        ring,
        np.round(walls, 3).tolist(),
        through,
        round(float(tint), 3),
        barrier,
        lead,
        bool(through and not barrier and min(walls) >= 0.85 and tint < 0.025),
    )


def _pair(q, issues):
    ring = q["banks"]
    return Proposal(
        "parallel",
        ring,
        [q["support"]] * 2,
        q["through"],
        q["tint"],
        q["barrier"],
        _near(ring, issues),
    )


def _valid(option, mask):
    win = _window(option.polygon, mask.shape)
    if not win:
        return False
    roi, origin = win
    fill = np.zeros_like(mask[roi])
    cv2.fillPoly(fill, [np.int32(option.polygon) - origin], 255)
    area = cv2.countNonZero(fill)
    if area < 2500:
        return False
    return cv2.countNonZero(fill & mask[roi]) < 0.6 * area


def _pockets(fields, issues, check):
    """Flood unclaimed space between solid banks. Contours may bend or taper."""
    road, paint, dark, edge = fields
    walls = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    blocked = walls | paint | road
    adjacent = cv2.dilate(road, np.ones((9, 9), np.uint8))
    h, w = road.shape
    for issue in islice(issues, 64):
        if not issue.get("box"):
            continue
        check()
        a, b, c, d = np.int32(issue["box"]) // STEP
        pad = int(np.clip(min(c - a, d - b) // 3, 12, 72))
        x, y = max(0, a - pad), max(0, b - pad)
        right, bottom = min(w, c + pad), min(h, d + pad)
        view = np.s_[y:bottom, x:right]
        open_area = 1 - blocked[view]
        if not open_area.size or not adjacent[view].any():
            continue
        floor = cv2.morphologyEx(
            open_area, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        )
        contours, _ = cv2.findContours(floor, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for curve in sorted(contours, key=cv2.contourArea, reverse=True)[:6]:
            area = cv2.contourArea(curve)
            if not 400 <= area <= 140000:
                continue
            rect = cv2.minAreaRect(curve)
            narrow, long = sorted(rect[1])
            if narrow < 8 or long < max(32, narrow * 1.55) or area < narrow * long * 0.35:
                continue
            local = np.zeros_like(floor)
            cv2.drawContours(local, [curve], 0, 1, -1)
            if not local[b - y : d - y, a - x : c - x].any():
                continue
            if np.sum(local & adjacent[view]) < min(20, narrow):
                continue
            tint = float(np.sum(local & paint[view]) / area)
            if tint > 0.08:
                continue
            points = curve[:, 0, :]
            u, v = points.T
            fence = edge[view][v, u] != 0
            reaches = adjacent[view][v, u] != 0
            frame = (u + x == 0) | (v + y == 0) | (u + x == w - 1) | (v + y == h - 1)
            # A cropped ROI edge is not a physical boundary.
            anchors = np.mean(fence)
            if anchors < 0.25 or np.mean(fence | reaches | frame) < 0.52:
                continue
            outline = cv2.dilate(local, np.ones((7, 7), np.uint8))
            if not np.any(outline & road[view]):
                continue
            loops, _ = cv2.findContours(outline, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            ring = cv2.approxPolyDP(max(loops, key=cv2.contourArea), max(1.5, narrow * 0.04), True)[
                :, 0, :
            ]
            poly = ((ring + [x, y]) * STEP).tolist()
            yield Proposal(
                "pocket", poly, [round(float(anchors), 3)], False, round(tint, 3), False, True
            )


def discover(image, mask, inventory, suggestions, check, *, pockets=False):
    """No ROI or unresolved issue alone counts as a polygon proposal."""
    if min(mask.shape) < 256 or not mask[::STEP, ::STEP].any():
        return []
    issues = inventory.get("unresolved", [])
    fields = _fields(image, mask)
    options = [_pair(q, issues) for q in suggestions if not q["blocked"] and not q["barrier"]]
    if pockets:
        options = list(_pockets(fields, issues, check))
    for i, cap in enumerate(islice(_caps(inventory["roads"]), 512)):
        if not i % 48:
            check()
        item = _project(cap, fields, issues)
        if item:
            options.append(item)
    selected = []
    for q in sorted(options, key=lambda o: -o.score):
        if _valid(q, mask) and not any(p.polygon == q.polygon for p in selected):
            selected.append(q)
            if len(selected) == 8:
                break
    return selected


def complete(agent, mask, inventory, suggestions):
    proposals = discover(
        agent.source, mask, inventory, suggestions, agent.check, pockets=agent.guard == "pockets"
    )
    edits = [PolygonEdit("add", q.kind, q.polygon) for q in proposals if q.auto]
    exclusions = [e["polygon"] for e in inventory["exclusions"]]
    out, records = apply(mask, edits, inventory["roads"], exclusions, agent.check)
    return out, [asdict(q) for q in proposals], records
