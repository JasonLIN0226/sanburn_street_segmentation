"""Source-only free-space proposals. All arrays belong to one scan and one attempt."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .contracts import Exclusion, Plan, Road
from .sketch import check_traversal


class Unsuitable(ValueError):
    """No defensible shortcut. Use the complete survey instead."""


def _disk(n):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1,) * 2)


def _distance(mask):
    return cv2.distanceTransform(np.uint8(mask), cv2.DIST_L2, 5)


def _open(mask, r):
    return np.uint8(_distance(_distance(mask) <= r) <= r) & mask


def _components(mask):
    return cv2.connectedComponentsWithStats(mask)[1:3]


def _large(mask, radius, fraction):
    labels, stats = _components(_open(mask, radius))
    keep = stats[:, 4] > fraction * mask.size
    keep[0] = False
    return np.uint8(keep[labels])


def _frame(mask, b, value):
    mask[:b, :] = mask[-b:, :] = value
    mask[:, :b] = mask[:, -b:] = value


def _envelope(distance, r, fraction):
    """Roll a disk into the margins. Preserve wide internal junctions."""
    labels, stats = _components(np.uint8(distance > r))
    outside = stats[:, 4] > distance.size * fraction
    outside[np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))] = True
    outside[0] = False
    return np.uint8(_distance(~outside[labels]) > r + 2)


def _walls(gray, scale):
    # Keep sweeping heavy curves. Restore thin continuous banks lost when
    # suppressing lettering. A dashed pipe alone must not create a wall.
    thick = cv2.morphologyEx(np.uint8(gray < 115), cv2.MORPH_OPEN, _disk(1))
    labels, stats = _components(cv2.morphologyEx(thick, cv2.MORPH_CLOSE, _disk(2)))
    keep = stats[:, 2:4].max(axis=1) > scale * 0.046
    keep[0] = False
    walls = np.uint8(keep[labels])
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if lines is not None:
        segments = lines.reshape(-1, 4)
        long = segments[np.linalg.norm(segments[:, 2:] - segments[:, :2], axis=1) > scale * 0.0315]
        for x, y, u, v in np.rint(long).astype(int):
            cv2.line(walls, (x, y), (u, v), 1, 2)
    return cv2.morphologyEx(walls, cv2.MORPH_CLOSE, _disk(3))


def _paper(rgb, gray, walls, scale):
    # Open space between blocks can run to a sheet edge. Closed parcels and
    # the interiors of letters are different connected components.
    ink = cv2.morphologyEx(np.uint8(gray < 135), cv2.MORPH_CLOSE, _disk(2))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(1 - ink, connectivity=4)
    if len(stats) < 2 or stats[1:, 4].max() < gray.size * 0.05:
        raise Unsuitable("No open paper")
    keep = (stats[:, 4] > 0.03 * gray.size) & (stats[:, 4] < 0.18 * stats[:, 2] * stats[:, 3])
    keep[0] = False
    keep[1 + np.argmax(stats[1:, 4])] = True
    paper = cv2.morphologyEx(np.uint8(keep[labels]), cv2.MORPH_CLOSE, _disk(round(0.0028 * scale)))
    del labels
    luma, a, b = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB))
    light = luma >= 125
    sample = (paper[::8, ::8] != 0) & light[::8, ::8]
    if sample.sum() < 100:
        raise Unsuitable("No paper color reference")
    delta = np.zeros_like(gray, dtype=np.float32)
    for channel in (a, b):
        ref = np.float32(np.median(channel[::8, ::8][sample]))
        delta += (channel.astype(np.float32) - ref) ** 2
    side = 2 * round(0.0032 * scale) + 1
    paint = np.uint8(cv2.blur(np.uint8((delta > 49) & light) * 255, (side, side)) > 77)
    return paper & (1 - walls) & (1 - paint), paint


def _layers(paper, gray, s):
    margin = int(s * 0.012)
    ink = np.uint8(gray < 132)
    _frame(ink, margin, 0)
    text = _distance(1 - ink)
    _frame(paper, margin, 1)
    clearance = _distance(paper)
    _frame(paper, margin, 0)
    wide = _envelope(clearance, int(s * 0.041), 0.011) & _envelope(text, int(s * 0.031), 0.006)
    offered = _large(paper & wide, round(s * 0.0042), 0.0017)
    tight = _envelope(clearance, int(s * 0.024), 0.005) & _envelope(text, int(s * 0.016), 0.002)
    core = _large(offered & tight, round(s * 0.007), 0.004)
    # A square, a yard and a blank margin can all look like wide streets.
    # Keep ambiguous openings separate even when they touch a reliable arm.
    core &= 1 - _open(paper, int(s * 0.024))
    _frame(wide, margin, 0)
    return _large(core, round(s * 0.0046), 0.0012), offered, wide


def _spans(paper, walls, s):
    """Opposite continuous banks, independent of either proposal or model."""
    pairs = []
    stride = max(8, round(0.012 * s))
    for flip in (False, True):
        p, w = (paper.T, walls.T) if flip else (paper, walls)
        for y in range(stride, len(p) - stride, stride):
            ends = np.flatnonzero(np.diff(np.pad(p[y], 1))).reshape(-1, 2)
            for a, b in ends[
                (np.diff(ends).ravel() >= 0.01 * s) & (np.diff(ends).ravel() <= 0.075 * s)
            ]:
                if (
                    a <= stride // 2
                    or b >= p.shape[1] - stride // 2
                    or not (w[y, a - 1] and w[y, b])
                ):
                    continue
                u = stride // 2
                if not all(
                    w[y - u : y + u, x - u : x + u].any(axis=1).mean() > 0.82 for x in (a - 1, b)
                ):
                    continue
                if p[y - u : y + u, a:b].mean() < 0.9:
                    continue
                pairs.append(((y, a - 1), (y, b)) if flip else ((a - 1, y), (b, y)))
    return np.int32(pairs).reshape(-1, 2, 2)


def _barrier_cuts(walls, options, scale):
    # Where a component wraps a printed line tip, allow a separate decision
    # on either side. Never add a pixel by extending a line.
    out = options.copy()
    for contour in cv2.findContours(walls, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.arcLength(contour, True) < scale * 0.08:
            continue
        pts = cv2.approxPolyDP(contour, scale * 0.002, True).reshape(-1, 2)
        a = pts - np.roll(pts, 1, axis=0)
        b = pts - np.roll(pts, -1, axis=0)
        la, lb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        tips = (np.minimum(la, lb) > scale * 0.022) & ((a * b).sum(1) > 0.95 * la * lb)
        for p, d in zip(pts[tips], (a + b)[tips], strict=True):
            v = d / np.linalg.norm(d)
            # option on both sides
            qs = (
                p
                - scale * 0.014 * v
                + np.outer(np.array([-0.009, 0.009]) * scale, np.array([-v[1], v[0]]))
            )
            x, y = np.rint(qs).astype(int).T
            if (
                min(*x, *y) < 0
                or max(x) >= out.shape[1]
                or max(y) >= out.shape[0]
                or not options[y, x].all()
            ):
                continue
            cv2.line(out, p, np.rint(p + v * scale * 0.08).astype(int), 0, 3)
    return out


def _options(core, offered, walls, s, *, radius=0.0028, minimum=0.0004, limit=36, separate=None):
    # A one-pixel seam must not tie a margin to a crossing. Regrow only
    # within the original candidate, with a single owner for each pixel.
    gap = _barrier_cuts(walls, _open(offered - core, round(s * radius)), s)
    if separate is not None:
        gap[cv2.morphologyEx(separate, cv2.MORPH_GRADIENT, _disk(1)) != 0] = 0
    labels, stats = _components(gap)
    order = sorted(range(1, len(stats)), key=lambda i: (-stats[i, 4], i))
    order = [i for i in order if stats[i, 4] >= core.size * minimum]
    if len(order) > limit:
        raise Unsuitable("Too many independent decisions")
    remap = np.zeros(len(stats), np.uint8)
    remap[order] = np.arange(1, len(order) + 1)
    ids = remap[labels]
    del labels
    open_seam = (offered != 0) & (core == 0) & (ids == 0)
    if open_seam.any():
        owner = ids.copy()
        owner[core != 0] = 255
        for _ in range(round(s * 0.003)):
            adjacent = cv2.dilate(owner, _disk(1))
            owner[open_seam] = adjacent[open_seam]
            open_seam &= owner == 0
        core = np.uint8(owner == 255)
        owner[core != 0] = 0
        ids = owner
    return core, ids


def _peak(mask):
    distance = _distance(np.pad(mask, 1))[1:-1, 1:-1]
    return cv2.minMaxLoc(distance)[3]


@dataclass
class Survey:
    size: tuple[int, int]
    core: np.ndarray
    ids: np.ndarray
    paper: np.ndarray
    paint: np.ndarray
    pairs: np.ndarray
    support: float

    def native(self, points):
        return np.rint(np.asarray(points) * (np.array(self.size) / self.ids.shape[::-1])).astype(
            int
        )

    def regions(self):
        for i in range(1, int(self.ids.max()) + 1):
            x, y, w, h = cv2.boundingRect(np.uint8(self.ids == i))
            part = self.ids[y : y + h, x : x + w] == i
            center = np.array([x, y]) + _peak(part)
            box = self.native([[x, y], [x + w, y + h]]).ravel().tolist()
            yield dict(id=i, at=self.native(center).tolist(), box=box, area=int(part.sum()))

    def mask(self, keep):
        return self.core | np.uint8(np.isin(self.ids, keep))

    def plan(self, mask):
        # Heal print holes before vectorizing. Do not cross a deep color veto.
        s = min(mask.shape)
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _disk(round(s * 0.0035)))
        closed[_distance(self.paint) > s * 0.0035] = 0
        mask = _large(closed, round(s * 0.0024), 0.00024)
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            raise Unsuitable("Empty surface")
        roads, cuts = [], []
        for path, links in zip(contours, hierarchy[0], strict=True):
            if cv2.contourArea(path) < mask.size * 0.0001:
                continue
            tol = s * 0.0017
            while True:
                ring = cv2.approxPolyDP(path, tol, True).reshape(-1, 2)
                if len(ring) <= 384:
                    break
                tol *= 1.2
                if tol > s * 0.004:
                    raise Unsuitable("Boundary complexity exceeds polygon limit")
            if len(ring) < 3:
                raise Unsuitable("Invalid boundary")
            polygon = self.native(ring).tolist()
            radius = min(14, max(3, round(min(self.size) * 0.002)))
            if links[3] != -1:
                cuts.append(
                    Exclusion(
                        polygon=polygon,
                        radius=radius,
                        evidence="Enclosed block or island inside the network",
                    )
                )
            else:
                roads.append(
                    Road(
                        id=f"net-{len(roads) + 1}",
                        name="Street network",
                        polygon=polygon,
                        radius=radius,
                        evidence="Open paper between printed banks, resolved by region",
                        continuation="Follow connected arms to supported limits",
                        exits=[],
                        obstacles=[],
                        fixed_edges=[],
                    )
                )
        if not roads:
            raise Unsuitable("Empty network")
        plan = Plan(roads=roads, exclusions=cuts, aliases=[], unresolved=[], dismissed=[])
        check_traversal(plan)
        # Reconstruct in working coordinates. Detect destroyed holes, lost islands
        # and shortcuts through colored parcels before dispatching to review.
        drawn = np.zeros_like(mask)
        for rings, color in ((roads, 1), (cuts, 0)):
            for item in rings:
                ring = np.rint(
                    np.asarray(item.polygon) * np.array(mask.shape[::-1]) / self.size
                ).astype(np.int32)
                cv2.fillPoly(drawn, [ring], color)
        if (drawn ^ mask).sum() > 0.04 * mask.sum() or (
            drawn & (_distance(self.paint) > s * 0.008)
        ).any():
            raise Unsuitable("Vectorization changes supported geometry")
        return plan


def _scan(image: Image.Image, check):
    width, height = image.size
    factor = min(0.5, 4100 / max(image.size))
    if min(image.size) * factor < 1024:
        raise Unsuitable("Insufficient working resolution")
    check()
    rgb = cv2.resize(
        np.asarray(image.convert("RGB") if image.mode != "RGB" else image),
        None,
        fx=factor,
        fy=factor,
        interpolation=cv2.INTER_AREA,
    )
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    s = min(gray.shape)
    walls = _walls(gray, s)
    check()
    paper, paint = _paper(rgb, gray, walls, s)
    del rgb
    core, offered, wide = _layers(paper.copy(), gray, s)
    check()
    return gray, walls, paint, paper, core, offered, wide


def _support(core, walls, s):
    rim = core - cv2.erode(core, _disk(1))
    if not rim.any():
        raise Unsuitable("No boundary")
    support = float(cv2.dilate(walls, _disk(round(0.0025 * s)))[rim != 0].mean())
    if not np.isfinite(support) or support < 0.42:
        raise Unsuitable("Weak continuous boundary support")
    return support


def survey(image: Image.Image, check=lambda: None):
    gray, walls, paint, paper, core, offered, wide = _scan(image, check)
    del gray, wide
    s = min(paper.shape)
    pairs = _spans(paper, walls, s)
    if len(pairs) < 16 or not 0.045 < offered.mean() < 0.55 or core.sum() < 0.28 * offered.sum():
        raise Unsuitable("Sparse or ambiguous bank evidence")
    core, ids = _options(core, offered, walls, s)
    support = _support(core, walls, s)
    return Survey(image.size, core, ids, paper, paint, pairs, support)
