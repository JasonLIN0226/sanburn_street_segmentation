"""Recover street corridors from the scan and check edits before vectorization."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .perception import (
    Survey,
    Unsuitable,
    _components,
    _disk,
    _large,
    _open,
    _options,
    _scan,
    _spans,
    _support,
)
from .render import _simple_change
from .topology import CLEARANCE, CROSS, NEIGHBORS, cut, expansion

MAX_CHOICES = 48


def _detached_print(image, shape, check):
    """Find short ink components *before* resizing joins them to a bank.

    Scan overlapping native strips. The overlap exceeds the maximum accepted
    component length, making classification independent of strip boundaries.
    """
    rows, cols = shape
    result = np.zeros(shape, np.uint8)
    span = round(0.025 * min(image.size))
    for top in range(0, rows, 512):
        check()
        bottom = min(top + 512, rows)
        y, v = (round(z * image.height / rows) for z in (top, bottom))
        start, end = max(0, y - span), min(image.height, v + span)
        gray = np.asarray(image.crop((0, start, image.width, end)).convert("L"))
        labels, stats = _components(np.uint8(gray < 140))
        short = stats[:, 2:4].max(axis=1) < span
        short[0] = False
        # Separate short marks from connected print at the original resolution.
        local = labels[y - start : v - start]
        small = np.uint8(short[local]) * 255
        solid = np.uint8((local != 0) & ~short[local]) * 255
        size = (cols, bottom - top)
        mark = cv2.resize(small, size, interpolation=cv2.INTER_AREA)
        bank = cv2.resize(solid, size, interpolation=cv2.INTER_AREA)
        result[top:bottom] = np.where(bank > 0, 2, mark > 0)
        del local, labels
    isolated = cv2.dilate(np.uint8(result == 1), _disk(3))
    protected = cv2.dilate(np.uint8(result == 2), _disk(1))
    return isolated & (1 - protected)


def _passages(gray, paper, paint, walls, s, detached):
    """Second, lighter ink test. A dark label can pinch off an entire street.

    Reachability from the original paper is necessary. A pale yard enclosed
    by ink or paint does not qualify just because it is long and straight.
    """
    ink = cv2.morphologyEx(np.uint8(gray < 110), cv2.MORPH_CLOSE, _disk(1))
    free = (1 - ink) & (1 - walls) & (1 - paint)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    seeds = np.bincount(labels[paper != 0], minlength=n)
    reachable = (seeds > s * s * 0.0001) & (seeds > 0.10 * stats[:, 4])
    reachable[0] = False
    open_space = np.uint8(reachable[labels])
    del labels
    clear = cv2.morphologyEx(open_space, cv2.MORPH_CLOSE, _disk(round(s * 0.0032)))
    reached = paper | (clear & (1 - walls) & (1 - paint))
    # A label spanning an entire narrow arm can leave a small neutral
    # pocket. Restore only the portion bracketed by existing open mouths.
    # A solid wall or tinted parcel never belongs to the recoverable set.
    free = ((1 - walls) | detached) & (1 - paint) & (1 - reached)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    small = (stats[:, 4] > (s * 0.004) ** 2) & (stats[:, 4] < (s * 0.04) ** 2)
    small[0] = False
    for i in np.flatnonzero(small):
        x, y, w, h, area = stats[i]
        if max(w, h) > 0.07 * s:
            continue
        sl = np.s_[max(0, y - 2) : y + h + 2, max(0, x - 2) : x + w + 2]
        part = np.uint8(labels[sl] == i)
        mouth = cv2.dilate(part, _disk(1)) & reached[sl]
        if cv2.countNonZero(mouth) < 0.65 * np.sqrt(area):
            continue
        hull = cv2.convexHull(cv2.findNonZero(mouth))
        between = cv2.fillConvexPoly(np.zeros_like(part), hull, 1) & part
        if cv2.countNonZero(between) >= 0.7 * area:
            reached[sl] |= between
    return reached


def _islands(gray, offered, s):
    """Closed light interiors separated from the street by faint printed lines."""
    ink = cv2.adaptiveThreshold(
        gray, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 2 * round(s * 0.006) + 1, 22
    )
    labels, stats = _components(1 - cv2.morphologyEx(ink, cv2.MORPH_CLOSE, _disk(2)))
    inside = np.bincount(labels[offered != 0], minlength=len(stats))
    area = stats[:, 4]
    take = (area > gray.size * 0.00023) & (area < gray.size * 0.025) & (inside > 0.80 * area)
    take[0] = False
    return np.uint8(take[labels])


def _frontage(surface, paint, s):
    """Measure proximity through open space, not across a printed wall.

    This is a nomination for the editable core, never a rejection of a street.
    Uncoloured scans do not use colour as a positive signal.
    """
    if cv2.countNonZero(paint) < 0.012 * surface.size:
        return surface
    step = 4
    size = (surface.shape[1] // step, surface.shape[0] // step)
    free = np.uint8(cv2.resize(255 * surface, size, interpolation=cv2.INTER_AREA) > 196)
    near = cv2.resize(paint, size, interpolation=cv2.INTER_NEAREST)
    reach = cv2.dilate(near, _disk(4)) & free
    kernels = (np.ones((3, 3), np.uint8), _disk(1))
    for i in range(round(s * 0.062 / step)):
        reach = cv2.dilate(reach, kernels[i % 2]) & free
    native = cv2.resize(reach, surface.shape[::-1], interpolation=cv2.INTER_NEAREST)
    return cv2.dilate(native, _disk(step + 1))


def _partition(gray, walls, paint, paper, core, offered, wide, check, detached):
    s = min(paper.shape)
    paper = _passages(gray, paper, paint, walls, s, detached)
    walls &= 1 - paper
    islands = _islands(gray, offered, s)
    paper &= 1 - islands
    # Recover narrow lanes without shrinking the original broad junctions.
    # Only add arms that communicate with the first pass.
    possible = _open(paper & wide, round(s * 0.0019))
    offered &= paper
    labels, stats = _components(possible | offered)
    reach = np.bincount(labels[offered != 0], minlength=len(stats)) > 0
    reach[0] = False
    pool = np.uint8(reach[labels])
    del labels
    check()
    core &= pool & _frontage(pool, paint, s)
    core |= cv2.morphologyEx(core, cv2.MORPH_CLOSE, _disk(round(0.005 * s))) & pool
    # Split a narrow arm from a major junction so accepting the junction
    # cannot commit an adjoining alley. The split never paints new pixels.
    narrow = _large(pool - _open(pool, round(0.008 * s)), round(s * 0.0016), 0.0004)
    core &= 1 - narrow
    core, ids = _options(
        core, pool, walls, s, radius=0.0022, minimum=0.00032, limit=MAX_CHOICES, separate=narrow
    )
    return core, ids, paper


class UnverifiedCut(ValueError):
    """A proposed cut has too little source ink at the new seam."""


def _pocket(removed, seam, walls, radius):
    """A short, unprinted opening is not the perimeter of a printed enclosure.

    Only consider a single interior with an opening narrower than the
    enclosed space. A long strip of road has two long open ends, even when
    its sides follow ink. Port and through-route checks still apply.
    """
    if removed[[0, -1]].any() or removed[:, [0, -1]].any():
        raise UnverifiedCut("Pocket touches an exit")
    _, _, stats, _ = cv2.connectedComponentsWithStats(removed, connectivity=4)
    area = cv2.countNonZero(removed)
    if not area or 100 * int(stats[1:, 4].max()) < 99 * area:
        raise UnverifiedCut("Expected one enclosed surface")
    depth = float(cv2.distanceTransform(removed, cv2.DIST_L2, 5).max())
    # A four-connected seam undercounts a diagonal opening. Bound each
    # connected span by its Euclidean extent as well as its pixel count.
    spans = cv2.connectedComponentsWithStats(seam, connectivity=8)[2][1:, 2:4]
    span = np.linalg.norm(spans - 1, axis=1).sum() + len(spans)
    mouth = max(cv2.countNonZero(seam), int(np.ceil(span)))
    if depth < 2 * radius or not 0 < mouth < 2 * depth:
        raise UnverifiedCut("Opening is not narrower than the pocket")
    perimeter = removed - cv2.erode(removed, CROSS)
    support = float(cv2.dilate(walls, _disk(radius))[perimeter != 0].mean())
    if support < 0.8:
        raise UnverifiedCut("Insufficient printed perimeter")
    return dict(area=area, opening=mouth, diameter=round(2 * depth, 2), support=round(support, 4))


def _can_trim(old, kept, walls, paint, scale, *, barriers=False, preserve_loops=False, pocket=None):
    """Allow a false island or spur to be cut, not a severed through route.

    Check inside the edit halo. Every substantial surviving arm belonging to
    one old component must still reach the others, also with clearance. An
    alternate route elsewhere on the sheet cannot mask a severed junction.
    """
    removed = old - kept
    radius = max(2, round(scale * 0.0025))
    if preserve_loops or pocket is not None:
        # A ring around a traffic island or a city block can have long
        # parallel banks. Removing the whole ring leaves no arms to test.
        filled = np.pad(removed, 1)
        cv2.floodFill(filled, None, (0, 0), 1, flags=8)
        if cv2.erode(1 - filled, _disk(radius)).any():
            raise ValueError("Removal encloses a protected loop")
    if pocket is None and cut(old, kept, coarse=True) is None:
        return
    # Removing a detached component or opening a printed island should not
    # require a colour signal. A new seam through bare paper needs evidence.
    seam = cv2.dilate(kept, CROSS) & removed
    if pocket is not None:
        pocket.append(_pocket(removed, seam, walls, radius))
    elif seam.any():
        ink = cv2.dilate(walls | paint, _disk(2 * radius))
        if ink[seam != 0].mean() < 0.55:
            raise UnverifiedCut("Unverified cut across a street")
    for r in (0, max(1, radius // 2)):
        before = cv2.erode(old, _disk(r)) if r else old
        after = cv2.erode(kept, _disk(r)) if r else kept
        _, parent = cv2.connectedComponents(before, connectivity=4)
        n, child, stats, _ = cv2.connectedComponentsWithStats(after, connectivity=4)
        # Each surviving component is contained in exactly one parent.
        live = stats[:, 4] >= max(4, radius**2)
        if barriers and not r:
            # A sliver left inside a local cut is not a second through route.
            # Never trim it automatically. Only ignore it for component counts
            # when it has no interior, no exit and a negligible total area.
            x, y, w, h, area = stats.T
            port = (x == 0) | (y == 0) | (x + w == old.shape[1]) | (y + h == old.shape[0])
            live |= port
            sustained = cv2.erode(kept, _disk(max(1, radius // 2)))
            fringe = live & ~port
            fringe[child[sustained != 0]] = False
            fringe[0] = False
            if 100 * int(area[fringe].sum()) <= cv2.countNonZero(removed):
                live &= ~fringe
        live[0] = False
        links = np.zeros(n, np.int32)
        links[child] = parent
        if len(np.unique(links[live])) != int(live.sum()):
            raise ValueError("Removal severs a street")


def _recover_core(old, proposed):
    """Recheck the same edit without tiny fringes, never bridge a narrow neck.

    Opening the entire network could drop an old through street. Only newly
    proposed pixels may disappear, and each retained interior must connect
    to an existing street interior at the standard clearance.
    """
    core = cv2.erode(proposed, NEIGHBORS)
    n, labels = cv2.connectedComponents(core, connectivity=4)
    linked = np.zeros(n, bool)
    linked[labels[cv2.erode(old, NEIGHBORS) != 0]] = True
    linked[0] = False
    connected = cv2.dilate(np.uint8(linked[labels]), NEIGHBORS)
    clipped = old | (proposed & connected)
    lost = proposed - clipped
    area = cv2.countNonZero(proposed - old)
    count = cv2.countNonZero(lost)
    # Do not silently discard a substantial side arm or a separate parcel.
    if not count or 100 * count > area or cv2.erode(lost, CLEARANCE).any():
        return None
    if expansion(old, clipped) is not None:
        return None
    return clipped, dict(proposed=area, trimmed=count, reason="pinch")


def _grow(old, area, paper, scale, *, audit=None):
    """Snap a near miss only through a short, traversable mouth."""
    radius = max(1, round(scale * 0.002))
    kernel = _disk(radius)
    street = cv2.dilate(old & paper, CROSS)
    valid = area & paper
    if not (valid & street).any():
        joint = cv2.dilate(area, kernel) & cv2.dilate(old, kernel)
        valid |= joint & paper
    n, labels = cv2.connectedComponents(valid, connectivity=4)
    touches = np.zeros(n, bool)
    touches[labels[street != 0]] = True
    touches[0] = False
    added = np.uint8(touches[labels]) & (1 - old)
    inside = cv2.countNonZero(added & area)
    if not inside or inside < 0.50 * cv2.countNonZero(area & (1 - old)):
        raise ValueError("No reachable street opening")
    if cv2.countNonZero(added) > 1.25 * inside:
        raise ValueError("Correction depends on an excessive gap")
    updated = old | added
    reason = expansion(old, updated)
    if reason == "pinch" and audit is not None:
        recovery = _recover_core(old, updated)
        if recovery is not None:
            clipped, receipt = recovery
            actual = clipped - old
            inside = cv2.countNonZero(actual & area)
            if (
                inside > 0
                and 2 * inside >= cv2.countNonZero(area & (1 - old))
                and cv2.countNonZero(actual) <= 1.25 * inside
            ):
                audit.append(receipt)
                return clipped
    if reason:
        raise ValueError("Unsafe street connection: " + reason)
    return updated


@dataclass
class CorridorSurvey(Survey):
    walls: np.ndarray
    committed: np.ndarray | None = None
    local_edits: bool = False
    barriers: bool = False
    cleanups: list[dict] = field(default_factory=list)

    confirm_cuts: bool = False
    refused: list = field(default_factory=list)

    def agreement(self, polygon, window):
        """Compare affected grid cells, never boxes or textual explanations."""
        best = 0.0
        for previous, view in self.refused:
            if tuple(window) == view:
                continue
            x, y, w, h = cv2.boundingRect(np.vstack((previous, polygon)))
            street = self.committed[y : y + h, x : x + w]
            a, b = [
                cv2.fillPoly(np.zeros_like(street), [p - np.int32([x, y])], 1) & street
                for p in (previous, polygon)
            ]
            union = cv2.countNonZero(a | b)
            if union:
                best = max(best, cv2.countNonZero(a & b) / union)
        return best

    def internal_bank(self, mask):
        """Nominate one printed barrier inside the preview for visual review.

        A strong inner line can be a real divider. It is a reason to inspect
        both sides against the source, never permission to erase either one.
        """
        cells = cv2.resize(mask, self.core.shape[::-1], interpolation=cv2.INTER_NEAREST)
        depth = cv2.distanceTransform(np.uint8(cells != 0), cv2.DIST_L2, 5)
        radius = max(1, round(min(self.core.shape) * 0.002))
        line = self.walls & (1 - self.committed) & np.uint8(depth >= 2 * radius)
        groups = cv2.dilate(line, _disk(max(1, radius // 2)))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(groups)
        best = None
        for idx in range(1, n):
            x, y, w, h, _ = stats[idx]
            if max(w, h) < 6 * radius:
                continue
            sl = np.s_[y : y + h, x : x + w]
            inside = (labels[sl] == idx) & (line[sl] != 0)
            if np.count_nonzero(inside) < 2 * radius**2:
                continue
            # Dilation joins broken pieces for grouping. Its padding cannot
            # make a tiny mark long enough to justify a review window.
            _, _, length, height = cv2.boundingRect(np.uint8(inside))
            if max(length, height) < 6 * radius:
                continue
            span = float(np.hypot(length, height))
            risk = span * float(np.median(depth[sl][inside]))
            if best is None or risk > best[0]:
                points = np.column_stack(np.nonzero(inside))[:, ::-1]
                anchor = np.argmin(np.linalg.norm(points - np.median(points, axis=0), axis=1))
                best = risk, self.native(points[anchor] + [x, y]).tolist()
        if best:
            area, point = best
            return round(area * np.prod(self.size) / self.core.size), point
        return None

    def fronted(self):
        """Stronger checks require evidence on both developed sides of a span."""
        r = max(3, round(min(self.paint.shape) * 0.006))
        return np.array(
            [
                all(
                    self.paint[max(y - r, 0) : y + r + 1, max(x - r, 0) : x + r + 1].any()
                    for x, y in pair
                )
                for pair in self.pairs
            ],
            dtype=bool,
        )

    def project(self, points):
        shape = np.array(self.ids.shape[::-1])
        coordinates = np.asarray(points)
        if (coordinates < 0).any() or (coordinates >= self.size).any():
            raise ValueError("Correction outside original scan")
        polygon = np.int32(np.minimum(np.rint(coordinates * shape / self.size), shape - 1))
        if len(polygon) < 3 or not _simple_change(polygon, polygon, range(len(polygon))):
            raise ValueError("Non-simple correction")
        return polygon

    def check_rendered_cut(self, before, after, bounds, *, pocket=None):
        """A fitted bank can be narrower than the proposal grid. Guard both."""
        x, y, w, h = bounds
        s = min(self.size)
        margin = max(10, round(0.028 * s))
        a, b = max(0, x - margin), max(0, y - margin)
        sl = np.s_[b : y + h + margin, a : x + w + margin]
        old, new = np.uint8(before[sl] != 0), np.uint8(after[sl] != 0)
        if (new > old).any() or not cv2.countNonZero(after):
            raise ValueError("Rendered cut adds pixels or empties the network")
        rows, cols = self.core.shape
        i = np.minimum(
            np.rint(np.arange(b, b + len(old)) * rows / self.size[1]).astype(int), rows - 1
        )
        j = np.minimum(
            np.rint(np.arange(a, a + old.shape[1]) * cols / self.size[0]).astype(int), cols - 1
        )
        at = np.ix_(i, j)
        # Closing and simplification can paint a bridge over a printed bank.
        # Exclude such a link from connectivity ONLY if the source wall and
        # the original, pre-vectorization street surface both rule it out.
        # A bare gap, a nearby building or an unsupported ink dot is not enough.
        walls = self.walls[at]
        visible = 1 - (walls & (1 - self.committed[at]))
        _can_trim(
            old & visible,
            new & visible,
            walls,
            self.paint[at],
            s,
            barriers=self.barriers,
            preserve_loops=self.confirm_cuts,
            pocket=pocket,
        )

    def overlay(self, candidate):
        """A single clipped extension with a short overlap onto the old surface.

        A hole or multiple arms require the original ring hierarchy. Never fill
        a bounding box or discard a disconnected part to make one polygon.
        """
        delta = candidate - self.committed
        x, y, w, h = cv2.boundingRect(delta)
        r = max(3, round(min(delta.shape) * 0.004))
        a, b = max(0, x - r - 1), max(0, y - r - 1)
        sl = np.s_[b : y + h + r + 1, a : x + w + r + 1]
        old, proposal = self.committed[sl], delta[sl]
        patch = proposal | (old & cv2.dilate(proposal, _disk(r)))
        rings, _ = cv2.findContours(patch, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if len(rings) != 1:
            return None
        ring = cv2.approxPolyDP(rings[0], 1.25, True).reshape(-1, 2)
        if not 3 <= len(ring) <= 384 or not _simple_change(ring, ring, range(len(ring))):
            return None
        fitted = cv2.fillPoly(old.copy(), [ring], 1)
        if expansion(old, fitted) or cv2.countNonZero(
            fitted ^ candidate[sl]
        ) > 0.03 * cv2.countNonZero(proposal):
            return None
        return self.native(ring + [a, b]).tolist()

    def change(self, mask, polygon, action, *, pocket=None):
        """A transaction over a bounded, working-resolution copy of the surface."""
        if action not in ("add", "remove"):
            raise ValueError("Unknown action")
        s = min(mask.shape)
        x, y, w, h = cv2.boundingRect(polygon)
        margin = max(10, round(0.028 * s))
        a, b = max(0, x - margin), max(0, y - margin)
        sl = np.s_[b : y + h + margin, a : x + w + margin]
        old = mask[sl]
        area = cv2.fillPoly(np.zeros_like(old), [polygon - np.int32([a, b])], 1)
        add = action == "add"
        delta = area & (1 - old if add else old)
        if not 0 < cv2.countNonZero(delta) <= mask.size * 0.035:
            raise ValueError("Empty or oversized change")
        if add:
            updated = _grow(
                old, area, self.paper[sl], s, audit=self.cleanups if self.local_edits else None
            )
        else:
            updated = old - delta
            _can_trim(
                old,
                updated,
                self.walls[sl],
                self.paint[sl],
                s,
                barriers=self.barriers,
                preserve_loops=self.confirm_cuts,
                pocket=pocket,
            )
        revised = mask.copy()
        revised[sl] = updated
        if not revised.any():
            raise ValueError("Deletion empties the network")
        return revised


def corridors(image, check=lambda: None):
    gray, walls, paint, paper, core, offered, wide = _scan(image, check)
    s = min(gray.shape)
    detached = _detached_print(image, gray.shape, check)
    core, ids, paper = _partition(gray, walls, paint, paper, core, offered, wide, check, detached)
    check()
    pairs = _spans(paper, walls, s)
    total = cv2.countNonZero(core) + cv2.countNonZero(ids)
    if len(pairs) < 16 or not 0.045 < total / core.size < 0.55 or core.sum() < 0.25 * total:
        raise Unsuitable("Sparse or ambiguous corridor evidence")
    return CorridorSurvey(
        image.size, core, ids, paper, paint, pairs, _support(core, walls, s), walls
    )
