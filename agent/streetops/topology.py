"""Local edit contracts for a binary street union.

The halo around an edit is immutable. A street needs a cardinal connection, not
just a touching corner. Its complement uses the dual eight-neighbour convention.
Connectivity through a route *outside* the halo cannot excuse a local severance.
"""

from __future__ import annotations

import re

import cv2
import numpy as np

CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
NEIGHBORS = np.ones((3, 3), np.uint8)
CLEARANCE = np.ones((7, 7), np.uint8)


def _nested(larger, smaller, connectivity, splits=0):
    """For a subset, prove every old component survives *and* bound new splits.

    Just comparing component counts would miss erasing one branch and splitting
    another. The subset condition prevents a survivor joining a different parent.
    """
    n, parents = cv2.connectedComponents(larger, connectivity=connectivity)
    m = cv2.connectedComponents(smaller, connectivity=connectivity)[0]
    if not n <= m <= n + splits:
        return False
    # Only labels intersecting the change can have disappeared.
    touched = np.unique(parents[larger != smaller])
    if not touched.size:
        return True
    kept = np.bincount(parents[smaller != 0], minlength=n)
    return bool(np.all(kept[touched]))


def _outside(road):
    return cv2.copyMakeBorder(1 - road, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)


def decks(roads, *, explicit=False):
    """A reference to a distant bridge is not a local grade separation.

    For passage connections and unverified cuts, protect any mention. An
    independently established frontage can relax a bridge reference, never
    a described deck, elevated span, or crossing above another feature.
    """
    for road in roads:
        evidence = road.get("evidence", "") + " " + road.get("continuation", "")
        grade = re.search(
            r"\b(?:elevated|deck|overpass|viaduct|underpass|flyover|bridge (?:over|across|span))\b",
            evidence,
            re.I,
        )
        if grade or (not explicit and re.search(r"\bbridge\b", evidence, re.I)):
            yield road["polygon"]


def protected_ports(roads):
    """Protect declared exits and junction mouths, without freezing the whole frontage."""
    for road in roads:
        for endpoint in road.get("exits", ()):
            if ends := endpoint.get("endpoints"):
                yield _core(ends)
        for edge in road.get("inferred_edges", ()):
            if edge["via"] == "junction":
                ring = road["polygon"]
                i = edge["index"]
                yield _core([ring[i], ring[(i + 1) % len(ring)]])


def _core(ends):
    a, b = np.float64(ends)
    return np.rint([a * 0.7 + b * 0.3, a * 0.3 + b * 0.7]).astype(np.int32)


def _touches(delta, ports, origin):
    ink = np.zeros_like(delta, order="C")
    for line in ports:
        a, b = np.int32(line) - origin
        cv2.line(ink, a, b, 1, 3)
    return bool(cv2.countNonZero(delta & ink))


def _unsupported(pixels, core, kernel):
    """Detect a long arm erased entirely by the width test.

    A fully eroded branch leaves no second component to count. Allow a
    second kernel radius for diagonal raster seams and tiny irregularities.
    Only a run at least two clearance widths long can veto an edit.
    """
    remote = pixels & (1 - cv2.dilate(core, kernel, iterations=2))
    minimum = 2 * kernel.shape[0]
    if cv2.countNonZero(remote) < minimum:
        return False
    stats = cv2.connectedComponentsWithStats(remote, connectivity=8)[2]
    return bool(np.any(stats[1:, 2:4] >= minimum))


def cut(before, after, *, ports=(), origin=(0, 0), island=False, coarse=False):
    """Return the veto reason for a removal, or None. Preserve intact round trips."""
    old, new = np.uint8(before != 0), np.uint8(after != 0)
    if old.shape != new.shape or (new > old).any():
        return "mixed"
    if _touches(old - new, ports, origin):
        return "exit"
    if not _nested(old, new, 4):
        return "break"
    creates_island = not _nested(_outside(new), _outside(old), 8)
    if creates_island:
        # A verified enclosed building may create ONE new island. It must not
        # simultaneously open a pre-existing loop to another block or the outside.
        if not island or not _one_island(old, new):
            return "loop"
    kernel = NEIGHBORS if coarse else CLEARANCE
    upstream, downstream = cv2.erode(old, kernel), cv2.erode(new, kernel)
    if not _nested(upstream, downstream, 4):
        return "pinch"
    if _unsupported(cv2.dilate(upstream, kernel) & new, downstream, kernel):
        return "pinch"
    # A thin bridge across a loop has an alternate route. Its street count may
    # stay constant while the eroded loop opens or two courtyards merge.
    if creates_island:
        if not _one_island(upstream, downstream):
            return "pinch"
    elif not _nested(_outside(downstream), _outside(upstream), 8):
        return "pinch"
    return None


def _one_island(old, new):
    n = cv2.connectedComponents(_outside(old), connectivity=8)[0]
    m, labels = cv2.connectedComponents(_outside(new), connectivity=8)
    return m == n + 1 and np.unique(labels[_outside(old) != 0]).size == n - 1


def _mouths(old, delta, ports, origin):
    """Only the intended one or two ends may meet a pre-existing street."""
    if not 1 <= len(ports) <= 2:
        return "mouth"
    y, x = np.nonzero((cv2.dilate(delta, NEIGHBORS) & old) != 0)
    if not len(x):
        return "detached"
    points = np.column_stack([x, y]) + origin
    cardinal = (cv2.dilate(delta, CROSS) & old)[y, x] != 0
    paired = np.zeros(len(x), bool)
    _, labels = cv2.connectedComponents(old, connectivity=4)
    for a, b in np.float64(ports):
        span = b - a
        width = np.linalg.norm(span)
        if width < 8:
            return "mouth"
        along = span / width
        pos = (points - a) @ along
        reach = abs((points - a) @ np.array([-along[1], along[0]]))
        slack = np.clip(width * 0.20, 14, 64)
        near = (pos >= -4) & (pos <= width + 4) & (reach <= slack)
        face = near & cardinal
        if (paired & near).any() or np.unique(labels[y[face], x[face]]).size != 1:
            return "mouth"
        # Require a continuous span of face contact, not a narrow tip or two dots.
        sites = np.unique(np.rint(pos[face]).astype(int))
        runs = np.split(sites, np.flatnonzero(np.diff(sites) > 2) + 1)
        if max((np.ptp(r) for r in runs if len(r)), default=0) < max(6, width * 0.20):
            return "thin_contact"
        paired |= near
    if not paired.all():
        return "side_join"
    return None


def join(before, after, ports, origin=(0, 0)):
    """One supported extension, or a two-mouth link. No side joins or islands."""
    old, new = np.uint8(before != 0), np.uint8(after != 0)
    if old.shape != new.shape or (old > new).any():
        return "mixed"
    delta = new - old
    if cv2.connectedComponents(delta, connectivity=4)[0] != 2:
        return "fragment"
    if reason := _mouths(old, delta, ports, origin):
        return reason
    # A validated second mouth may close one block. No edit may swallow a block.
    if not _nested(_outside(old), _outside(new), 8, len(ports) - 1):
        return "loop"
    # A one-pixel bridge can pass binary connectivity tests. Check the surviving
    # street cores at native scale, including both contact necks.
    inner = cv2.erode(delta, CLEARANCE)
    if cv2.connectedComponents(inner, connectivity=4)[0] != 2:
        return "pinch"
    upstream, combined = cv2.erode(old, CLEARANCE), cv2.erode(new, CLEARANCE)
    if _unsupported(delta, combined, CLEARANCE):
        return "pinch"
    for a, b in np.float64(ports):
        # Require a path *through this mouth*. A different arm of a loop
        # must not make a disconnected neck look reachable.
        diameter = int(np.clip(np.linalg.norm(a - b) * 0.5, 30, 144))
        ends = np.int32(np.rint([a, b])) - origin
        x, y = np.maximum(ends.min(axis=0) - diameter, 0)
        u, v = ends.max(axis=0) + diameter + 1
        sl = np.s_[y:v, x:u]
        face = np.zeros_like(old[sl], order="C")
        cv2.line(face, *(ends - [x, y]), 1, diameter)
        _, routes = cv2.connectedComponents(combined[sl] & face, connectivity=4)
        old_labels = np.unique(routes[upstream[sl] != 0])
        new_labels = np.unique(routes[inner[sl] != 0])
        if not np.intersect1d(old_labels[old_labels != 0], new_labels).size:
            return "pinch"
    return None


def expansion(before, after):
    """Coarse plan edit with unknown junction degree. Preserve the existing blocks.

    A focus vote can propose several connected branches. Require each material
    new core to inherit a street connection even after a one-cell erosion.
    """
    old, new = np.uint8(before != 0), np.uint8(after != 0)
    if old.shape != new.shape or (old > new).any():
        return "mixed"
    for kernel in (None, NEIGHBORS):
        base = old if kernel is None else cv2.erode(old, kernel)
        proposed = new if kernel is None else cv2.erode(new, kernel)
        n, labels = cv2.connectedComponents(proposed, connectivity=4)
        if np.unique(labels[base != 0]).size != n - 1:
            return "detached" if kernel is None else "pinch"
        if kernel is not None and (
            not ((proposed != 0) & (old == 0)).any() or _unsupported(new - old, proposed, kernel)
        ):
            return "pinch"
    if not _nested(_outside(old), _outside(new), 8, splits=old.size):
        return "island"
    return None
