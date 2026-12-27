"""An optional road-surface convention for clear, continuous printed ink.

The original geometric proposal remains attached to the draft. This transform only removes
foreground pixels on dark strokes; it must never be used to invent streets or close gaps.
"""

import cv2
import numpy as np

RING = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))


def topology(mask):
    """For 8-connected foreground count regions and enclosed holes."""
    _, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return (0, 0)
    regions = int(np.count_nonzero(hierarchy[0, :, 3] == -1))
    return regions, len(hierarchy[0]) - regions


def trim_contiguous(out, eligible):
    """Delete non-neighboring simple boundary pixels in four phases, rechecking each phase.

    The remaining foreground is a single 8-neighbor arc with at least three neighbors.
    The background includes a cardinal neighbor and stays 4-connected around the ring.
    """
    y, x = eligible.nonzero()
    removed = 0
    for row, col in ((0, 0), (1, 1), (0, 1), (1, 0)):
        selected = (y % 2 == row) & (x % 2 == col)
        a, b = y[selected], x[selected]
        if not len(a):
            continue
        ring = np.stack([out[a + dy, b + dx] > 0 for dy, dx in RING])
        transitions = np.sum(ring != np.roll(ring, 1, axis=0), axis=0)
        safe = (transitions == 2) & (ring.sum(axis=0) >= 3) & (~np.all(ring[::2], axis=0))
        out[a[safe], b[safe]] = 0
        removed += int(safe.sum())
    return removed


def inner_surface(image, mask, inventory, check=lambda: None, *, locked=(), strict=False):
    """Keep exit caps, inferred edges, narrow lanes and blank paper fixed."""
    check()
    gray = np.asarray(image.convert("L"))
    if (
        mask.dtype != np.uint8
        or mask.shape != gray.shape
        or not np.all((mask == 0) | (mask == 255))
    ):
        raise ValueError("Expected aligned binary 8-bit mask in 0/255")
    before = topology(mask)
    allow = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((13, 13), np.uint8))
    allow[:5] = allow[-5:] = 0
    allow[:, :5] = allow[:, -5:] = 0
    for road in inventory["roads"]:
        ring = road["polygon"]
        for edge in road["fixed_edges"]:
            cv2.line(allow, ring[edge], ring[(edge + 1) % len(ring)], 0, 11)
        for e in road["exits"]:
            if ends := e.get("endpoints"):
                cv2.line(allow, *ends, 0, 11)
    if strict:
        from .topology import decks, protected_ports

        for ends in protected_ports(inventory["roads"]):
            cv2.line(allow, *ends, 0, 11)
        for deck in decks(inventory["roads"], explicit=True):
            polygon = np.int32(deck)
            cv2.fillPoly(allow, [polygon], 0)
            cv2.polylines(allow, [polygon], True, 0, 11)
    # Preserve reviewed deltas and their contact necks. A later cosmetic trim
    # must not undo an approved junction or widen a building cut.
    for ring in locked:
        polygon = np.int32(ring)
        cv2.fillPoly(allow, [polygon], 0)
        cv2.polylines(allow, [polygon], True, 0, 15)
    cv2.bitwise_and(allow, cv2.compare(gray, 100, cv2.CMP_LT), dst=allow)
    out = mask.copy()
    passes = []
    for _ in range(3):
        check()
        edge = cv2.subtract(out, cv2.erode(out, np.ones((3, 3), np.uint8)))
        cv2.bitwise_and(edge, allow, dst=edge)
        edge //= 255
        support = cv2.boxFilter(edge, -1, (3, 3), normalize=False)
        removed = trim_contiguous(out, (edge > 0) & (support >= 3))
        passes.append(removed)
        if removed == 0:
            break
    after = topology(out)
    info = {
        "rule": "inner-bank-v1",
        "passes_px": passes,
        "removed_px": sum(passes),
        "before_components_holes": list(before),
        "after_components_holes": list(after),
        "fallback": before != after,
    }
    if locked:
        info["protected_edits"] = len(locked)
    if before != after:
        info["removed_px"] = 0
        return mask, info
    return out, info
