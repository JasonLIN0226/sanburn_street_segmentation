"""Offline inspection of substantial interior errors on a native, labelled sheet.

Apply the same signed tolerance as grade_exits, then group substantial remaining
components. A minor street is still a legitimate street for precision. Removing
it from recall must never license painting a neighbouring building.
"""

import re

import cv2
import numpy as np

from scripts.score_interior import _sides

_MINOR = re.compile(r"\b(?:alley(?:s)?|lanes?|passages?|driveways?)\b", re.I)
_THROUGH = re.compile(r"\b(?:streets?|st\.?|avenue|ave\.?|road|rd\.?|broadway|boulevard)\b", re.I)
_SAMPLE = 4


def reference_scope(owner, roads):
    """Use only exclusive GT pixels. Estimate a typical bank separation per map.

    On a long rectangle of width w, the 90th percentile of the distance to
    the edge is 0.45 w. The upper quartile across segments reduces sensitivity
    to how many side lanes have been annotated. This is a scale proxy only.
    """
    if (
        owner.ndim != 2
        or owner.dtype.kind not in "ui"
        or owner.min(initial=0) < 0
        or owner.max(initial=0) > len(roads)
    ):
        raise ValueError("Invalid reference ownership")
    grid = np.ascontiguousarray(owner[_SAMPLE // 2 :: _SAMPLE, _SAMPLE // 2 :: _SAMPLE])
    sampled = grid > 0
    padded = np.pad(sampled.astype(np.uint8), 1)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    # Sort the occupied pixels once, without rescanning the image per street.
    ids = grid[sampled].astype(np.intp)
    ordered = distance[sampled][np.argsort(ids, kind="stable")]
    counts = np.bincount(ids, minlength=len(roads) + 1)
    spans = np.split(ordered, counts.cumsum()[:-1])[1:]
    widths = [float(np.percentile(span, 90) * _SAMPLE / 0.45) if span.size else 0 for span in spans]
    scale = float(np.percentile([v for v in widths if v], 75)) if ids.size else None
    rows = []
    for i, (road, width) in enumerate(zip(roads, widths, strict=True), 1):
        name = road.get("name", "")
        area = int(counts[i]) * _SAMPLE**2
        # Never demote a named through street on width alone. A side access
        # can carry a street name as an address (e.g. "alley off Park St").
        reason = None
        if _MINOR.search(name):
            reason = "side_access"
        elif (
            scale
            and 0 < width < 0.60 * scale
            and area < 4 * width * scale
            and not _THROUGH.search(name)
        ):
            reason = "short_narrow"
        rows.append(dict(id=i, width=width, reason=reason))
    return dict(width=scale, segments=rows)


def major_event(area, radius, width):
    """A patch as large as a typical intersection with sufficient inward depth."""
    return bool(area >= width**2 and 2 * radius >= width / 3)


def _parts(binary, width):
    """Retain deep patches. Thin long seams cannot qualify on length alone."""
    bounds = cv2.connectedComponentsWithStats(binary, connectivity=8)
    _, labels, stats, _ = bounds
    events = []
    for k in np.flatnonzero(stats[:, 4] >= width * width / 4):
        if k == 0:
            continue
        x, y, w, h, area = map(int, stats[k])
        if min(w, h) < width / 6:
            continue
        local = labels[y : y + h, x : x + w] == k
        radius = cv2.distanceTransform(np.pad(np.uint8(local), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        v, u = np.unravel_index(radius.argmax(), radius.shape)
        depth = float(radius[v, u])
        if depth < width / 12:
            continue
        events.append(
            dict(
                box=[x, y, x + w, y + h],
                area=area,
                # One typical junction footprint, with a throat wide enough
                # to distinguish it from a seam or a small side passage.
                major=major_event(area, depth, width),
                radius=depth,
                center=[int(x + u), int(y + v)],
                label=int(k),
            )
        )
    return sorted(events, key=lambda q: -q["area"]), labels


def material_errors(delta, owner, scope, *, collect=None):
    """Group interior errors. Call collect with each exact component for local audits.

    delta is the signed 15-pixel result of grade_exits.evaluate, with the
    reference's verified exit exemptions already applied. Outer 5% is not used
    to declare a gross event. The existing continuous full scores are separate.
    Report the full screening set and the higher-priority major subset.
    Shared junction pixels have owner=0 and remain eligible for error detection.
    """
    if (
        delta.ndim != 2
        or not np.issubdtype(delta.dtype, np.signedinteger)
        or delta.shape != owner.shape
        or owner.dtype.kind not in "ui"
        or owner.min(initial=0) < 0
        or owner.max(initial=0) > len(scope["segments"])
    ):
        raise ValueError("Misaligned signed errors or ownership")
    minor = np.array([False] + [v["reason"] is not None for v in scope["segments"]])
    h, w = owner.shape
    # On blank references, use a sheet-relative fallback and retain any
    # foreground separately in the ordinary blank-sheet guard.
    scale = scope["width"] or 0.04 * min(h, w)
    x = _sides(w) >= 1
    y = _sides(h) >= 1
    report = {}
    for tag, sign in (("extra", 1), ("miss", -1)):
        hit = np.uint8(delta > 0 if sign > 0 else delta < 0)
        hit[:, ~x] = 0
        hit[~y] = 0
        if sign < 0:
            for start in range(0, h, 256):
                sl = slice(start, start + 256)
                hit[sl][minor[owner[sl]]] = 0
        events, labels = _parts(hit, scale)
        for event in events:
            idx = event.pop("label")
            if collect:
                a, b, c, d = event["box"]
                collect(tag, event, labels[b:d, a:c] == idx)
        report[tag] = events
        del labels, hit
    return report


def attribute(tag, box, pixels, steps, tolerance=15):
    """Measure a final region at each ordered mask and trace its last transition.

    Counters describe persistence of this error at these same coordinates.
    They do not estimate all errors introduced or repaired elsewhere on the sheet.
    """
    if tag not in ("extra", "miss") or tolerance < 0:
        raise ValueError("Unknown comparison")
    x, y, u, v = box
    if pixels.shape != (v - y, u - x) or pixels.dtype != np.bool_ or not pixels.any():
        raise ValueError("Expected a valid error region")
    pad = tolerance if tag == "miss" else 0
    left, top = max(0, x - pad), max(0, y - pad)
    yy, xx = np.nonzero(pixels)
    previous = np.zeros(len(xx), bool)
    first = np.full(len(xx), -1, np.int32)
    last = first.copy()
    report = []
    offset = np.arange(-pad, pad + 1)
    disk = np.uint8(offset[:, None] ** 2 + offset[None, :] ** 2 <= pad**2)
    for i, (name, mask) in enumerate(steps):
        if mask.ndim != 2 or not (0 <= x < u <= mask.shape[1] and 0 <= y < v <= mask.shape[0]):
            raise ValueError("Stage does not cover this reference region")
        region = np.uint8(mask[top : v + pad, left : u + pad] != 0)
        if tag == "miss":
            region = cv2.dilate(region, disk, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        present = region[yy + y - top, xx + x - left] != 0
        wrong = present if tag == "extra" else ~present
        first[wrong & (first < 0)] = i
        last[wrong & ~previous] = i
        report.append(
            dict(
                stage=name,
                wrong=int(wrong.sum()),
                added=int((wrong & ~previous).sum()),
                removed=int((~wrong & previous).sum()),
            )
        )
        previous = wrong
    if not report or not previous.all():
        raise ValueError("The final mask cannot reproduce the audited event")
    for i, item in enumerate(report):
        item.update(first=int((first == i).sum()), last=int((last == i).sum()))
    return report


def stage_totals(truth, void, owner, scope, steps, *, tolerance=15):
    """Count all interior transitions, even when later stages repair them.

    Match at native resolution before applying the hard interior window. Minor
    omissions are excluded, spill beyond *any* valid street remains an error.
    """
    from scripts.audit_self_review import disk

    if (
        truth.dtype != np.bool_
        or void.dtype != np.bool_
        or owner.ndim != 2
        or truth.shape != void.shape
        or truth.shape != owner.shape
        or owner.dtype.kind not in "ui"
        or owner.min(initial=0) < 0
        or owner.max(initial=0) > len(scope["segments"])
        or (void & ~truth).any()
        or not 0 <= tolerance <= 256
    ):
        raise ValueError("Misaligned reference")
    kernel = disk(truth.shape[::-1], truth.shape, tolerance)
    interior = (_sides(truth.shape[0])[:, None] >= 1) & (_sides(truth.shape[1]) >= 1)
    minor = np.array([False] + [r["reason"] is not None for r in scope["segments"]])
    required = interior & truth & ~void
    for a in range(0, len(owner), 256):
        sl = slice(a, a + 256)
        required[sl] &= ~minor[owner[sl]]
    exterior = interior & (cv2.dilate(truth.view(np.uint8), kernel) == 0)
    previous = {}
    rows = []
    for stage, mask in steps:
        if mask.shape != truth.shape or mask.dtype not in (np.bool_, np.uint8):
            raise ValueError("Misaligned audit step")
        fg = mask.view(np.uint8)
        current = {"extra": exterior & (fg != 0), "miss": required & (cv2.dilate(fg, kernel) == 0)}
        row = {"stage": stage}
        for kind, now in current.items():
            old = previous.get(kind)
            row[kind] = dict(
                area=int(now.sum()),
                introduced=int((now & ~old).sum()) if old is not None else int(now.sum()),
                repaired=int((old & ~now).sum()) if old is not None else 0,
            )
        previous = current
        rows.append(row)
    return rows
