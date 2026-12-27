"""Grade polygons AFTER inference on one shared pre-edit omission map."""

import cv2
import numpy as np

from scripts.audit_self_review import disk
from scripts.score_interior import _sides
from streetops.render import _simple_change


def _raster(ring, size):
    """Reject malformed proposals, record them separately and give them no credit."""
    try:
        points = np.asarray(ring)
    except (TypeError, ValueError, OverflowError):
        return
    if (
        points.ndim != 2
        or points.shape[1] != 2
        or not 3 <= len(points) <= 384
        or points.dtype.kind not in "ui"
        or points.min() < 0
        or np.any(points.max(0) >= size)
    ):
        return
    pts = np.int32(points)
    if (
        len(np.unique(pts, axis=0)) != len(pts)
        or not cv2.contourArea(pts)
        or not _simple_change(pts, pts, range(len(pts)))
    ):
        return
    x, y, w, h = cv2.boundingRect(pts)
    dst = np.zeros((h, w), np.uint8)
    cv2.fillPoly(dst, [pts - np.int32([x, y])], 1)
    return np.s_[y : y + h, x : x + w], dst.astype(bool)


def score_candidates(before, truth, void, missed, owner, coverage, rings, *, accepted=()):
    """Measure reach, proposal burden and per-road completeness without rewarding large ROIs.

    before and missed are the fixed draft and its precomputed native tolerant misses.
    Each ring consists of native x,y vertices. Only add operations are eligible.
    Accepted indices report proposal opportunity, independent of final rendering.
    """
    if before.ndim != 2 or any(
        t.dtype != np.bool_ or t.shape != before.shape for t in (before, truth, void, missed)
    ):
        raise ValueError("Expected four aligned native boolean arrays")
    if (owner is None and len(coverage)) or (
        owner is not None
        and (
            owner.shape != before.shape
            or owner.dtype.kind not in "iu"
            or owner.min() < 0
            or owner.max() > len(coverage)
        )
    ):
        raise ValueError("Street IDs must match the reference segments")
    if np.any(missed & (before | ~truth | void)):
        raise ValueError("Misses must belong to the unpainted, scored reference")
    accepted = set(accepted)
    if not accepted <= set(range(len(rings))):
        raise ValueError("Unknown proposal")
    h, w = before.shape
    sy, sx = _sides(h), _sides(w)
    y, x = np.nonzero(missed)
    weights = np.minimum(sy[y], sx[x])
    ids = owner[y, x] if owner is not None else np.zeros(len(x), np.uint8)

    def mass(points):
        return np.bincount(
            ids[points].astype(np.intp), weights=weights[points], minlength=len(coverage) + 1
        )

    totals = mass(slice(None))
    best = np.zeros_like(totals)
    union = np.zeros_like(before)
    applied = np.zeros_like(weights, bool)
    outputs = []
    extra = area = 0.0
    for i, ring in enumerate(rings):
        data = _raster(ring, (w, h))
        if data is None:
            outputs.append(None)
            continue
        roi, filled = data
        a, b = roi
        points = (x >= b.start) & (x < b.stop) & (y >= a.start) & (y < a.stop)
        points[points] = filled[y[points] - a.start, x[points] - b.start]
        if i in accepted:
            applied |= points
        local = mass(points)
        best = np.maximum(best, local)
        add = filled & ~before[roi] & ~void[roi]
        v, u = np.nonzero(add)
        weight = np.minimum(sy[v + a.start], sx[u + b.start])
        fresh = ~union[roi][v, u]
        total = float(weight.sum())
        area += float(weight[fresh].sum())
        union[roi] |= filled
        risk = 0.0
        if len(u):
            top = max(0, a.start - 15)
            left = max(0, b.start - 15)
            window = truth[top : a.stop + 15, left : b.stop + 15]
            near = cv2.dilate(
                np.uint8(window),
                disk((w, h), (h, w), 15),
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            off = near[v + a.start - top, u + b.start - left] == 0
            extra += float(weight[fresh & off].sum())
            risk = float(weight[off].sum())
        outputs.append(dict(matched=float(weights[points].sum()), new=total, risk=risk))
    found = union[y, x]
    by_street = mass(found)
    weak = []
    for i, c in enumerate(coverage, 1):
        if c is None or c >= 0.9:
            continue
        if not totals[i]:
            raise ValueError("No missed weight on an under-covered reference street")
        weak.append(
            dict(
                index=i - 1,
                total=float(totals[i]),
                union=float(by_street[i]),
                single=float(best[i]),
            )
        )
    return dict(
        total=float(weights.sum()),
        matched=float(weights[found].sum()),
        accepted=float(weights[applied].sum()),
        new=area,
        risk=extra,
        weak=weak,
        items=outputs,
    )


def opportunity_summary(items):
    """Pool native area, never average ratios over tiny and empty denominators."""
    weak = [v for item in items for v in item["weak"]]
    values = [v for item in items for v in item["items"]]
    out = {k: sum(q[k] for q in items) for k in ("total", "matched", "accepted", "new", "risk")}
    total, hit, area = out["total"], out["matched"], out["new"]
    out.update(
        count=len(values),
        invalid=values.count(None),
        weak=len(weak),
        touched=sum(v["union"] > 0 for v in weak),
        half=sum(v["single"] >= 0.5 * v["total"] for v in weak),
        near_full=sum(v["single"] >= 0.9 * v["total"] for v in weak),
        recall=hit / total if total else None,
        precision=hit / area if area else None,
        f1=2 * hit / (area + total) if area + total else None,
    )
    return out
