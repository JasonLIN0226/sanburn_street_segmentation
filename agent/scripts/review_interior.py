"""Offline comparison on an aligned human review grid. No model, credentials or network."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.audit_self_review import disk
from scripts.compare_profiles import project
from streetops.evaluation import DEFAULT_REVIEW_PX, measures, ratio
from streetops.masks import binary, digest, load_mask, validate_size


def bounds(shape, edge_pct=10):
    """Half-open rectangle. Exclude the stated percentage independently on each side."""
    if not 0 <= edge_pct < 50:
        raise ValueError("Edge exclusion must be in [0, 50)")
    h, w = shape
    dx, dy = round(w * edge_pct / 100), round(h * edge_pct / 100)
    if 2 * dx >= w or 2 * dy >= h:
        raise ValueError("Empty interior")
    return dx, dy, w - dx, h - dy


def compare(
    predicted, reviewed, native_wh, *, edge_pct=10, tolerance=DEFAULT_REVIEW_PX, before=None
):
    """Compare *already aligned* masks. Distance is to the opposite street, in source pixels.

    Return a compact region plus signed differences for inspection. Cropping before
    dilation keeps even a perfect prediction in the excluded band out of the score.
    """
    if type(tolerance) is not int or not 0 <= tolerance <= 256:
        raise ValueError("Expected integer tolerance in source pixels")
    if predicted.shape != reviewed.shape or (before is not None and before.shape != reviewed.shape):
        raise ValueError("Expected aligned review grids")
    validate_size(*native_wh)
    p, r = binary(predicted), binary(reviewed)
    h, w = r.shape
    if abs(h - native_wh[1] * w / native_wh[0]) > 1:
        raise ValueError("Distorted review grid")
    box = bounds(r.shape, edge_pct)
    left, top, right, bottom = box
    data = np.s_[top:bottom, left:right]
    kernel = disk(native_wh, r.shape, tolerance)
    p, r = p[data], r[data]

    def expand(mask):
        return (
            cv2.dilate(mask.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            != 0
        )

    missing, extra = r & ~expand(p), p & ~expand(r)
    tp = int(np.count_nonzero(p & r))
    fp = int(np.count_nonzero(p)) - tp
    fn = int(np.count_nonzero(r)) - tp
    standard = measures(tp, fp, fn, p.size - tp - fp - fn)
    missed, added = int(missing.sum()), int(extra.sum())
    result = dict(
        grid_wh=[w, h],
        interior_ltrb=list(box),
        edge_pct=edge_pct,
        tolerance_px=tolerance,
        reviewed=tp + fn,
        predicted=tp + fp,
        raw_missed=fn,
        raw_extra=fp,
        iou=standard["iou"],
        missed=missed,
        extra=added,
        miss_rate=ratio(missed, tp + fn),
        extra_rate=ratio(added, tp + fp),
    )
    if before is not None:
        original = binary(before)[data]
        plus, minus = r & ~original, original & ~r
        result["review_edits"] = dict(
            added=int(plus.sum()),
            added_kept=int((plus & p).sum()),
            deleted=int(minus.sum()),
            deleted_repainted=int((minus & p).sum()),
            added_missed_beyond=int((plus & missing).sum()),
            deleted_repainted_beyond=int((minus & extra).sum()),
        )
    return result, extra.astype(np.int8) - missing.astype(np.int8)


def review_regions(deltas, native_wh, grid_shape, edge_pct=10):
    """Group nearby residuals for visual inspection. A region is not a street count.

    Inputs are the signed *cropped* arrays returned by compare on the same sheet.
    The union defines common locations. Count original cells only, including singletons.
    """
    left, top, right, bottom = bounds(grid_shape, edge_pct)
    if not deltas or any(
        d.shape != (bottom - top, right - left) or not np.isin(d, (-1, 0, 1)).all()
        for d in deltas.values()
    ):
        raise ValueError("Expected aligned signed differences")
    mask = np.logical_or.reduce([d != 0 for d in deltas.values()])
    merged = cv2.dilate(mask.astype(np.uint8), disk(native_wh, grid_shape, 20))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    regions = []
    for index, row in enumerate(stats[1:], start=1):
        x, y, w, h = map(int, row[:4])
        window = np.s_[y : y + h, x : x + w]
        inside = labels[window] == index
        regions.append(
            dict(
                box=[left + x, top + y, left + x + w, top + y + h],
                size=int((mask[window] & inside).sum()),
                counts={
                    arm: [int(((d[window] == sign) & inside).sum()) for sign in (-1, 1)]
                    for arm, d in deltas.items()
                },
            )
        )
    return sorted(regions, key=lambda v: (-v["size"], v["box"][1], v["box"][0]))


def check_sites(prediction, sites, edge_pct=10):
    """Use designated source boxes only. A multi-box location counts once."""
    p = binary(prediction)
    left, top, right, bottom = bounds(p.shape, edge_pct)
    counts = {}
    seen = set()
    for site in sites:
        category = site["category"]
        uid = (category, site["identifier"])
        if uid in seen or not site["boxes"]:
            raise ValueError("Duplicate or empty site")
        seen.add(uid)
        boxes = site["boxes"]
        valid = True
        cells = pixels = 0
        for j, (x, y, u, v) in enumerate(boxes):
            if not all(type(n) is int for n in (x, y, u, v)) or not (
                0 <= x < u <= p.shape[1] and 0 <= y < v <= p.shape[0]
            ):
                raise ValueError("Invalid site")
            if any(
                max(x, x0) < min(u, u0) and max(y, y0) < min(v, v0) for x0, y0, u0, v0 in boxes[:j]
            ):
                raise ValueError("Overlapping boxes within one site")
            valid &= left <= x and top <= y and u <= right and v <= bottom
            cells += (u - x) * (v - y)
            pixels += int(p[y:v, x:u].sum())
        if valid:
            a = counts.setdefault(category, dict(sites=0, any_overlap=0, hits=0))
            a["sites"] += 1
            a["any_overlap"] += int(pixels > 0)
            a["hits"] += int(10 * pixels >= cells)
    return counts


def evaluate(
    source,
    review,
    prediction,
    *,
    before=None,
    sites=None,
    buildings=None,
    edge_pct=10,
    tolerance=DEFAULT_REVIEW_PX,
):
    with Image.open(source) as img:
        native = img.size
    p = load_mask(prediction)
    if p.shape[::-1] != native:
        raise ValueError("Draft must have the exact source size")
    r = load_mask(review)
    old = load_mask(before) if before else None
    out, _ = compare(
        project(p, r.shape), r, native, edge_pct=edge_pct, tolerance=tolerance, before=old
    )
    out.update(
        source_sha256=digest(source),
        review_sha256=digest(review),
        prediction_sha256=digest(prediction),
    )
    if before:
        out["before_sha256"] = digest(before)
    if sites:
        out["sites_sha256"] = digest(sites)
        spec = json.loads(sites.read_bytes())
        if spec["source_sha256"] != out["source_sha256"] or list(native) != spec["native"]:
            raise ValueError("Sites do not belong to this source")
        out["site_checks"] = check_sites(p, spec["sites"], edge_pct)
    if buildings:
        # Only an independently supplied footprint can define a building-area denominator.
        out["buildings_sha256"] = digest(buildings)
        truth = load_mask(buildings)
        if truth.shape != p.shape:
            raise ValueError("Building labels must be native")
        left, top, right, bottom = bounds(p.shape, edge_pct)
        truth = truth[top:bottom, left:right]
        overlap = int((p[top:bottom, left:right] & truth).sum())
        total = int(truth.sum())
        out["building_area"] = dict(
            building_px=total, overlap_px=overlap, fraction=ratio(overlap, total)
        )
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for path in ("source", "review", "prediction"):
        cli.add_argument(path, type=Path)
    cli.add_argument("--before", type=Path, help="Pre-edit mask on the review grid")
    cli.add_argument("--sites", type=Path, help="Source-bound spot checks in native coordinates")
    cli.add_argument("--buildings", type=Path, help="Optional independent native building mask")
    cli.add_argument("--edge-pct", type=float, default=10)
    cli.add_argument("--tolerance", type=int, default=DEFAULT_REVIEW_PX)
    print(json.dumps(evaluate(**vars(cli.parse_args())), indent=2, allow_nan=False))
