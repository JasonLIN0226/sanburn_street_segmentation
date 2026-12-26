"""Offline sensitivity check for native streets with documented terminal extensions.

The exclusion is a function of the frozen reference alone. No prediction, model,
or sheet-specific exception participates in its construction.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.grade_reference import checked_file, reference_index, reference_mask
from scripts.review_interior import compare
from streetops.contracts import native_pairs
from streetops.evaluation import ratio
from streetops.masks import binary, load_mask

INVENTORY_INDEX = "5848189f6a9282a08b8e328e514ae828b694b6b9316098c333db63788e289877"
SHARED = np.iinfo(np.uint16).max


def reference_roads(archive, entry, *, expected=INVENTORY_INDEX):
    """Bind the annotation provenance to the exact GT source and rendered mask."""
    manifest = json.loads(checked_file(archive, "manifest.json", expected).read_bytes())
    (record,) = (s for s in manifest["sheets_data"] if s["key"] == entry["key"])
    hashes = record["sha256"]
    if hashes["mask.png"] != entry["sha256"] or hashes["scan.jpg"] != entry["source_sha256"]:
        raise ValueError("Different annotation source or mask")
    path = checked_file(archive, Path(entry["key"]) / "inventory.json", hashes["inventory.json"])
    return json.loads(path.read_bytes())["roads"]


def _outward(quad, size):
    # In ring order, the middle edge closes the exit. Both banks must head
    # toward the same outer margin. The 5% test locates the cap only.
    if not cv2.isContourConvex(quad):
        return False
    for axis, extent in enumerate(size):
        for depth in (quad[:, axis], extent - quad[:, axis]):
            a, b, c, d = depth
            if a > b and d > c and max(b, c) <= extent * 0.05:
                return True
    return False


def _extensions(road, size, *, tentative=False):
    ring = [tuple(p) for p in road["polygon"]]
    n = len(ring)
    fixed = set(road["fixed_edges"])
    for exit_ in road["exits"]:
        points = native_pairs(exit_["evidence"], (0, 0, size[0] + 1, size[1] + 1))
        # Require both last supports and both cap vertices in the exit record,
        # corroborated by three consecutive fixed edges. Leave ambiguity scored.
        verified, short = [], []
        for i in sorted(fixed):
            if (i - 1) % n not in fixed or (i + 1) % n not in fixed:
                continue
            quad = [ring[(i + k) % n] for k in (-1, 0, 1, 2)]
            if not set(quad[1:3]) <= points or not _outward(np.int32(quad), size):
                continue
            if len(points) == 4 and set(quad) == points:
                verified.append(quad)
            elif tentative:
                # The outlet is explicit but its inner support pair is uncertain.
                # Flag only short, roughly parallel ends for inspection. These
                # pixels remain in every score, even when flagged.
                a, b, c, d = np.float64(quad)
                width, inside = np.linalg.norm(c - b), np.linalg.norm(d - a)
                if max(np.linalg.norm(a - b), np.linalg.norm(c - d)) <= width and max(
                    width, inside
                ) <= 2 * min(width, inside):
                    short.append(quad)
        if tentative:
            if not verified and len(short) == 1:
                yield short[0]
        elif len(verified) == 1:
            yield verified[0]


def _paint(points, size):
    # Inventory vertices can be on the outer boundary x=W or y=H. Clip
    # raster storage, leaving the original vectors and their bearings intact.
    p = np.int32(points)
    x, y, w, h = cv2.boundingRect(p)
    w, h = min(w, size[0] - x), min(h, size[1] - y)
    mask = np.zeros((h, w), np.uint8)
    if mask.size:
        cv2.fillPoly(mask, [p], 1, offset=(-x, -y))
    return np.s_[y : y + h, x : x + w], mask.astype(bool)


def support(truth, roads):
    """Ownership is only for per-polygon recall and protecting overlapping roads."""
    gt = binary(truth)
    h, w = gt.shape
    if len(roads) >= SHARED:
        raise ValueError("Too many reference roads")
    owner = np.zeros(gt.shape, np.uint16)
    caps = []
    for number, road in enumerate(roads, 1):
        points = road["polygon"]
        if len(points) < 3 or not all(0 <= x <= w and 0 <= y <= h for x, y in points):
            raise ValueError("Invalid reference polygon")
        window, inside = _paint(points, (w, h))
        local = owner[window]
        local[inside] = np.where(local[inside] == 0, number, SHARED)
        caps.extend((number, q) for q in _extensions(road, (w, h)))
    owner[~gt] = 0
    owner[owner == SHARED] = 0
    void = np.zeros(gt.shape, bool)
    applied = 0
    for number, quad in caps:
        window, inside = _paint(quad, (w, h))
        part = inside & (owner[window] == number)
        applied += int(part.any())
        void[window] |= part
    owner[void] = 0
    info = dict(
        exits=sum(len(r["exits"]) for r in roads),
        verified=len(caps),
        applied=applied,
        ignored=int(void.sum()),
        total=gt.size,
        gt_pixels=int(gt.sum()),
        exclusive=int(np.count_nonzero(owner)),
    )
    return void, owner, info


def flagged_ends(roads, owner):
    """Secondary diagnostic only. Never use it to remove additional errors."""
    size = owner.shape[::-1]
    flags = np.zeros_like(owner, dtype=bool)
    count = 0
    for number, road in enumerate(roads, 1):
        for quad in _extensions(road, size, tentative=True):
            window, inside = _paint(quad, size)
            local = inside & (owner[window] == number)
            flags[window] |= local
            count += int(local.any())
    return flags, count


def _metrics(p, g, diff):
    ref = int(g.sum())
    pred = int(p.sum())
    tp = int((p & g).sum())
    missed, extra = int((diff < 0).sum()), int((diff > 0).sum())
    recall, precision = ratio(ref - missed, ref), ratio(pred - extra, pred)
    f1 = None
    if ref:
        f1 = (2 * recall * precision / (recall + precision)) if precision and recall else 0.0
    return dict(
        reviewed=ref,
        predicted=pred,
        raw_missed=ref - tp,
        raw_extra=pred - tp,
        iou=ratio(tp, ref + pred - tp) if ref else None,
        missed=missed,
        extra=extra,
        miss_rate=ratio(missed, ref),
        extra_rate=ratio(extra, pred),
        tolerant_f1=f1,
        empty_false_alarm=bool(pred) if not ref else None,
    )


def evaluate(prediction, truth, void, owner, roads, *, tolerance=15):
    """Match in the full image first, then omit uncertain cells from the counts.

    The same native tolerance crosses the perimeter of a void. No new artificial
    boundary can turn a near match into an error. All off-street spill stays scored.
    """
    p, gt, v = map(binary, (prediction, truth, void))
    if not (p.shape == gt.shape == v.shape == owner.shape) or np.any(v & ~gt):
        raise ValueError("Expected aligned masks and street-only exclusions")
    if np.any(owner > len(roads)) or np.any((owner != 0) & (~gt | v)):
        raise ValueError("Invalid exclusive reference pixels")
    _, delta = compare(p, gt, gt.shape[::-1], edge_pct=0, tolerance=tolerance)
    full = _metrics(p, gt, delta)
    delta[v] = 0
    scored = _metrics(p & ~v, gt & ~v, delta)
    counts = np.bincount(owner[owner > 0], minlength=len(roads) + 1)
    missing = np.bincount(owner[delta < 0], minlength=len(roads) + 1)
    links = [
        dict(
            id=r["id"],
            pixels=int(counts[i]),
            missed=int(missing[i]),
            coverage=ratio(int(counts[i] - missing[i]), int(counts[i])),
        )
        for i, r in enumerate(roads, 1)
    ]
    return dict(full=full, supported=scored, roads=links, tolerance_px=tolerance), delta


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reference", type=Path)
    cli.add_argument("annotation_archive", type=Path)
    cli.add_argument("draft", type=Path, help="Verified first revision directory")
    args = cli.parse_args()
    manifest = json.loads((args.draft / "manifest.json").read_bytes())
    if manifest["format"] != "streetops/v1" or manifest["revision"] != 1:
        raise ValueError("Expected a first draft")
    entry = reference_index(args.reference)[manifest["source_sha256"]]
    gt = reference_mask(args.reference, entry)
    roads = reference_roads(args.annotation_archive, entry)
    void, owner, info = support(gt, roads)
    pred = load_mask(checked_file(args.draft, "mask.png", manifest["files"]["mask.png"]))
    values, delta = evaluate(pred, gt, void, owner, roads)
    flags, count = flagged_ends(roads, owner)
    info.update(flagged_ends=count, scored_misses_on_flagged_ends=int((delta[flags] < 0).sum()))
    print(json.dumps(dict(values, support=info), allow_nan=False))


if __name__ == "__main__":
    main()
