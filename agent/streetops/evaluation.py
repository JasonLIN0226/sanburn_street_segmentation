"""Reproducible outcome graders. No inference or network calls in this module."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

import cv2
import numpy as np

from .masks import binary, digest, load_mask

SOURCES = (
    "blind",
    "manual_legacy",
    "assisted",
    "adjudicated_empty",
    "replay",
    "synthetic",
)


def ratio(a, b):
    return float(a / b) if b else None


def measures(tp: int, fp: int, fn: int, tn: int) -> dict:
    total = tp + fp + fn + tn
    reference = tp + fn
    predicted = tp + fp
    agree_expected = reference * predicted + (total - reference) * (total - predicted)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "iou": ratio(tp, tp + fp + fn) if reference else None,
        "precision": ratio(tp, predicted),
        "recall": ratio(tp, reference),
        "dice": ratio(2 * tp, 2 * tp + fp + fn) if reference else None,
        "kappa": ratio((tp + tn) * total - agree_expected, total * total - agree_expected),
        "false_positive_fraction": ratio(fp, total),
        "missed_fraction": ratio(fn, total),
        "empty_reference": not reference,
        "empty_false_alarm": bool(fp) if not reference else None,
        "changed_pixels": fp + fn,
        "edit_fraction": ratio(fp + fn, tp + fp + fn),
    }


def _edge(m):
    m = m.astype(np.uint8)
    return m - cv2.erode(
        m, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0
    )


REVIEW_RADII = (5, 10, 15, 20)
DEFAULT_REVIEW_PX = 15


def _distances(edge, other, limit):
    """Nearest foreground up to limit, including across a strip seam."""
    halo = limit + 1
    for y in range(0, len(edge), 512):
        start, end = max(y - halo, 0), min(y + 512 + halo, len(edge))
        query = edge[y : y + 512].astype(bool, copy=False)
        if not query.any():
            continue
        target = other[start:end]
        if not target.any():
            yield y, query, np.full(query.sum(), np.inf, dtype=np.float32)
            continue
        distance = cv2.distanceTransform(
            1 - target.astype(np.uint8, copy=False), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )
        yield y, query, distance[y - start : y - start + len(query)][query]


def _within(edge, other, tolerances):
    counts = dict.fromkeys(tolerances, 0)
    for _, _, ds in _distances(edge, other, max(tolerances)):
        for k in counts:
            counts[k] += int(np.count_nonzero(ds <= k + 1e-5))
    return counts


def review_bands(predicted, reference):
    """Signed number of exceeded radii, + for surplus street, - for missing street.

    Measure each differing foreground pixel against the opposite *foreground*,
    not against its edge. Compute on the entire native grid before cropping.
    """
    if predicted.shape != reference.shape:
        raise ValueError("Native grids differ; resizing is not allowed")
    p, r = binary(predicted), binary(reference)
    levels = np.zeros_like(p, dtype=np.int8)
    for sign, a, b in ((1, p, r), (-1, r, p)):
        for y, query, ds in _distances(a & ~b, b, max(REVIEW_RADII)):
            levels[y : y + len(query)][query] = sign * np.searchsorted(REVIEW_RADII, ds - 1e-5)
    return levels


def review_counts(levels, radius):
    if type(radius) is not int or radius not in REVIEW_RADII:
        raise ValueError(f"Choose a native review radius from {REVIEW_RADII}")
    index = REVIEW_RADII.index(radius)
    fp, fn = int(np.count_nonzero(levels > index)), int(np.count_nonzero(levels < -index))
    return dict(radius_px=radius, outside_fp_px=fp, outside_fn_px=fn, outside_px=fp + fn)


def _disk_opening(mask, radius):
    """Keep only the union of radius-sized disks fully inside one kind of disagreement.

    A symmetric zero border prevents treating off-sheet pixels as extra evidence.
    Compute the erosion and dilation via exact circular distance in bounded strips.
    """
    out = np.zeros_like(mask, dtype=bool)
    pad = 2 * radius + 1
    for y in range(0, len(mask), 512):
        if not mask[y : y + 512].any():
            continue
        start = max(0, y - pad)
        part = np.pad(mask[start : y + 512 + pad].astype(np.uint8), 1)
        centers = cv2.distanceTransform(part, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) > radius + 1e-5
        if centers.any():
            distance = cv2.distanceTransform(
                (~centers).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
            )
            row = y - start + 1
            out[y : y + 512] = distance[row : row + len(out[y : y + 512]), 1:-1] <= radius + 1e-5
    return out


def review_patches(predicted, reference, radius):
    """Return contiguous candidate regions, not counts of confirmed defects or labor."""
    if type(radius) is not int or radius not in REVIEW_RADII:
        raise ValueError(f"Choose a native review radius from {REVIEW_RADII}")
    if predicted.shape != reference.shape:
        raise ValueError("Native grids differ; resizing is not allowed")
    p, r = binary(predicted), binary(reference)
    pixels = np.zeros(p.shape, np.uint8)
    stats = {}
    for tag, bit, a, b in (("fp", 1, p, r), ("fn", 2, r, p)):
        opened = _disk_opening(a & ~b, radius)
        count = int(opened.sum())
        pixels[opened] = bit
        regions = 0
        if count:
            ys = np.flatnonzero(opened.any(axis=1))
            xs = np.flatnonzero(opened.any(axis=0))
            crop = opened[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]
            regions = cv2.connectedComponents(crop.astype(np.uint8), connectivity=8)[0] - 1
        stats["patch_" + tag + "_px"] = count
        stats["patch_" + tag + "_count"] = regions
    stats["patch_count"] = stats["patch_fp_count"] + stats["patch_fn_count"]
    stats["patch_px"] = stats["patch_fp_px"] + stats["patch_fn_px"]
    return stats, pixels


def score(predicted, reference, tolerances=(2, 5, 10), anchors=(), *, review_px=None) -> dict:
    if not tolerances or any(type(t) is not int or not 0 <= t <= 256 for t in tolerances):
        raise ValueError("Expected integer boundary tolerances in [0,256]")
    if predicted.shape != reference.shape:
        raise ValueError("Native grids differ; resizing is not allowed")
    if review_px is not None:
        if type(review_px) is not int or review_px not in REVIEW_RADII:
            raise ValueError(f"Choose a native review radius from {REVIEW_RADII}")
        tolerances = sorted(set(tolerances) | set(REVIEW_RADII))
    p, r = binary(predicted), binary(reference)
    tp = int(np.count_nonzero(p & r))
    fp = int(p.sum()) - tp
    fn = int(r.sum()) - tp
    result = measures(tp, fp, fn, p.size - tp - fp - fn)
    result["size_wh"] = list(p.shape[::-1])
    if tp + fn:
        ep, er = _edge(p), _edge(r)
        npred, nref = int(ep.sum()), int(er.sum())
        hits_p = _within(ep, er, tolerances) if npred else {}
        hits_r = _within(er, ep, tolerances) if npred else {}
        for t in tolerances:
            prec = ratio(hits_p.get(t, 0), npred)
            rec = ratio(hits_r.get(t, 0), nref)
            result[f"boundary_p_{t}"] = prec
            result[f"boundary_r_{t}"] = rec
            result[f"boundary_f1_{t}"] = 2 * prec * rec / (prec + rec) if prec and rec else 0.0
    else:
        for t in tolerances:
            for metric in ("p", "r", "f1"):
                result[f"boundary_{metric}_{t}"] = None
    if review_px is not None:
        result["review"] = dict(
            **review_counts(review_bands(p, r), review_px),
            **review_patches(p, r, review_px)[0],
            boundary_f1=result[f"boundary_f1_{review_px}"],
        )
    result["topology"] = connectivity(p, r, anchors) if anchors else None
    return result


def connectivity(p, r, anchors):
    def links(mask):
        _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)

        def label(pt):
            x, y = pt
            if (
                type(x) is not int
                or type(y) is not int
                or not (0 <= x < p.shape[1] and 0 <= y < p.shape[0])
            ):
                raise ValueError("Anchor outside image")
            return int(labels[y, x])

        return [(label(a), label(b)) for a, b in anchors]

    pred, ref = links(p), links(r)
    if any(not a or not b for a, b in ref):
        raise ValueError("Both reference anchors must fall on street pixels")
    errors = {"missing": 0, "broken": 0, "merged": 0}
    for (a, b), (u, v) in zip(pred, ref, strict=True):
        if not a or not b:
            errors["missing"] += 1
        elif u == v and a != b:
            errors["broken"] += 1
        elif u != v and a == b:
            errors["merged"] += 1
    return dict(errors, pairs=len(anchors), agreement=1 - sum(errors.values()) / len(anchors))


def evaluate_pair(
    prediction: Path,
    reference: Path,
    *,
    source: str,
    sheet: str,
    scan_sha256: str,
    policy: str,
    split="dev",
    **kwargs,
) -> dict:
    if (
        source not in SOURCES
        or not sheet
        or not policy
        or len(scan_sha256) != 64
        or any(c not in "0123456789abcdef" for c in scan_sha256)
    ):
        raise ValueError("Missing or invalid reference provenance")
    if split not in ("dev", "test", "fixture") or (
        split == "test" and source not in ("blind", "adjudicated_empty")
    ):
        raise ValueError("Held-out scores require independent references")
    predicted = load_mask(prediction)
    target = load_mask(
        reference,
        positive=kwargs.pop("positive", ("st1",)),
        negative=kwargs.pop("negative", ()),
    )
    if source == "adjudicated_empty" and target.any():
        raise ValueError("Adjudicated empty map has foreground")
    return {
        "sheet": sheet,
        "source": source,
        "split": split,
        "policy": policy,
        "scan_sha256": scan_sha256,
        "prediction_sha256": digest(prediction),
        "reference_sha256": digest(reference),
        **score(predicted, target, **kwargs),
    }


def aggregate(records):
    if not records:
        raise ValueError("No scores")
    if len({(x["source"], x["policy"], x["split"]) for x in records}) != 1:
        raise ValueError("Mixing reference types, splits or policies is prohibited")
    if len({x["sheet"] for x in records}) != len(records) or len(
        {x["scan_sha256"] for x in records}
    ) != len(records):
        raise ValueError("Duplicate sheet or scan in evaluation")
    radii = {x.get("review", {}).get("radius_px") for x in records}
    if len(radii) != 1:
        raise ValueError("Mixing review radii is prohibited")
    review_px = radii.pop()
    positives = [x for x in records if not x["empty_reference"]]
    empty = [x for x in records if x["empty_reference"]]
    metrics = [
        "iou",
        "precision",
        "recall",
        "dice",
        "kappa",
        *sorted(k for k in records[0] if k.startswith("boundary_f1_")),
    ]
    macro = {}
    for name in metrics:
        values = [x[name] for x in positives if x[name] is not None]
        macro[name] = {"mean": mean(values) if values else None, "n": len(values)}
    micro = (
        measures(*(sum(r[k] for r in positives) for k in ("tp", "fp", "fn", "tn")))
        if positives
        else None
    )
    return {
        **(
            {
                "review": dict(
                    radius_px=review_px,
                    macro_boundary_f1=macro[f"boundary_f1_{review_px}"],
                    **{
                        k: sum(x["review"][k] for x in records)
                        for k in (
                            "outside_fp_px",
                            "outside_fn_px",
                            "outside_px",
                            "patch_fp_count",
                            "patch_fn_count",
                            "patch_count",
                            "patch_fp_px",
                            "patch_fn_px",
                            "patch_px",
                        )
                    },
                )
            }
            if review_px is not None
            else {}
        ),
        "sheets": len(records),
        "positive": len(positives),
        "empty": len(empty),
        "empty_false_alarm_rate": ratio(sum(r["empty_false_alarm"] for r in empty), len(empty)),
        "empty_false_positive_px": sum(r["fp"] for r in empty),
        "macro_positive": macro,
        "micro_positive": micro,
        "worst_positive": min(positives, key=lambda x: x["iou"])["sheet"] if positives else None,
    }


def evaluate_manifest(path: Path, *, review_px=None):
    """Paths are trusted local operator input. Reference files stay outside the agent."""
    cases = json.loads(path.read_text())
    records = []
    for case in cases:
        files = {k: path.parent / case[k] for k in ("prediction", "reference", "scan")}
        for key, file in files.items():
            if digest(file) != case[f"{key}_sha256"]:
                raise ValueError(f"{case['sheet']}: {key} hash mismatch")
        from PIL import Image

        with Image.open(files["scan"]) as scan:
            size = list(scan.size)
        kw = {
            k: case[k]
            for k in (
                "sheet",
                "source",
                "policy",
                "split",
                "positive",
                "negative",
                "anchors",
                "scan_sha256",
            )
            if k in case
        }
        item = evaluate_pair(files["prediction"], files["reference"], review_px=review_px, **kw)
        if item["size_wh"] != size:
            raise ValueError("Reference and scan dimensions differ")
        records.append(item)
    return {"summary": aggregate(records), "records": records}


def paired_boundary_hits(reference, masks, tolerance=5):
    """Trace recall changes on a fixed set of human edge locations.

    Points and the search disk use the full native grid, including near a crop seam.
    The first mask is the archived baseline. This is the recall side of BF1 only.
    """
    if type(tolerance) is not int or not 0 <= tolerance <= max(REVIEW_RADII):
        raise ValueError(
            f"Paired overlays expect a radius from 0 to {max(REVIEW_RADII)} native pixels"
        )
    reference = binary(reference)
    y, x = np.nonzero(_edge(reference))
    dy, dx = np.ogrid[-tolerance : tolerance + 1, -tolerance : tolerance + 1]
    disk = (dx**2 + dy**2 <= tolerance**2).astype(np.uint8)
    hits = []
    for mask in masks:
        if mask.shape != reference.shape:
            raise ValueError("Native grids differ; resizing is not allowed")
        found = cv2.dilate(_edge(binary(mask)), disk, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        hits.append(found[y, x] > 0)
    if not hits:
        raise ValueError("At least one mask required")
    return y, x, np.stack(hits)


def boundary_changes(hits):
    """Compare every row with row zero on identical reference pixels."""
    if hits.ndim != 2 or len(hits) == 0 or hits.dtype != bool:
        raise ValueError("Expected binary hits per version and reference point")
    old = hits[0]
    rows = []
    for row in hits:
        gained = int(np.count_nonzero(row & ~old))
        lost = int(np.count_nonzero(old & ~row))
        rows.append(
            dict(
                reference_px=len(row),
                retained=int(np.count_nonzero(old & row)),
                missed_by_both=int(np.count_nonzero(~old & ~row)),
                gained=gained,
                lost=lost,
                net=gained - lost,
                recall=ratio(int(row.sum()), len(row)),
            )
        )
    return rows
