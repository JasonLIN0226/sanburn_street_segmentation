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


def _within(edge, other, tolerances):
    """Exact disk inclusion counts in bounded strips with an overlap halo."""
    h, w = edge.shape
    halo = max(tolerances) + 1
    counts = dict.fromkeys(tolerances, 0)
    for y in range(0, h, 512):
        start, end = max(y - halo, 0), min(y + 512 + halo, h)
        query = edge[y : y + 512].astype(bool)
        if not query.any() or not other[start:end].any():
            continue
        distance = cv2.distanceTransform(1 - other[start:end], cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        ds = distance[y - start : y - start + len(query)][query]
        for k in counts:
            counts[k] += int(np.count_nonzero(ds <= k + 1e-5))
    return counts


def score(predicted, reference, tolerances=(2, 5, 10), anchors=()) -> dict:
    if not tolerances or any(type(t) is not int or not 0 <= t <= 256 for t in tolerances):
        raise ValueError("Expected integer boundary tolerances in [0,256]")
    if predicted.shape != reference.shape:
        raise ValueError("Native grids differ; resizing is not allowed")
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
        "sheets": len(records),
        "positive": len(positives),
        "empty": len(empty),
        "empty_false_alarm_rate": ratio(sum(r["empty_false_alarm"] for r in empty), len(empty)),
        "empty_false_positive_px": sum(r["fp"] for r in empty),
        "macro_positive": macro,
        "micro_positive": micro,
        "worst_positive": min(positives, key=lambda x: x["iou"])["sheet"] if positives else None,
    }


def evaluate_manifest(path: Path):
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
        item = evaluate_pair(files["prediction"], files["reference"], **kw)
        if item["size_wh"] != size:
            raise ValueError("Reference and scan dimensions differ")
        records.append(item)
    return {"summary": aggregate(records), "records": records}
