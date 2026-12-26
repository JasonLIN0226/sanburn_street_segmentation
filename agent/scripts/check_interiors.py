"""Offline outcome checks. Only designated street cores and negative regions are scored."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from streetops.masks import digest, load_mask


def _link(mask, path, radius):
    """Require area and a single connected crossing inside a local corridor."""
    if len(path) < 2 or radius < 1 or math.dist(path[0], path[-1]) <= 2 * radius:
        raise ValueError("Street needs separate gates and a positive radius")
    x, y, w, h = cv2.boundingRect(path)
    pad = 2 * radius + 1
    x0, y0 = max(0, x - pad), max(0, y - pad)
    local = mask[y0 : y + h + pad, x0 : x + w + pad]
    path = path - np.array([x0, y0], np.int32)
    band = np.zeros(local.shape, np.uint8)
    cv2.polylines(band, [path], False, 1, 2 * radius)
    covered = float(local[band > 0].mean())
    cv2.polylines(band, [path], False, 1, 4 * radius)
    _, regions = cv2.connectedComponents(band & local, connectivity=8)

    def gate(point):
        band.fill(0)
        cv2.circle(band, point, radius, 1, -1)
        return set(np.unique(regions[band > 0])) - {0}

    connected = bool(gate(path[0]) & gate(path[-1]))
    return dict(covered=covered, connected=connected, passed=connected and covered >= 0.90)


def score(mask, areas):
    """Evaluate an aligned native binary prediction. Boxes use half-open grid coordinates."""
    if mask.ndim != 2 or mask.shape[::-1] != tuple(areas["native"]) or mask.dtype != np.bool_:
        raise ValueError("Expected aligned native boolean mask")
    w, h = areas["grid"]
    if min(w, h) < 1:
        raise ValueError("Invalid grid")
    sx, sy = mask.shape[1] / w, mask.shape[0] / h
    if abs(sx / sy - 1) > 0.01:
        raise ValueError("Distorted inspection grid")

    def box(region):
        x, y, u, v = region
        if not (0 <= x < u <= w and 0 <= y < v <= h):
            raise ValueError("Invalid negative box")
        native = mask[round(y * sy) : round(v * sy), round(x * sx) : round(u * sx)]
        if not native.size:
            raise ValueError("Empty box")
        return float(native.mean())

    results = []
    for item in areas["streets"]:
        path = item["path"]
        radius = item["radius"]
        if not 0 < radius < min(w, h) / 4 or not all(0 <= x < w and 0 <= y < h for x, y in path):
            raise ValueError("Invalid street core")
        pts = np.rint(np.asarray(path) * (sx, sy)).astype(np.int32)
        results.append(_link(mask, pts, round(radius * sx)))
    building = [box(b) for b in areas["buildings"]]
    nonstreet = [box(b["box"]) for b in areas["nonstreet"]]
    return dict(
        streets=results,
        buildings=building,
        nonstreet=nonstreet,
        counts={
            "streets_passed": sum(r["passed"] for r in results),
            "streets": len(results),
            "building_hits": sum(v >= 0.10 for v in building),
            "buildings": len(building),
            "nonstreet_hits": sum(v >= 0.10 for v in nonstreet),
            "nonstreet": len(nonstreet),
        },
    )


def evaluate(source, prediction, areas):
    if areas["source_sha256"] != digest(source):
        raise ValueError("Different source scan")
    with Image.open(source) as image:
        if image.size != tuple(areas["native"]):
            raise ValueError("Different source dimensions")
    return score(load_mask(prediction), areas)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for param in ("source", "prediction", "areas"):
        cli.add_argument(param, type=Path)
    args = cli.parse_args()
    print(
        json.dumps(
            evaluate(args.source, args.prediction, json.loads(args.areas.read_bytes())),
            allow_nan=False,
            indent=2,
        )
    )
