"""Measure native coordinate evidence in tile notes, independently of any reference.

A coordinate near a proposed boundary is a consistency check. It is not evidence of
map accuracy. This read-only diagnostic never contributes to a model prompt.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from streetops.contracts import exact_ids, native_pairs, tiles


def audit(inventory, width, height, tolerance=15):
    if type(tolerance) is not int or tolerance < 0:
        raise ValueError("Expected nonnegative integer pixel tolerance")
    windows = tiles(width, height)
    notes = inventory["tiles"]
    exact_ids(notes, (t["id"] for t in windows))
    shapes = [np.asarray(r["polygon"], np.int32).reshape(-1, 2) for r in inventory["roads"]]
    road_tiles = anchored = near = pairs = near_pairs = 0
    for window in windows:
        note = notes[window["id"]]
        if not note["roads"]:
            continue
        road_tiles += 1
        points = native_pairs(note["observation"], window["box"])
        pairs += len(points)
        anchored += bool(points)
        # Test against any submitted bank or cap. Draft aliases may have been reconciled.
        aligned = sum(
            any(abs(cv2.pointPolygonTest(poly, point, True)) <= tolerance for poly in shapes)
            for point in points
        )
        near_pairs += aligned
        near += bool(aligned)
    return {
        "tiles": len(windows),
        "with_road_ids": road_tiles,
        "with_local_pair": anchored,
        "with_pair_near_plan": near,
        "pairs_distinct_within_tile": pairs,
        "pairs_near_plan": near_pairs,
        "tolerance_native_px": tolerance,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("--size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"), required=True)
    parser.add_argument("--tolerance", type=int, default=15)
    args = parser.parse_args()
    result = audit(json.loads(args.inventory.read_bytes()), *args.size, tolerance=args.tolerance)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
