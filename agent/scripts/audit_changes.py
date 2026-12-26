"""Count changed pixels against an aligned reference, separately for each review box.

This diagnostic runs after export. It has no role in choosing a street path.
Counts are on the reference grid. Shared pixels have their own bucket.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from streetops.contracts import validate_box
from streetops.masks import binary, load_mask


def changes(parent, candidate, reference, boxes):
    """Use half-open native boxes and nearest-neighbor sampling, without double counting."""
    if parent.shape != candidate.shape:
        raise ValueError("Native masks must share a grid")
    ref = binary(reference)
    h, w = ref.shape
    if parent.ndim != 2:
        raise ValueError("Expected a native plane")
    height, width = parent.shape
    if min(height, width) < 1 or abs(h - height * w / width) > 1:
        raise ValueError("Expected an aligned reference with the same aspect ratio")

    def project(mask):
        return (
            cv2.resize(binary(mask).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        )

    before, after = project(parent), project(candidate)
    added, removed = after & ~before, before & ~after
    owner = np.zeros((h, w), np.int32)

    # floor(grid * native / size) belongs to [low, high) exactly when
    # the grid coordinate belongs to [ceil(low * size / native), ceil(high * size / native)).
    def scaled(p, size, native):
        return (p * size + native - 1) // native

    for idx, box in enumerate(boxes.values(), 1):
        if len(box) != 4 or any(type(x) is not int for x in box):
            raise ValueError("Expected a native integer box")
        validate_box(box, (width, height))
        x, y, u, v = box
        region = owner[
            scaled(y, h, height) : scaled(v, h, height), scaled(x, w, width) : scaled(u, w, width)
        ]
        region[:] = np.where(region == 0, idx, -1)

    def count(area):
        more = added & area
        less = removed & area
        return dict(
            added=int(more.sum()),
            added_in_reference=int(np.count_nonzero(more & ref)),
            removed=int(less.sum()),
            removed_in_reference=int(np.count_nonzero(less & ref)),
        )

    return dict(
        size=[w, h],
        total=count(True),
        by_box={key: count(owner == idx) for idx, key in enumerate(boxes, 1)},
        shared=count(owner == -1),
        outside=count(owner == 0),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent", type=Path, help="Native initial mask")
    cli.add_argument("candidate", type=Path, help="Folder containing the new mask and inventory")
    cli.add_argument("reference", type=Path, help="Aligned binary review mask")
    args = cli.parse_args()
    data = json.loads((args.candidate / "inventory.json").read_bytes())
    boxes = {
        item["id"]: item["box"]
        for item in data["unresolved"]
        if item["id"].startswith("context-check-") and item.get("box")
    }
    print(
        json.dumps(
            changes(
                load_mask(args.parent),
                load_mask(args.candidate / "mask.png"),
                load_mask(args.reference),
                boxes,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
