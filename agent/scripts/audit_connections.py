"""Offline local street connectivity tests on an untouched native mask.

Keep these development landmarks out of the inference process. A link uses
[name, kind, local half-open box, entry, target]. A control is [name, point]
within a region that should stay open. A mask alone cannot prove street identity.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from streetops.contracts import validate_box
from streetops.masks import load_mask

RADIUS = 15
ERODE = 8


def _landmark(point, box):
    lft, top, right, bottom = box
    if not isinstance(point, list) or len(point) != 2 or any(type(n) is not int for n in point):
        raise ValueError("Expected a native point")
    x, y = point
    if not lft + RADIUS <= x < right - RADIUS or not top + RADIUS <= y < bottom - RADIUS:
        raise ValueError("The landmark window must fit in its region")
    x -= lft
    y -= top
    return np.s_[y - RADIUS : y + RADIUS + 1, x - RADIUS : x + RADIUS + 1]


def connections(mask, links, controls):
    """A majority at both ends must belong to the same local, non-filamentary component."""
    if mask.ndim != 2 or mask.dtype != bool:
        raise ValueError("Expected a native boolean mask")
    if not links or not controls:
        raise ValueError("Specify links and spill controls")
    names = set()

    def register(name):
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Expected distinct nonempty probe names")
        names.add(name)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ERODE + 1,) * 2)
    data = []
    for name, kind, box, start, end in links:
        register(name)
        if kind not in ("junction", "width", "frame") or any(type(i) is not int for i in box):
            raise ValueError("Expected a context class and an integer box")
        validate_box(box, mask.shape[::-1])
        first, last = _landmark(start, box), _landmark(end, box)
        if max(abs(a - b) for a, b in zip(start, end, strict=True)) <= 2 * RADIUS:
            raise ValueError("Link landmarks must not overlap")
        x, y, u, v = box
        region = mask[y:v, x:u]
        inside = cv2.erode(
            region.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0
        )
        _, labels = cv2.connectedComponents(inside, connectivity=8)

        def majority(patch):
            # A positive majority is also the median. No component search outside the local box.
            label = int(np.median(patch))
            return label if label and np.count_nonzero(patch == label) > patch.size // 2 else 0

        a, b = majority(labels[first]), majority(labels[last])
        data.append(
            dict(name=name, kind=kind, entry=bool(a), target=bool(b), connected=bool(a and a == b))
        )
    checks = []
    for name, point in controls:
        register(name)
        area = mask[_landmark(point, [0, 0, mask.shape[1], mask.shape[0]])]
        checks.append(dict(name=name, covered=float(area.mean()), clear=bool(area.mean() <= 0.1)))
    return dict(radius=RADIUS, erosion=ERODE, links=data, controls=checks)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mask", type=Path)
    cli.add_argument("spec", type=Path, help="JSON with links and controls for one or more scans")
    cli.add_argument("--sheet", help="Sheet key in a multi-scan specification")
    args = cli.parse_args()
    spec = json.loads(args.spec.read_bytes())
    if args.sheet is not None:
        if args.sheet not in spec:
            cli.error("Unknown sheet in specification")
        spec = spec[args.sheet]
    print(
        json.dumps(
            connections(load_mask(args.mask), spec["links"], spec["controls"]),
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
