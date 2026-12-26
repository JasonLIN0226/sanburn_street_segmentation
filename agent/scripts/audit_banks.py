"""Read-only checks on preselected printed banks and low-ink regions at native scale.

A probe is [name, [x0, y0], [x1, y1], side]. The inward normal is side * (-dy, dx)
in image coordinates. Use +1 for a road below a left-to-right horizontal bank.
The optional windows are half-open [left, top, right, bottom] boxes. Select them
before inference, and never include the probe file in the model's inputs.
"""

import argparse
import json
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from PIL import Image

from streetops.contracts import validate_box
from streetops.masks import load_mask


def _sample(plane, points):
    xy = np.rint(points).astype(np.int64)
    x, y = xy[..., 0], xy[..., 1]
    h, w = plane.shape
    if np.any((x < 0) | (x >= w) | (y < 0) | (y >= h)):
        raise ValueError("A probe or its normal extends beyond the scan")
    return plane[y, x]


def proximity(gray, mask):
    """Report all non-frame boundary pixels near any dark mark, including text."""
    if gray.ndim != 2 or gray.dtype != np.uint8 or mask.shape != gray.shape or mask.dtype != bool:
        raise ValueError("Expected aligned grayscale uint8 scan and boolean mask")
    binary = mask.astype(np.uint8)
    boundary = binary - cv2.erode(
        binary, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    boundary[[0, -1], :] = 0
    boundary[:, [0, -1]] = 0
    distance = cv2.distanceTransform(
        (gray >= 145).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )
    samples = distance[boundary != 0]
    n = len(samples)
    matched = int(np.count_nonzero(samples <= 15))
    return dict(
        boundary_samples=n,
        within15=matched,
        fraction=matched / n if n else None,
        beyond100=int(np.count_nonzero(samples > 100)),
    )


def audit(gray, mask, probes, windows=(), *, tolerance=15):
    """Measure street/non-street sidedness, without finding a convenient nearby stroke."""
    if gray.ndim != 2 or gray.dtype != np.uint8 or mask.shape != gray.shape or mask.dtype != bool:
        raise ValueError("Expected aligned grayscale uint8 scan and boolean mask")
    if type(tolerance) is not int or not 1 <= tolerance <= max(mask.shape):
        raise ValueError("Invalid native tolerance")
    if not probes:
        raise ValueError("Specify at least one bank")
    rows = []
    for name, a, b, sign in probes:
        pts = np.asarray([a, b])
        if pts.shape != (2, 2) or pts.dtype.kind not in "iu" or sign not in (-1, 1):
            raise ValueError("Expected two native points and a street side of -1 or +1")
        delta = pts[1].astype(float) - pts[0]
        length = np.linalg.norm(delta)
        if length < 1:
            raise ValueError("A bank must have two different endpoints")
        normal = sign * np.array([-delta[1], delta[0]]) / length
        centers = np.linspace(a, b, 101)
        street = _sample(mask, centers + tolerance * normal)
        outside = _sample(mask, centers - tolerance * normal)
        # This is a reason to recheck the probe, never a reason to delete samples.
        strip = centers[:, None] + np.arange(-5, 6)[None, :, None] * normal
        dark = _sample(gray, strip).min(axis=1) < 148
        rows.append(
            dict(
                name=name,
                samples=len(street),
                near_ink=int(dark.sum()),
                correct_sides=int((street & ~outside).sum()),
                both_inside=int((street & outside).sum()),
                both_outside=int((~street & ~outside).sum()),
                reversed=int((~street & outside).sum()),
            )
        )
    regions = []
    for box in windows:
        if len(box) != 4 or not all(type(v) is int for v in box):
            raise ValueError("Invalid window")
        validate_box(box, mask.shape[::-1])
        x, y, right, bottom = box
        roi = np.s_[y:bottom, x:right]
        regions.append(
            dict(occupancy=float(mask[roi].mean()), dark=float((gray[roi] < 148).mean()))
        )
    return dict(
        tolerance_native_px=tolerance,
        sidedness=mean(row["correct_sides"] / row["samples"] for row in rows),
        probes=rows,
        low_ink_occupancy=mean(row["occupancy"] for row in regions) if regions else None,
        windows=regions,
    )


def audit_tips(gray, mask, tips, *, tolerance=15):
    """A free end must have street on the inner side just before the tip, not beyond it.

    A probe is [name, point_on_approach, observed_tip, street_side]. The last
    two samples lie on either side of the printed end along the tangent. Take
    the majority across three slightly inset pixels to avoid the bank itself.
    Use only where both termini are visible and the background beyond is open.
    """
    if gray.ndim != 2 or gray.dtype != np.uint8 or mask.shape != gray.shape or mask.dtype != bool:
        raise ValueError("Expected aligned grayscale uint8 scan and boolean mask")
    if type(tolerance) is not int or not 1 <= tolerance <= max(mask.shape):
        raise ValueError("Invalid native tolerance")
    if not tips:
        raise ValueError("Specify at least one free tip")
    rows = []
    for name, a, tip, side in tips:
        coords = np.asarray([a, tip])
        if (
            coords.shape != (2, 2)
            or coords.dtype.kind not in "iu"
            or type(side) is not int
            or side not in (-1, 1)
        ):
            raise ValueError("Expected two native points and a street side of -1 or +1")
        _sample(gray, coords)
        direction = coords[1].astype(float) - coords[0]
        size = np.linalg.norm(direction)
        if size < tolerance:
            raise ValueError("Approach shorter than tolerance")
        direction /= size
        normal = side * np.array([-direction[1], direction[0]])
        centers = coords[1] + np.array([-tolerance, tolerance])[:, None] * direction
        inner = centers[:, None, :] + np.array([4, 6, 8])[None, :, None] * normal
        votes = _sample(mask, inner)
        before, beyond = (votes.sum(axis=1) >= 2).tolist()
        # The three checks can all land in a thick stroke. Keep the frozen
        # majority result and expose the samples so a miss can be inspected.
        sample_ink = _sample(gray, inner) < 148
        strip = centers[:, None, :] + np.arange(-5, 6)[None, :, None] * normal
        ink_before, ink_beyond = (_sample(gray, strip).min(axis=1) < 148).tolist()
        rows.append(
            dict(
                name=name,
                before=before,
                beyond=beyond,
                stops=before and not beyond,
                ink_before=ink_before,
                ink_beyond=ink_beyond,
                inset_street=votes.tolist(),
                inset_ink=sample_ink.tolist(),
            )
        )
    return dict(
        tolerance_native_px=tolerance,
        inward_native_px=[4, 6, 8],
        correct=sum(row["stops"] for row in rows),
        total=len(rows),
        tips=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("mask", type=Path)
    parser.add_argument(
        "spec", type=Path, help="JSON object with probes, optional windows and optional tips"
    )
    parser.add_argument("--tolerance", type=int, default=15)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_bytes())
    with Image.open(args.source) as scan:
        gray = np.asarray(scan.convert("L"))
    mask = load_mask(args.mask)
    result = audit(
        gray,
        mask,
        spec["probes"],
        spec.get("windows", []),
        tolerance=args.tolerance,
    )
    # The line probes use Pillow's luminance. The separate, post-hoc whole
    # boundary diagnostic was measured on the native PNG with OpenCV's
    # grayscale decoder. Converting RGB after decoding rounds differently.
    ink = cv2.imread(str(args.source), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if ink is None:
        raise ValueError("Cannot read native grayscale source")
    result["proximity"] = proximity(ink, mask)
    if "tips" in spec:
        result["free_ends"] = audit_tips(gray, mask, spec["tips"], tolerance=args.tolerance)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
