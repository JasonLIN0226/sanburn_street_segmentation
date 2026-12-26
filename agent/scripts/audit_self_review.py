"""Compare two frozen native drafts on an aligned, possibly downsampled review grid.

Keep this offline diagnostic separate from native label grading and model calls.
Use the physical pixel pitch of each axis for boundary and region tolerances.
"""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.audit_changes import changes
from streetops.evaluation import measures, ratio
from streetops.masks import digest, load_mask


def disk(native_wh, shape, radius):
    dx, dy = native_wh[0] / shape[1], native_wh[1] / shape[0]
    if min(dx, dy) < 1:
        raise ValueError("Review grid cannot be larger than the source")
    w, h = int(radius / dx), int(radius / dy)
    y, x = np.ogrid[-h : h + 1, -w : w + 1]
    return np.uint8((x * dx) ** 2 + (y * dy) ** 2 <= radius**2 + 1e-6)


def patches(pred, ref, kernel):
    def opening(mask):
        return (
            cv2.morphologyEx(
                np.uint8(mask),
                cv2.MORPH_OPEN,
                kernel,
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            > 0
        )

    return opening(ref & ~pred), opening(pred & ~ref)


def score_grid(pred, ref, native_wh):
    tp = int(np.count_nonzero(pred & ref))
    fp, fn = int(pred.sum()) - tp, int(ref.sum()) - tp
    s = measures(tp, fp, fn, ref.size - tp - fp - fn)
    s["accuracy"] = (s["tn"] + tp) / ref.size

    def edge(m):
        return np.uint8(m) - cv2.erode(
            np.uint8(m), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0
        )

    p, r = edge(pred), edge(ref)
    for tolerance in (10, 15, 20):
        k = disk(native_wh, ref.shape, tolerance)
        a = ratio(int((p & cv2.dilate(r, k)).sum()), int(p.sum()))
        b = ratio(int((r & cv2.dilate(p, k)).sum()), int(r.sum()))
        s[f"bf{tolerance}"] = (
            None if a is None or b is None else (2 * a * b / (a + b) if a + b else 0.0)
        )
        if tolerance == 15:
            miss, extra = patches(pred, ref, k)
            s.update(miss_patch_px=int(miss.sum()), extra_patch_px=int(extra.sum()))
    return s


def _regions(mask, added):
    """Size and overlap on the review grid, without publishing private locations."""
    count, ids, stats, _ = cv2.connectedComponentsWithStats(np.uint8(mask), connectivity=8)
    hits = np.bincount(ids[added], minlength=count)
    areas = stats[:, cv2.CC_STAT_AREA]
    return [
        dict(area=int(areas[i]), recovered=int(hits[i]))
        for i in np.argsort(-areas[1:], kind="stable") + 1
    ]


def historical_edits(pre_edit, ref, initial, candidate):
    """Post hoc. Compare the two candidates where the *historical* canvas changed.

    This diagnostic requires the canvas shown to the reviewer, not a raw model
    mask. A reconstructed canvas gives approximate changes, not recorded strokes.
    """
    if any(x.shape != ref.shape for x in (pre_edit, initial, candidate)):
        raise ValueError("Expected all masks on the same review grid")
    pre, ref, a, b = [item > 0 for item in (pre_edit, ref, initial, candidate)]

    def on(subset):
        return dict(
            area=int(subset.sum()),
            agreed_before=int(np.count_nonzero(subset & (a == ref))),
            agreed_after=int(np.count_nonzero(subset & (b == ref))),
            newly_covered=int(np.count_nonzero(subset & ~a & b)),
        )

    return dict(
        removed_at_review=on(pre & ~ref),
        added_at_review=on(~pre & ref),
        unchanged_street=on(pre & ref),
        unchanged_background=on(~pre & ~ref),
    )


def compare(parent, candidate, ref, findings, *, pre_edit=None):
    boxes = {f["id"]: f["box"] for f in findings}
    if len(boxes) != len(findings):
        raise ValueError("Duplicate finding ID")
    counts = changes(parent, candidate, ref, boxes)
    native_wh = parent.shape[::-1]
    if np.any((parent > 0) & (candidate == 0)):
        raise ValueError("This protocol allows only additions")
    p, q = (
        cv2.resize(np.uint8(item), ref.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        for item in (parent, candidate)
    )
    reference = ref > 0
    before, after = (score_grid(m, reference, native_wh) for m in (p, q))
    kernel = disk(native_wh, ref.shape, 15)
    missing, _ = patches(p, reference, kernel)
    remaining, _ = patches(q, reference, kernel)
    delta = q & ~p
    total = counts["total"]
    result = dict(
        before=before,
        after=after,
        changes=counts,
        added_native=int(np.count_nonzero((candidate > 0) & (parent == 0))),
        added_agreement=ratio(total["added_in_reference"], total["added"]),
        missing_recovered=ratio(total["added_in_reference"], before["fn"]),
        recovered_in_large_misses=int(np.count_nonzero(missing & delta)),
        large_misses_recovered=ratio(int(np.count_nonzero(missing & delta)), int(missing.sum())),
        largest_missed_regions=dict(
            before=_regions(missing, delta), after=_regions(remaining, delta)
        ),
    )
    if pre_edit is not None:
        result["historical_edits"] = historical_edits(pre_edit, reference, p, q)
    return result


def exit_coverage(inventory, before, after):
    """Post hoc agreement with the *parent's* stated exits, independent of review labels.

    Probe the straight chord only. A displaced or curved frame may need manual inspection.
    Report corresponding raster hits rather than treating the samples as independent votes.
    """
    if before.shape != after.shape or before.ndim != 2:
        raise ValueError("Exit checks require same-sized native masks")
    h, w = before.shape
    out = []
    for road in inventory["roads"]:
        for exit in road["exits"]:
            ends = exit.get("endpoints")
            if not ends:
                continue
            if (
                len(ends) != 2
                or ends[0] == ends[1]
                or any(not (0 <= x <= w and 0 <= y <= h) for x, y in ends)
            ):
                raise ValueError("Invalid exit chord")
            x, y = np.rint(np.linspace(*ends, 101)).astype(int).T
            # The vector schema admits the outer grid line of the last pixel.
            x, y = np.minimum(x, w - 1), np.minimum(y, h - 1)
            out.append(
                dict(
                    road=road["id"],
                    exit_id=exit["id"],
                    side=exit.get("side"),
                    endpoints_in_ring=sum(point in road["polygon"] for point in ends),
                    samples=len(x),
                    before=int(np.count_nonzero(before[y, x])),
                    after=int(np.count_nonzero(after[y, x])),
                )
            )
    return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("initial", type=Path, help="Verified original draft directory")
    cli.add_argument("candidate", type=Path, help="Verified self-review revision directory")
    cli.add_argument("reference", type=Path, help="Registered aligned binary review grid")
    cli.add_argument(
        "--pre-edit-grid", type=Path, help="Optional aligned historical canvas before human review"
    )
    args = cli.parse_args()
    review = json.loads((args.candidate / "review.json").read_bytes())
    qa = review["visual_qa"]
    parent = args.initial / "mask.png"
    if (
        digest(parent) != review["candidate"]["parent_mask_sha256"]
        or digest(args.candidate / "mask.png") != review["candidate"]["mask_sha256"]
    ):
        cli.error("Mismatched first draft or self-review mask")
    before = load_mask(parent)
    if hashlib.sha256((np.uint8(before) * 255).tobytes()).hexdigest() != qa["parent_pixels_sha256"]:
        cli.error("The reviewed pixels differ from the parent mask")
    inv = json.loads((args.initial / "inventory.json").read_bytes())
    after = load_mask(args.candidate / "mask.png")
    ref = load_mask(args.reference)
    pre = load_mask(args.pre_edit_grid) if args.pre_edit_grid else None
    result = compare(before, after, ref, qa["inspection"]["findings"], pre_edit=pre)
    result["exit_audit"] = exit_coverage(inv, before, after)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
