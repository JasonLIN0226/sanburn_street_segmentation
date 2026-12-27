"""Evaluation only. Reweight *after* native matching, without clipping any street polygon."""

import numpy as np


def _sides(n):
    x = np.arange(n, dtype=np.float64)
    return np.minimum(1, np.minimum(x, n - 1 - x) / (0.05 * n))


def weighted_interior(prediction, truth, void, delta, owner=None, segments=0):
    """Use the nearest normalized page side. Joint pixels count in area, not twice in recall.

    delta is the native signed comparison from grade_exits.evaluate. Negative
    values are omissions, positive values are extra. A documented exit
    waiver removes only its reference cells. All point probes stay separate.
    """
    planes = (prediction, truth, void)
    if any(p.dtype != np.bool_ or p.ndim != 2 or p.shape != delta.shape for p in planes):
        raise ValueError("Expected aligned boolean planes and native signed differences")
    if not np.issubdtype(delta.dtype, np.signedinteger) or min(delta.shape) < 3:
        raise ValueError("Invalid matching grid or sign")
    if segments < 0 or (segments and owner is None):
        raise ValueError("Missing reference street IDs")
    if owner is not None and (
        owner.shape != delta.shape
        or owner.dtype.kind not in "ui"
        or owner.min() < 0
        or owner.max() > segments
    ):
        raise ValueError("Unexpected reference street IDs")
    h, w = delta.shape
    x, y = _sides(w), _sides(h)
    total = np.zeros(5, dtype=np.float64)
    sizes, failures = np.zeros((2, segments + 1), dtype=np.float64)
    # Limit auxiliary memory on 40-60 MP scans.
    for a in range(0, h, 192):
        sl = slice(a, a + 192)
        d, v = delta[sl], void[sl]
        weight = np.minimum(y[sl, None], x)
        weight[v] = 0
        p, g = prediction[sl], truth[sl]
        if np.any(v & ~g) or np.any((d < 0) & ~g) or np.any((d > 0) & ~p):
            raise ValueError("Differences disagree with the native masks")
        miss = d < 0
        total += [weight[m].sum() for m in (p, g, p & g, miss, d > 0)]
        if owner is not None:
            ids = owner[sl]
            claimed = ids != 0
            if np.any(claimed & (~g | v)):
                raise ValueError("A segment owns pixels outside the scored reference")
            for dst, active in ((sizes, claimed), (failures, miss & claimed)):
                dst += np.bincount(
                    ids[active].astype(np.intp, copy=False),
                    weights=weight[active],
                    minlength=segments + 1,
                )

    pred, ref, shared, missing, excess = map(float, total)
    recall = 1 - missing / ref if ref else None
    precision = 1 - excess / pred if pred else None
    f1 = None
    if ref:
        f1 = 2 * recall * precision / (recall + precision) if precision and recall else 0.0
    coverage = [
        float(1 - missed / size) if size else None
        for missed, size in zip(failures[1:], sizes[1:], strict=True)
    ]
    return {
        "f1": f1,
        "iou": shared / (ref + pred - shared) if ref else None,
        "miss": missing / ref if ref else None,
        "extra": excess / pred if pred else None,
        "weight": ref,
        "predicted_weight": pred,
        "missed_weight": missing,
        "extra_weight": excess,
        "coverage": coverage,
        "roads": sum(v is not None for v in coverage),
        "covered": sum(v >= 0.9 for v in coverage if v is not None),
        "severe": sum(v < 0.1 for v in coverage if v is not None),
    }


def score_pair(prediction, truth, void=None, owner=None, roads=()):
    """Match on the complete native masks before exits or margin weights are applied."""
    from scripts.grade_exits import evaluate

    if void is None:
        void = np.zeros_like(truth)
    if owner is None and roads:
        raise ValueError("Street-level scores require an ownership layer")
    labels = owner if owner is not None else np.zeros(truth.shape, np.uint8)
    result, delta = evaluate(prediction, truth, void, labels, roads)
    return dict(
        inner=weighted_interior(prediction, truth, void, delta, owner, len(roads)),
        empty_false_alarm=result["supported"]["empty_false_alarm"],
        matched=result["supported"],
    )


def main():
    import argparse
    import json
    from pathlib import Path

    from PIL import Image

    from streetops.masks import load_mask

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("truth", type=Path)
    parser.add_argument("--void", type=Path, help="Native reference-only waiver mask")
    parser.add_argument("--owner", type=Path, help="Native single-channel integer owner raster")
    parser.add_argument("--roads", type=Path, help="JSON list in 1-based owner order")
    args = parser.parse_args()
    if bool(args.owner) != bool(args.roads):
        parser.error("--owner and --roads must be provided together")
    owner = None
    if args.owner:
        with Image.open(args.owner) as im:
            owner = np.asarray(im)
    result = score_pair(
        load_mask(args.prediction),
        load_mask(args.truth),
        load_mask(args.void) if args.void else None,
        owner,
        json.loads(args.roads.read_bytes()) if args.roads else [],
    )
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
