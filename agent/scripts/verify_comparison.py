"""Offline rescore of a local comparison bundle. No worker or model calls.

The immutable ground truth and annotation roots are an independent check on
the identity of the scans, street polygons and excluded terminal pixels.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.check_interiors import score
from scripts.grade_exits import _metrics, evaluate, reference_roads, support
from scripts.grade_reference import reference_index, reference_mask
from streetops.masks import digest, load_mask


def margin_checks(prediction, truth, void, delta, percentages=(0, 3, 5)):
    """Change only the counting area after matching. Never crop before dilation."""
    if not (prediction.shape == truth.shape == void.shape == delta.shape):
        raise ValueError("Expected aligned masks")
    h, w = truth.shape
    out = {}
    for pct in percentages:
        if type(pct) is not int or not 0 <= pct < 50:
            raise ValueError("Margin must be an integer percentage in [0, 50)")
        dy, dx = h * pct // 100, w * pct // 100
        roi = np.s_[dy : h - dy, dx : w - dx]
        valid = ~void[roi]
        out[str(pct)] = _metrics(prediction[roi] & valid, truth[roi] & valid, delta[roi])
    return out


def verify_sheet(directory, entry, reference, archive, versions):
    case = json.loads((directory / "score.json").read_bytes())
    if (
        entry["key"] != case["key"]
        or digest(directory / "scan.jpg") != entry["source_sha256"]
        or case["source"] != entry["source_sha256"]
        or digest(directory / "gt.png") != entry["sha256"]
    ):
        raise ValueError("Mismatched scan or reference")
    gt = reference_mask(reference, entry)
    roads = reference_roads(archive, entry)
    void, owner, info = support(gt, roads)
    if info != case["support"] or not np.array_equal(void, load_mask(directory / "void.png")):
        raise ValueError("Different exclusion or street inventory")
    checks = score(gt, case["areas"])
    if not all(r["passed"] for r in checks["streets"]) or any(checks["buildings"]):
        raise ValueError("Check points conflict with ground truth")
    result = {}
    for name in versions:
        if name not in case["arms"] or not name.isalnum():
            raise ValueError("Unknown version")
        record = case["arms"][name]
        file = directory / (name + ".png")
        if digest(file) != record["mask"]:
            raise ValueError("Prediction mask changed")
        pred = load_mask(file)
        measured, delta = evaluate(pred, gt, void, owner, roads)
        if any(record[k] != v for k, v in measured.items()):
            raise ValueError("Street or area scores differ")
        observed = score(pred, case["areas"])
        probes = record["probes"]
        if (
            observed["buildings"] != probes["building_coverage"]
            or observed["streets"] != probes["links"]
            or any(v != probes[k] for k, v in observed["counts"].items())
        ):
            raise ValueError("Inspection results differ")
        sensitivity = margin_checks(pred, gt, void, delta)
        if sensitivity["0"] != measured["supported"]:
            raise ValueError("Primary counting mask changed")
        result[name] = sensitivity
        del pred, delta
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reference", type=Path)
    cli.add_argument("archive", type=Path)
    cli.add_argument(
        "group", type=Path, help="Folder of numbered first drafts and score.json files"
    )
    cli.add_argument("--versions", nargs="+", default=["A08", "A10", "A11", "A12"])
    args = cli.parse_args()
    index = reference_index(args.reference)
    cv2.setNumThreads(2)
    cases = sorted(
        (d for d in args.group.iterdir() if d.is_dir() and d.name.isdigit()),
        key=lambda d: int(d.name),
    )
    if not cases:
        cli.error("No numbered cases found")
    seen = set()
    for f in cases:
        source = digest(f / "scan.jpg")
        if source in seen:
            raise ValueError("Duplicate sheet")
        seen.add(source)
        results = verify_sheet(f, index[source], args.reference, args.archive, args.versions)
        print(json.dumps(dict(rank=int(f.name), arms=results), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
