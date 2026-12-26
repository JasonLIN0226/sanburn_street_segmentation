"""Grade a sealed StreetOps draft against the local v1 reference, entirely offline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.review_interior import compare, review_regions
from streetops.masks import digest, fingerprint, load_mask

V1_SHA256 = "7a5b3589eca46b89a332b9c4e7a71d59cb60a4a7f12e47b86892e267c838b36d"


def reference_index(root: Path, expected: str = V1_SHA256):
    """The pin is outside the data being checked. No matching on city, filename or size alone."""
    data = json.loads((root / "manifest.json").read_bytes())
    rows = data["reference"]
    if (
        data["version"] != "v1"
        or data["pending"]
        or fingerprint(rows) != expected
        or data["reference_sha256"] != expected
    ):
        raise ValueError("Unapproved or modified reference")
    index = {r["source_sha256"]: r for r in rows}
    if not rows or len(index) != len(rows) or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Missing or ambiguous reference")
    return index


def checked_file(root, name, sha):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or digest(path) != sha:
        raise ValueError("File outside bundle or checksum mismatch")
    return path


def reference_mask(root, entry):
    truth = load_mask(checked_file(root, entry["mask"], entry["sha256"]))
    if list(truth.shape[::-1]) != entry["size"] or int(truth.sum()) != entry["street_px"]:
        raise ValueError("Inconsistent reference geometry")
    return truth


def verify_reference(root: Path, expected: str = V1_SHA256):
    """Check source binding and independent rasterization of all archived LabelMe files."""
    index = reference_index(root, expected)
    for sha, entry in index.items():
        base = Path(entry["key"])
        origin = checked_file(root, base / "scan.jpg", sha)
        label = checked_file(root, base / "street.json", entry["labelme_sha256"])
        with Image.open(origin) as scan:
            if list(scan.size) != entry["size"]:
                raise ValueError("Different source dimensions")
        if not np.array_equal(reference_mask(root, entry), load_mask(label)):
            raise ValueError("LabelMe and PNG disagree")
    return dict(
        reference_sha256=expected,
        sheets=len(index),
        empty=sum(e["street_px"] == 0 for e in index.values()),
        street_px=sum(e["street_px"] for e in index.values()),
    )


def grade(root: Path, draft: Path, *, expected: str = V1_SHA256):
    """Return native-grid metrics and a signed interior difference for local review."""
    index = reference_index(root, expected)
    proposal = json.loads((draft / "manifest.json").read_bytes())
    if proposal["format"] != "streetops/v1" or proposal["revision"] != 1:
        raise ValueError("Expected a first draft")
    src = proposal["source_sha256"]
    if src not in index:
        raise ValueError("No matching scan in this reference")
    entry = index[src]
    sha = proposal["files"]["mask.png"]
    candidate = load_mask(checked_file(draft, "mask.png", sha))
    truth = reference_mask(root, entry)
    size = entry["size"]
    if size != proposal["size_wh"]:
        raise ValueError("Inconsistent reference geometry")
    scores, delta = compare(candidate, truth, size, edge_pct=10, tolerance=15)
    # Small missed links can disappear in a sheet-level average. Keep exact native
    # review windows, without pretending each connected difference represents a street.
    regions = (
        review_regions({"draft": delta}, size, truth.shape, edge_pct=10) if delta.any() else []
    )
    scores["region_count"] = len(regions)
    scores["largest_regions"] = [
        dict(box=r["box"], missed=r["counts"]["draft"][0], extra=r["counts"]["draft"][1])
        for r in regions[:8]
    ]
    # Empty references do not receive an artificial perfect overlap score.
    miss, extra = scores["miss_rate"], scores["extra_rate"]
    if miss is None:
        f1 = None
    elif extra is None or miss + extra == 2:
        f1 = 0.0
    else:
        f1 = 2 * (1 - miss) * (1 - extra) / (2 - miss - extra)
    scores.update(
        reference_sha256=expected,
        source_sha256=src,
        mask_sha256=sha,
        workflow=proposal["workflow"],
        mode=proposal["mode"],
        sheet=entry["key"],
        tolerant_f1=f1,
        empty_false_alarm=bool(scores["predicted"]) if not scores["reviewed"] else None,
    )
    return scores, delta


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reference", type=Path, help="Ground-Truth-v1 directory")
    cli.add_argument("draft", type=Path, nargs="*", help="Extracted revision-one directory")
    args = cli.parse_args()
    if not args.draft:
        print(json.dumps(verify_reference(args.reference)))
    for path in args.draft:
        print(json.dumps(grade(args.reference, path)[0], allow_nan=False))


if __name__ == "__main__":
    main()
