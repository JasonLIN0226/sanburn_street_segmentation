"""Fit conditional review checks from paired before/after masks, outside the worker."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.review_interior import compare
from streetops.evaluation import DEFAULT_REVIEW_PX
from streetops.masks import digest, load_mask

EDGE_PCT = 10
MIN_AREA = (2 * DEFAULT_REVIEW_PX) ** 2
# Reviewed phrasing for each contrast. No source text can enter a model instruction.
CHECKS = {
    "coverage": (
        "Audit missing surfaces in two ways. Sweep for detached, faint or unnamed routes "
        "whose paired edges or successive frontages show a real corridor. Then check for "
        "missed width along an existing street. Follow the facing boundary through setbacks "
        "and turns, placing another vertex when a chord would leave the ink beyond snap range. "
        "Stop at the actual building outline, including projections."
    ),
    "access": (
        "For a doubtful narrow passage, follow both sides to the mouths and inspect whom "
        "it serves. Keep a supported street even with only one exit. A name alone cannot "
        "open a closed frontage. Leave a rear passage out when only private service is "
        "supported. Flag genuinely ambiguous access for review."
    ),
}


def signals(before, after, native_wh):
    """Count material additions and cuts after suppressing small offsets and paper edges."""
    score, delta = compare(before, after, native_wh, edge_pct=EDGE_PCT, tolerance=DEFAULT_REVIEW_PX)
    left, top, right, bottom = score["interior_ltrb"]
    roi = np.s_[top:bottom, left:right]
    counts = dict(detached=0, extension=0, removed=0)
    for sign, street, opposite in ((-1, after, before), (1, before, after)):
        changed = delta == sign
        if not changed.any():
            continue
        _, components, stats, _ = cv2.connectedComponentsWithStats(
            changed.astype(np.uint8), connectivity=8
        )
        # Do not let many tiny errors vote as a large change.
        areas = stats[:, cv2.CC_STAT_AREA].astype(np.int64)
        keep = areas * (native_wh[0] * native_wh[1]) >= MIN_AREA * before.size
        keep[0] = False
        selected = keep[components]
        if sign == 1:
            counts["removed"] = int(selected.sum())
            continue
        _, roads = cv2.connectedComponents((street[roi] != 0).astype(np.uint8), connectivity=8)
        touches_prior = np.bincount(roads[opposite[roi] != 0], minlength=int(roads.max()) + 1) > 0
        attached = touches_prior[roads[selected]]
        counts["extension"] = int(attached.sum())
        counts["detached"] = int(attached.size - counts["extension"])
    return counts


def select(rows):
    """A check needs complementary changes in distinct cities. Areas never weight a vote."""
    support = {
        kind: {r["group"] for r in rows if r["cells"][kind] > 0}
        for kind in ("detached", "extension", "removed")
    }
    contrasts = {"coverage": ("detached", "extension"), "access": ("detached", "removed")}
    return [
        key
        for key, (first, second) in contrasts.items()
        if any(a != b for a in support[first] for b in support[second])
    ]


def render_checks(keys):
    return "".join(CHECKS[k] + "\n" for k in keys)


def fit(manifest):
    """Check group and image exclusions for the whole manifest before opening any labels."""
    plan = json.loads(manifest.read_bytes())
    blocked = set(plan["holdout_groups"])
    if any(g != g.strip().casefold() or not g for g in blocked):
        raise ValueError("Use a canonical group ID")
    seen = set(plan["holdout_sources"])
    rows = []
    for item in plan["training"]:
        group = item["group"]
        if not isinstance(group, str) or not group.strip() or group != group.strip().casefold():
            raise ValueError("Use a canonical group ID")
        if group in blocked:
            raise ValueError("Held-out group in training")
        sha = item["source_sha256"]
        if sha in seen:
            raise ValueError("Repeated or held-out source")
        seen.add(sha)
        if item["review"] not in {"verified_edit", "verified_approval"}:
            raise ValueError("Unverified review")
        source = manifest.parent / item["source"]
        with Image.open(source) as img:
            if list(img.size) != item["native_wh"]:
                raise ValueError("Native size mismatch")
        if digest(source) != sha:
            raise ValueError("Source mismatch")
    for item in plan["training"]:
        pair = []
        for tag in ("before", "after"):
            path = manifest.parent / item[tag]
            if digest(path) != item[tag + "_sha256"]:
                raise ValueError("Review mask mismatch")
            pair.append(load_mask(path))
        if item["review"] == "verified_approval" and not np.array_equal(*pair):
            raise ValueError("Approval is inconsistent with supplied change")
        rows.append(dict(group=item["group"], cells=signals(*pair, item["native_wh"])))
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("--out", required=True, type=Path, help="Write a new candidate for review")
    args = cli.parse_args()
    evidence = fit(args.manifest)
    chosen = select(evidence)
    with args.out.open("x", encoding="utf-8") as f:
        f.write(render_checks(chosen))
    print(json.dumps(dict(checks=chosen, evidence=evidence), indent=2))
