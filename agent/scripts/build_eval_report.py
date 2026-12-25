"""Build a self-contained local diagnostic. Do not deploy the scan or human labels."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.pilot_ids import local_pilot
from streetops.artifacts import verify
from streetops.config import Settings, default_data
from streetops.evaluation import (
    DEFAULT_REVIEW_PX,
    REVIEW_RADII,
    boundary_changes,
    paired_boundary_hits,
    review_bands,
    review_counts,
    review_patches,
    score,
)
from streetops.masks import digest, load_mask
from streetops.store import Store

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "evaluation/reports"


def dump(image, fmt, **kwargs):
    body = io.BytesIO()
    image.save(body, fmt, **kwargs)
    return (
        "data:image/" + fmt.lower() + ";base64," + base64.b64encode(body.getvalue()).decode("ascii")
    )


def boxes(masks, ref, edge_data, side=960):
    """Two independent rankings. Never aggregate overlapping areas across the lists."""
    ey, ex, hits = edge_data
    h, w = ref.shape

    def offsets(n):
        last = max(0, n - side)
        return sorted(set(range(0, last, side)) | {last})

    cells = []
    for y in offsets(h):
        for x in offsets(w):
            area = np.s_[y : y + side, x : x + side]
            truth = ref[area]
            errors = [int(np.count_nonzero(p[area] != truth)) for p in masks]
            pts = (ex >= x) & (ex < x + side) & (ey >= y) & (ey < y + side)
            boundary = boundary_changes(hits[:, pts])
            cells.append(
                dict(
                    box=[x, y, min(w, x + side), min(h, y + side)], errors=errors, boundary=boundary
                )
            )

    def top(key, kind):
        selected = []
        for cell in sorted(cells, key=key):
            x, y, _, _ = cell["box"]
            if all(abs(t["box"][0] - x) >= side or abs(t["box"][1] - y) >= side for t in selected):
                selected.append(cell | {"kind": kind})
            if len(selected) >= 3:
                break
        return selected

    return top(lambda x: -x["errors"][-1], "area") + top(lambda x: x["boundary"][-1]["net"], "edge")


def edge_overlays(edge_data, box, size):
    """Thicken points *for display only*. Native-grid counts above do not use this image."""
    ey, ex, hits = edge_data
    x0, y0, x1, y1 = box
    keep = (ex >= x0) & (ex < x1) & (ey >= y0) & (ey < y1)
    w, h = size
    y = ((ey[keep] - y0 + 0.5) * h / (y1 - y0)).astype(int)
    x = ((ex[keep] - x0 + 0.5) * w / (x1 - x0)).astype(int)
    old = hits[0, keep]
    panes = []
    for arm in hits[:, keep]:
        # Gray levels encode retained, missed in both, gained and lost, in that order.
        label = np.select([old & arm, ~old & ~arm, ~old & arm], [60, 120, 180], default=240)
        plane = np.zeros((h, w), dtype=np.uint8)
        np.maximum.at(plane, (y, x), label.astype(np.uint8))
        plane = cv2.dilate(plane, np.ones((7, 7), np.uint8))
        panes.append(dump(Image.fromarray(plane), "PNG", optimize=True))
    return panes


def ink_evidence(gray, masks):
    """Share of 3x3 inner-edge pixels with a dark pixel within Euclidean 2px."""
    y, x = np.ogrid[-2:3, -2:3]
    disk = (x * x + y * y <= 4).astype(np.uint8)
    low = cv2.erode(gray, disk)
    values = []
    for mask in masks:
        inside = cv2.erode(
            mask.astype(np.uint8),
            np.ones((3, 3), np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        pixels = low[mask & (inside == 0)]
        values.append(
            {
                "boundary_px": len(pixels),
                "fraction_near_ink": {
                    str(t): float((pixels < t).mean()) if len(pixels) else None
                    for t in (80, 100, 120)
                },
            }
        )
    return values


def hotspots(active, side=960):
    """Fixed latest-arm windows, selected once so slider comparisons stay paired."""
    h, w = active.shape
    y, x = np.nonzero(active)

    def starts(n):
        return sorted(set(range(0, n - side, max(1, side // 3))) | {max(n - side, 0)})

    candidates = []
    for top in starts(h):
        xs = x[(y >= top) & (y < top + side)]
        for left in starts(w):
            count = int(np.count_nonzero((xs >= left) & (xs < left + side)))
            if count:
                candidates.append((-count, top, left))
    selected = []
    for _, top, left in sorted(candidates):
        if all(abs(top - box[1]) >= side or abs(left - box[0]) >= side for box in selected):
            selected.append([left, top, min(w, left + side), min(h, top + side)])
            if len(selected) == 3:
                break
    return selected


def sensitivity(info, masks, ref):
    """Regenerate a post-hoc review profile without revising any pilot decision."""
    review = dict(
        profile="review-v2",
        scope="single development scan, post hoc",
        default_px=DEFAULT_REVIEW_PX,
        radii_px=list(REVIEW_RADII),
        size_wh=list(ref.shape[::-1]),
        release_gate=False,
        selection="Three disjoint 960px windows of the last primary mask, greedily ranked by outside pixels at the default radius on a 320px stride plus sheet edges. Fixed across all radii and versions.",
        arms=[],
        regions=[],
        wide_regions=[],
        patch_rule="Open FP and FN separately by a Euclidean disk of radius r, with outside the sheet treated as background. Count 8-connected components per direction and rank fixed windows by retained area. Candidate disagreements only.",
    )
    bands, patches = [], []
    for arm, mask in zip(info, masks, strict=True):
        native = score(mask, ref, tolerances=REVIEW_RADII)
        original = arm["scores"]
        if any(
            native[k] != original[k] for k in ("fp", "fn", "iou", "boundary_f1_5", "boundary_f1_10")
        ):
            raise ValueError("Review source does not reproduce the frozen pilot")
        levels = review_bands(mask, ref)
        bands.append(levels)
        packed = np.zeros(ref.shape, np.uint8)
        summaries = {}
        for i, t in enumerate(REVIEW_RADII):
            summaries[t], bits = review_patches(mask, ref, t)
            packed |= bits << (2 * i)
        patches.append(packed)
        review["arms"].append(
            dict(
                id=arm["id"],
                prediction_sha256=original["prediction_sha256"],
                reference_sha256=original["reference_sha256"],
                raw_fp_px=native["fp"],
                raw_fn_px=native["fn"],
                results={
                    str(t): dict(
                        **review_counts(levels, t),
                        **summaries[t],
                        boundary_f1=native[f"boundary_f1_{t}"],
                        boundary_precision=native[f"boundary_p_{t}"],
                        boundary_recall=native[f"boundary_r_{t}"],
                    )
                    for t in REVIEW_RADII
                },
            )
        )
    k = REVIEW_RADII.index(DEFAULT_REVIEW_PX)
    for box in hotspots(np.abs(bands[-1]) > k):
        x, y, x1, y1 = box
        review["regions"].append(
            dict(
                box=box,
                arms=[
                    {str(t): review_counts(levels[y:y1, x:x1], t) for t in REVIEW_RADII}
                    for levels in bands
                ],
            )
        )
    for box in hotspots(((patches[-1] >> (2 * k)) & 3) > 0):
        x, y, x1, y1 = box
        rows = []
        for packed in patches:
            arm = {}
            for i, t in enumerate(REVIEW_RADII):
                labels = (packed[y:y1, x:x1] >> (2 * i)) & 3
                arm[str(t)] = {"fp": int((labels == 1).sum()), "fn": int((labels == 2).sum())}
            rows.append(arm)
        review["wide_regions"].append(dict(box=box, arms=rows))
    return review, bands, patches


def band_png(levels, box, size):
    """Pool a preview by largest exceeded radius. Counts use unpooled data."""
    x0, y0, x1, y1 = box
    area = levels[y0:y1, x0:x1]
    w, h = size
    y, x = np.nonzero(area)
    val = area[y, x]
    plane = np.zeros((h, w), np.uint8)
    np.maximum.at(
        plane,
        (((y + 0.5) * h / len(area)).astype(int), ((x + 0.5) * w / area.shape[1]).astype(int)),
        (2 * np.abs(val) + (val < 0)).astype(np.uint8),
    )
    if size != (x1 - x0, y1 - y0):
        plane = cv2.dilate(plane, np.ones((3, 3), np.uint8))
    return dump(Image.fromarray(plane), "PNG", optimize=True)


def patch_png(packed, box, size):
    """Two bits per radius for extra and missing. Preserve small patches in the preview."""
    x0, y0, x1, y1 = box
    area = packed[y0:y1, x0:x1]
    w, h = size
    if size == (x1 - x0, y1 - y0):
        return dump(Image.fromarray(area), "PNG", optimize=True)
    y, x = np.nonzero(area)
    plane = np.zeros((h, w), np.uint8)
    np.bitwise_or.at(
        plane,
        (((y + 0.5) * h / len(area)).astype(int), ((x + 0.5) * w / area.shape[1]).astype(int)),
        area[y, x],
    )
    return dump(Image.fromarray(plane), "PNG", optimize=True)


def make_frame(frame, ref, masks, edge_data, bands, patches, box=None):
    x0, y0, x1, y1 = box or [0, 0, *frame.size]
    part = frame.crop((x0, y0, x1, y1)) if box else frame.copy()
    if box is None:
        part.thumbnail((1600, 2048), Image.Resampling.LANCZOS)

    def png(m):
        # Store class labels as a compact grayscale raster for local visualization only.
        plane = Image.fromarray(m[y0:y1, x0:x1].astype("uint8") * 255)
        if plane.size != part.size:
            plane = plane.resize(part.size, Image.Resampling.NEAREST)
        return dump(plane, "PNG", optimize=True)

    return dict(
        source=dump(part, "JPEG", quality=91, subsampling=0),
        truth=png(ref),
        patches=[patch_png(p, (x0, y0, x1, y1), part.size) for p in patches],
        bands=[band_png(levels, (x0, y0, x1, y1), part.size) for levels in bands],
        edges=edge_overlays(edge_data, (x0, y0, x1, y1), part.size),
        masks=[png(m) for m in masks],
        wh=list(part.size),
        box=[x0, y0, x1, y1],
    )


def report(store, trials, legacy, reference, out):
    reports = [json.loads((REPORTS / f"{k}.json").read_bytes()) for k in trials]
    base = reports[0]["baseline"]
    if any(x["baseline"]["scores"] != base["scores"] for x in reports):
        raise ValueError("Mixed legacy comparisons")
    if not base["scores"]["reference_sha256"] == digest(reference) or not base["scores"][
        "prediction_sha256"
    ] == digest(legacy):
        raise ValueError("Wrong legacy or reference file")
    ref = load_mask(reference)
    masks = [load_mask(legacy)]
    info = [
        {
            "name": "历史版本",
            "id": "legacy",
            "scores": base["scores"],
            "usd": base["api_usd"],
            "requests": base["requests"],
            "seconds": base["run_s"],
            "api_s": base["request_s"],
            "tokens": base["input_tokens"],
            "cached": base["cached_tokens"],
            "output": base["output_tokens"],
        }
    ]
    for rep in reports:
        trial = rep["trial"]
        job = local_pilot(store.root, trial)
        path = verify(store, job, store.revision(job, 1))
        if (
            digest(path / "mask.png") != trial["scores"]["prediction_sha256"]
            or trial["scores"]["scan_sha256"] != base["scores"]["scan_sha256"]
        ):
            raise ValueError("Reported output changed")
        masks.append(load_mask(path / "mask.png"))
        metrics = trial["metrics"]
        info.append(
            {
                "name": {
                    "ny2-a01": "A01 · 分阶段",
                    "ny2-a02": "A02 · 联合读图",
                    "ny2-a03": "A03 · 内缘主稿",
                }.get(trial["id"], trial["id"]),
                "id": trial["id"],
                "scores": trial["scores"],
                "usd": trial["api_usd"],
                "requests": trial["requests"],
                "seconds": metrics["to_draft_s"],
                "api_s": metrics["api_s"],
                "tokens": metrics["input_tokens"],
                "cached": metrics["cached_tokens"],
                "output": metrics["output_tokens"],
            }
        )
        if "secondary" in trial:
            center = path / "ink-center.png"
            if digest(center) != trial["secondary"]["scores"]["prediction_sha256"]:
                raise ValueError("Alternate changed")
            masks.insert(-1, load_mask(center))
            info.insert(
                -1,
                info[-1]
                | {
                    "name": "A03 · 墨线中心（同次诊断）",
                    "id": "ny2-a03-ink",
                    "shared": True,
                    "scores": trial["secondary"]["scores"],
                },
            )
    for mask, arm in zip(masks, info, strict=True):
        arm["bands"] = {}
        for key, region in dict(
            top=np.s_[:400, :], bottom=np.s_[-400:, :], left=np.s_[:, :400], right=np.s_[:, -400:]
        ).items():
            target, pred = ref[region], mask[region]
            arm["bands"][key] = (
                float(np.sum(target & pred) / np.sum(target | pred)) if target.any() else None
            )
    edge_data = paired_boundary_hits(ref, masks)
    changes = boundary_changes(edge_data[2])
    historical = masks[0] != ref
    for a, mask, counts in zip(info, masks, changes, strict=True):
        if counts["recall"] != a["scores"]["boundary_r_5"]:
            raise ValueError("Independent disk and distance-transform counts disagree")
        err = mask != ref
        a["boundary"] = counts
        a["error_changes"] = {
            "fixed": int(np.count_nonzero(historical & ~err)),
            "introduced": int(np.count_nonzero(~historical & err)),
            "common": int(np.count_nonzero(historical & err)),
        }
    regions = boxes(masks, ref, edge_data)
    review, bands, patches = sensitivity(info, masks, ref)
    fields = []
    with Image.open(path / "source.png") as source:
        if source.size != tuple(ref.shape[::-1]):
            raise ValueError("Source and frame sizes differ")
        ink = ink_evidence(np.asarray(source.convert("L")), [ref, *masks])
        fields.append(make_frame(source, ref, masks, edge_data, bands, patches))
        for r in regions:
            fields.append(make_frame(source, ref, masks, edge_data, bands, patches, r["box"]))
            x, y, x1, y1 = r["box"]
            region = np.s_[y:y1, x:x1]
            r["scores"] = [
                {
                    "fp": int(np.count_nonzero(m[region] & ~ref[region])),
                    "fn": int(np.count_nonzero(~m[region] & ref[region])),
                }
                for m in masks
            ]
            if [p["fp"] + p["fn"] for p in r["scores"]] != r["errors"]:
                raise ValueError("Different area totals")
        for r in review["regions"] + review["wide_regions"]:
            fields.append(make_frame(source, ref, masks, edge_data, bands, patches, r["box"]))
    price = json.loads((REPORTS / "costs.json").read_bytes())
    if {x["id"]: x["usd"] for x in info if not x.get("shared")} != {
        k: v["total"] for k, v in price["arms"].items()
    }:
        raise ValueError("Costs must refer to exactly the selected primary versions")
    stats = dict(
        arms=info,
        regions=regions,
        ink=ink,
        price=price,
        method=dict(
            tolerance_px=5,
            reference="human foreground inner boundary on the full native grid",
            comparison="Unchanged reference points, per-point prediction within a Euclidean radius relative to legacy. Recall only.",
            selection="Latest primary, disjoint within each list. Top three by error count and top three by loss minus gain. Descriptive only.",
            purpose="Post hoc failure localization, no additional calls or metric gates.",
        ),
    )
    (REPORTS / "spatial-audit.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    )
    (REPORTS / "review-v2.json").write_text(
        json.dumps(review, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    )
    template = (Path(__file__).with_name("map_report.html")).read_text()
    data = json.dumps(
        stats | {"frames": fields, "review": review}, ensure_ascii=False, allow_nan=False
    ).replace("<", "\\u003c")
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(template.replace("__REPORT_DATA__", data))
    print(out.name, out.stat().st_size, "bytes")


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=default_data())
    p.add_argument("--trials", nargs="+", required=True)
    p.add_argument("--legacy", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report(Store(Settings(a.data)), a.trials, a.legacy, a.reference, a.out)
