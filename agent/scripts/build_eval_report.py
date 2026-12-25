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

from streetops.artifacts import verify
from streetops.config import Settings, default_data
from streetops.evaluation import score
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


def boxes(masks, ref, side=960):
    """Show exact source windows at the three most error-prone locations in the chosen arm.
    Use disjoint cells, snap the last cell back to the border and reject overlapping centers.
    """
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
            cells.append(dict(box=[x, y, min(w, x + side), min(h, y + side)], errors=errors))
    selected = []
    for cell in sorted(cells, key=lambda x: -x["errors"][-1]):
        x, y, _, _ = cell["box"]
        if all(abs(t["box"][0] - x) >= side or abs(t["box"][1] - y) >= side for t in selected):
            selected.append(cell)
        if len(selected) >= 3:
            break
    return selected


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


def make_frame(frame, ref, masks, box=None):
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
        job = trial["job"]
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
                "name": {"ny2-a01": "A01 · 分阶段", "ny2-a02": "A02 · 联合读图"}.get(
                    trial["id"], trial["id"]
                ),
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
    for i, arm in enumerate(info):
        side = "new" if i else "old"
        strips = reports[max(0, i - 1)]["edge_strips_400px"]
        arm["bands"] = {
            key: (pair["iou"][side] if pair["iou"] else None) for key, pair in strips.items()
        }
    regions = boxes(masks, ref)
    fields = []
    with Image.open(path / "source.png") as source:
        if source.size != tuple(ref.shape[::-1]):
            raise ValueError("Source and frame sizes differ")
        ink = ink_evidence(np.asarray(source.convert("L")), [ref, *masks])
        fields.append(make_frame(source, ref, masks))
        for r in regions:
            fields.append(make_frame(source, ref, masks, r["box"]))
            x, y, x1, y1 = r["box"]
            region = np.s_[y:y1, x:x1]
            r["scores"] = [score(m[region], ref[region]) for m in masks]
    stats = dict(arms=info, regions=regions, ink=ink)
    (REPORTS / "spatial-audit.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    )
    template = (Path(__file__).with_name("map_report.html")).read_text()
    data = json.dumps(stats | {"frames": fields}, ensure_ascii=False, allow_nan=False).replace(
        "<", "\\u003c"
    )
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
