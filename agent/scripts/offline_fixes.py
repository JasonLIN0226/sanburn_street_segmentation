"""Recheck the two frozen NY2 drafts, including an unnecessarily rejected tool proposal.

Use only stored inputs and existing function results. Nothing here calls the provider.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.pilot_ids import local_pilot
from streetops.artifacts import verify
from streetops.config import USD, Settings, default_data
from streetops.contracts import Sheet, check_plan
from streetops.evaluation import score
from streetops.masks import digest, load_mask
from streetops.render import render
from streetops.store import Store
from streetops.surface import inner_surface

ROOT = Path(__file__).resolve().parents[1] / "evaluation"
KEYS = [
    "iou",
    "precision",
    "recall",
    "boundary_f1_2",
    "boundary_f1_5",
    "boundary_f1_10",
    "fp",
    "fn",
]


def grade(mask, ref):
    row = score(mask > 0, ref)
    return {k: row[k] for k in KEYS}


def analyze(store, reference):
    report = {
        "scope": "Development only, fixed A01/A02 proposals on a single nonblind scan",
        "new_inference": False,
        "reference_sha256": digest(reference),
        "arms": {},
    }
    target = load_mask(reference)
    for arm in ["ny2-a01", "ny2-a02"]:
        plan = json.loads((ROOT / "trials" / (arm + ".json")).read_bytes())
        old = json.loads((ROOT / "reports" / (arm + ".json")).read_bytes())["trial"]
        job = local_pilot(store.root, old)
        folder = verify(store, job, store.revision(job, 1))
        scan = store.cases / job / "input"
        if (
            digest(scan) != plan["source_sha256"]
            or digest(reference) != plan["reference_sha256"]
            or old["workflow"] != plan["workflow"]
            or digest(folder / "manifest.json") != old["manifest_sha256"]
        ):
            raise ValueError("Inputs changed")
        with Image.open(scan) as im:
            image = im.convert("RGB")
        first = load_mask(folder / "mask.png").astype(np.uint8) * 255
        inventory = json.loads((folder / "inventory.json").read_bytes())
        if arm == "ny2-a02":
            with store.connection() as db:
                rows = db.execute(
                    "select step,result,spent from calls where job=? and state='done' order by started",
                    (job,),
                ).fetchall()
            if [x["step"] for x in rows] != ["sheet.0.0", "sheet.1.0", "sheet.1.1"]:
                raise ValueError("Unexpected recorded trajectory")
            raw = json.loads(rows[1]["result"])
            if raw["name"] != "record_sheet":
                raise ValueError("Unexpected tool")
            sheet = Sheet.model_validate(raw["arguments"])
            inv = check_plan(sheet.plan, sheet.observations, image.size)
            draft_ids = {x for note in sheet.observations for x in note.roads}
            rerendered, _, _ = render(image, inv)
            delta = int(np.count_nonzero(rerendered != first))
            report["recorded_repair"] = {
                "arm": arm,
                "observed_road_ids": len(draft_ids),
                "roads": len(inv["roads"]),
                "extra_non_roads_retained_for_review": sum(
                    x.id not in draft_ids for x in sheet.plan.dismissed
                ),
                "pixel_differences_without_repair": delta,
                "total_pixels": first.size,
                "actual_repair_usd": rows[2]["spent"] / USD,
                "counterfactual_first_two_calls_usd": sum(x["spent"] for x in rows[:2]) / USD,
                "note": "The entire repair was paid. Exact pixel equality concerns rasterization only. Explanations and alerts can differ.",
            }
            if delta:
                raise ValueError("Rejected plan differs from accepted plan")
        candidate, info = inner_surface(image, first, inventory)
        if info["fallback"] or np.any(candidate > first):
            raise ValueError("Unsafe boundary transform")
        before = grade(first, target)
        if before != {k: old["scores"][k] for k in KEYS}:
            raise ValueError("Current scorer disagrees with frozen report")
        after = grade(candidate, target)
        report["arms"][arm] = {
            "before": before,
            "after": after,
            "delta": {k: after[k] - before[k] for k in KEYS},
            "boundary": info,
            "source_sha256": digest(scan),
        }
        del image, first, candidate
    report["both_development_checks_pass"] = all(
        r["delta"]["iou"] > 0
        and r["delta"]["boundary_f1_5"] > 0
        and r["boundary"]["before_components_holes"] == r["boundary"]["after_components_holes"]
        for r in report["arms"].values()
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("--data", type=Path, default=default_data())
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = json.dumps(
        analyze(Store(Settings(args.data)), args.reference), indent=2, allow_nan=False
    )
    if args.out:
        args.out.write_text(result + "\n")
    print(result)
