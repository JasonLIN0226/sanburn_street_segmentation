"""Regrade stored, immutable revision-one masks. Reference files never enter the worker."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from scripts.pilot_ids import local_pilot
from streetops.artifacts import verify
from streetops.config import Settings, default_data
from streetops.evaluation import evaluate_manifest
from streetops.masks import digest, load_mask
from streetops.store import Store

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "evaluation" / "reports"


def read(path):
    return json.loads(path.read_bytes())


def regrade(store, reference, companion, out):
    if not np.array_equal(load_mask(reference), load_mask(companion)):
        raise ValueError("Companion and reference differ")
    out.mkdir(mode=0o700, exist_ok=True, parents=True)
    checks = []
    for item in read(REPORTS / "pilot-receipts.json")["jobs"]:
        arm = item["id"]
        report = REPORTS / (arm + ".json")
        if item["report_sha256"] != digest(report):
            raise ValueError("Unexpected report hash")
        sample = read(report)["trial"]
        if not sample["scores"]:
            checks.append(dict(arm=arm, valid=None))
            continue
        job = local_pilot(store.root, sample)
        record = store.revision(job, 1)
        path = verify(store, job, record)
        files = {
            "scan": store.cases / job / "input",
            "reference": reference,
            "prediction": path / "mask.png",
        }
        if record["manifest"] != item["version_one"]:
            raise ValueError("Unexpected revision")
        score = sample["scores"]
        row = {k: score[k] for k in ("sheet", "policy", "split", "source")}
        for name, file in files.items():
            row[name] = str(file.resolve())
            row[name + "_sha256"] = score[name + "_sha256"]
        manifest = out / (arm + ".json")
        manifest.write_text(json.dumps([row], indent=2) + "\n")
        result = evaluate_manifest(manifest)
        if result["records"] != [score]:
            raise ValueError("Native regrade differed from published results")
        (out / (arm + ".scores.json")).write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
        checks.append(
            dict(arm=arm, valid=True, iou=score["iou"], boundary_f1_5=score["boundary_f1_5"])
        )
    return checks


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("companion", type=Path)
    parser.add_argument("--data", type=Path, default=default_data())
    parser.add_argument("--out", type=Path, default=ROOT / ".local-eval")
    args = parser.parse_args()
    print(
        json.dumps(
            regrade(Store(Settings(args.data)), args.reference, args.companion, args.out), indent=2
        )
    )
