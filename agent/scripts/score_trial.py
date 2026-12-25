"""Offline new vs archived comparison. The caller supplies a trusted legacy directory."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from streetops.artifacts import verify
from streetops.config import USD, Settings, default_data
from streetops.contracts import load_inventory
from streetops.evaluation import evaluate_pair, score
from streetops.masks import digest, load_mask
from streetops.metrics import public_job
from streetops.provider import cost
from streetops.render import render
from streetops.store import Store

ROOT = Path(__file__).resolve().parents[1] / "evaluation"
POLICY = "sanborn-policy-v1-legacy-native"


def read(file):
    return json.loads(file.read_bytes())


def change(new, old):
    if old is None or new is None:
        return None
    return {
        "old": old,
        "new": new,
        "delta": new - old,
        "relative_change": (new - old) / old if old else None,
    }


def prepare_trial(trial, legacy, reference, store):
    plan = read(ROOT / "trials" / (trial + ".json"))
    setup = read(legacy / "setup.json")
    run = read(legacy / "execution.json")
    with store.connection() as con:
        job = con.execute("SELECT id FROM jobs WHERE actor='pilot' AND idem=?", (trial,)).fetchone()
    if not job:
        raise ValueError("Trial not found")
    job = job["id"]
    row = public_job(store, job)
    scan = store.cases / job / "input"
    if not (
        plan["reference_sha256"] == digest(reference)
        and plan["source_sha256"] == digest(scan) == row["source"] == setup["original_sha256"]
        and setup["agent"] == {"model": plan["model"], "effort": plan["effort"]}
        and row["model"] == plan["model"]
        and row["mode"] == run["mode"] == plan["mode"]
        and row["workflow"] == plan["workflow"]
        and not run["resumed"]
        and run["status"] == "completed"
        and row["name"] == plan["sheet"]
    ):
        raise ValueError("Not a matched trial")
    requests = [
        json.loads(line) for line in (legacy / "requests.jsonl").read_text().splitlines() if line
    ]
    if len(requests) != run["requests"] or any(
        x["model"] != plan["model"] or x["effort"] != plan["effort"] or x["status"] != "completed"
        for x in requests
    ):
        raise ValueError("Incomplete legacy cost records")
    kwargs = dict(
        sheet=plan["sheet"],
        source="manual_legacy",
        scan_sha256=plan["source_sha256"],
        policy=POLICY,
    )
    old = legacy / "mask.png"
    base = evaluate_pair(old, reference, **kwargs)
    if base["size_wh"] != [row["width"], row["height"]]:
        raise ValueError("Reference dimensions differ")
    prior = legacy / "inventory_r1.json"
    if not prior.is_file():
        prior = legacy / "legacy-plan.json"
    with Image.open(scan) as f:
        inv = load_inventory(read(prior), f.size)
        replay, alerts, roads = render(f.convert("RGB"), inv)
    pixels = int(np.count_nonzero((replay > 0) ^ load_mask(old)))
    if pixels:
        raise ValueError("Mismatch in legacy reconstruction")
    baseline = {
        "id": plan["baseline"],
        "source": "historical, first version, initial",
        "run_scope": run["seconds_scope"],
        "run_s": run["seconds"],
        "setup_s": setup["seconds"],
        "request_s": sum(x["seconds"] for x in requests),
        "requests": len(requests),
        "api_usd": sum(cost(x["usage"]) for x in requests) / USD,
        **{k: sum(x["usage"][k] for x in requests) for k in ("input_tokens", "output_tokens")},
        "cached_tokens": sum(
            x["usage"]["input_tokens_details"].get("cached_tokens", 0) for x in requests
        ),
        "usage_source_sha256": digest(legacy / "requests.jsonl"),
        "scores": base,
        "offline_render": {
            "plan_sha256": digest(prior),
            "pixel_differences": pixels,
            "roads": len(roads),
            "tiles": len(inv["tiles"]),
            "alerts": len(alerts),
        },
    }
    details = [
        {k: v for k, v in e["data"].items() if k != "id"}
        for e in row["events"]
        if e["kind"] == "model"
    ]
    if abs(row["spent_usd"] - sum(x["spent"] or 0 for x in details) / USD) > 1e-8:
        raise ValueError("Reconciliation record needed for this trial")
    new = {
        "id": trial,
        "workflow": row["workflow"],
        "job": "snapshot-" + trial,
        "mode": row["mode"],
        "sheet": row["name"],
        "model": row["model"],
        "effort": plan["effort"],
        "state_at_scoring": row["state"],
        "attempts": row["attempt"],
        "requests": row["requests"],
        "api_usd": row["spent_usd"],
        "pending_usd": row["pending_usd"],
        "metrics": row["metrics"],
        "calls": details,
        "error": row["error"],
        "scores": None,
    }
    if not row["revision"]:
        return {"baseline": baseline, "trial": new, "comparison": None, "release": "blocked"}
    record = store.revision(job, 1)
    path = verify(store, job, record) / "mask.png"
    result = evaluate_pair(path, reference, **kwargs)
    new.update(
        scores=result,
        roads=len(record["meta"]["roads"]),
        tiles=record["meta"]["tiles"],
        alerts=len(record["meta"]["alerts"]),
        revision_scored=1,
        manifest_sha256=record["manifest"],
    )
    if plan.get("primary_boundary"):
        info = record["meta"].get("boundary_info")
        if not info or info.get("rule") != plan["primary_boundary"]:
            raise ValueError("Predeclared boundary convention unavailable")
        new["boundary"] = info
        if record["meta"].get("has_ink_center"):
            other = verify(store, job, record, "ink-center.png") / "ink-center.png"
            new["secondary"] = {
                "name": "ink-center",
                "role": f"Diagnostic only, shares the complete {trial.removeprefix('ny2-').upper()} trace and spend",
                "scores": evaluate_pair(other, reference, **kwargs),
            }
    target = load_mask(reference)
    # Pre-existing Sanborn exit audit uses a 400-pixel lower strip. Add matching edge slices for diagnostics.
    slices = {}
    a, b = load_mask(old), load_mask(path)
    for label, sl in dict(
        top=np.s_[:400, :], bottom=np.s_[-400:, :], left=np.s_[:, :400], right=np.s_[:, -400:]
    ).items():
        r = target[sl]
        old_s = score(a[sl], r)
        new_s = score(b[sl], r)
        slices[label] = {k: change(new_s[k], old_s[k]) for k in ("iou", "fp", "fn")}
    changes = {
        k: change(result[k], base[k])
        for k in (
            "iou",
            "dice",
            "precision",
            "recall",
            "kappa",
            "fp",
            "fn",
            "boundary_f1_2",
            "boundary_f1_5",
            "boundary_f1_10",
        )
    }
    for k in ("requests", "api_usd"):
        changes[k] = change(new[k], baseline[k])
    for k in ("input_tokens", "output_tokens", "cached_tokens"):
        changes[k] = change(row["metrics"][k], baseline[k])
    changes["request_s"] = change(row["metrics"]["api_s"], baseline["request_s"])
    rules = read(ROOT / "profiles/pilot.json")["comparison"]
    quality = (
        changes["iou"]["delta"] >= -rules["iou_drop_max"]
        and changes["boundary_f1_5"]["delta"] >= -rules["boundary_f1_drop_max"]
    )
    return {
        "baseline": baseline,
        "trial": new,
        "comparison": changes,
        "edge_strips_400px": slices,
        "decision": {
            "pixel_non_regression": quality,
            "blind_reference": False,
            "paired_end_to_end_time": None,
            "topology_adjudicated": False,
            "human_workstudy": False,
            "reason": "Development sheet. Historical full agent run excluded setup. New job includes validation and delivery preparation. Worker times are descriptive. No human or topology sign-off.",
        },
        "release": "blocked",
    }


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial")
    p.add_argument("legacy", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--data", type=Path, default=default_data())
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    result = prepare_trial(a.trial, a.legacy, a.reference, Store(Settings(a.data)))
    if a.out:
        a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {"trial": a.trial, "release": result["release"], "changes": result["comparison"]},
            indent=2,
        )
    )
