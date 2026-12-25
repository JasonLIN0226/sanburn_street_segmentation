"""Run one preregistered, source-pinned pilot. No reference labels enter the worker."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from streetops.artifacts import submit
from streetops.config import EFFORT, MODEL, USD, Settings, default_data, dollars, workflow_version
from streetops.masks import digest
from streetops.metrics import public_job
from streetops.store import Conflict, Store
from streetops.worker import run_one

ROOT = Path(__file__).resolve().parents[1] / "evaluation"


def check_spec(trial, scan):
    if not re.fullmatch(r"[a-z0-9-]{4,36}", trial):
        raise ValueError("Bad trial name")
    spec = json.loads((ROOT / "trials" / (trial + ".json")).read_bytes())
    profile = json.loads((ROOT / "profiles/pilot.json").read_bytes())
    if not all(
        (
            spec["id"] == trial,
            spec["model"] == profile["model"] == MODEL,
            spec["effort"] == profile["reasoning_effort"] == EFFORT,
            spec["sheet"] in profile["allowed_sheets"],
            len(profile["allowed_sheets"]) <= 3,
            spec.get("transport", "http") in ("http", "websocket"),
            spec["mode"] in ("initial", "max"),
            spec["workflow"] == workflow_version(),
            0 < spec["cap_usd"] <= profile["job_limit_usd"] <= 3,
            0 < profile["budget_usd"] <= 50,
            spec["source_sha256"] == digest(scan),
            spec["hypothesis"],
            spec["evidence"],
            spec["stop"],
        )
    ):
        raise ValueError("Trial mismatch. Check profile, frozen input, workflow and caps.")
    return spec, profile


def run(trial, scan, paid=False):
    spec, profile = check_spec(trial, scan)
    if not paid:
        return {"valid": True, "id": trial, "inference": False}
    # The pilot deliberately ignores alternative data directories to retain one ledger.
    key = Path(os.environ["STREETOPS_KEY_FILE"]).expanduser().resolve()
    settings = Settings(
        data=default_data(),
        live=True,
        budget=dollars(profile["budget_usd"]),
        job_cap=dollars(profile["job_limit_usd"]),
        api_key_file=key,
        transport=spec.get("transport", "http"),
    )
    store = Store(settings)
    with store.connection() as con:
        previous = con.execute(
            "SELECT id,state FROM jobs WHERE actor='pilot' AND idem=?", (trial,)
        ).fetchone()
        if previous:
            return {"skipped": "This trial already exists", **dict(previous)}
        if con.execute(
            "SELECT 1 FROM jobs WHERE mode!='replay' AND state IN ('running','queued','needs_check')"
        ).fetchone():
            raise Conflict("Unfinished model task in this ledger")
        if con.execute(
            "SELECT 1 FROM jobs WHERE mode!='replay' AND source=? AND json_extract(config,'$.workflow')=? AND mode=?",
            (spec["source_sha256"], spec["workflow"], spec["mode"]),
        ).fetchone():
            raise Conflict("Same workflow, mode and source already tested")
    if store.ledger()["pending"]:
        raise Conflict("Unreconciled reservation")
    settings.credentials()
    with scan.open("rb") as src:
        job = submit(
            store,
            src,
            spec["sheet"],
            spec["mode"],
            "pilot",
            trial,
            confirm=True,
            cap=dollars(spec["cap_usd"]),
        )
    row = store.job(job)
    if row["source"] != spec["source_sha256"] or row["config"]["workflow"] != spec["workflow"]:
        store.control(job, "pilot", "cancel")
        raise Conflict("Staged inputs changed")
    print(
        json.dumps(
            {
                "trial": trial,
                "job": job,
                "cap_usd": spec["cap_usd"],
                "remaining_usd": store.ledger()["available"] / USD,
            }
        ),
        flush=True,
    )
    run_one(store, job)
    j = public_job(store, job)
    return {
        k: j[k]
        for k in (
            "id",
            "state",
            "stage",
            "error",
            "requests",
            "spent_usd",
            "pending_usd",
            "metrics",
        )
    }


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial")
    p.add_argument("scan", type=Path)
    p.add_argument("--confirm-paid", action="store_true")
    a = p.parse_args()
    result = run(a.trial, a.scan, a.confirm_paid)
    print(json.dumps(result, indent=2))
    if result.get("state", "review") not in ("review", "approved", "rejected"):
        raise SystemExit(2)
