"""Crash and restart isolated workers using completed tool calls from one local run.

Only the published trial manifest, original input and completed tool checkpoints are read.
No labels, worker credentials or network client. The scratch ledger is never used for billing.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import closing
from pathlib import Path

from scripts.pilot_ids import local_pilot
from streetops.artifacts import verify
from streetops.config import EFFORT, MODEL, Settings, default_data, workflow_version
from streetops.masks import digest
from streetops.provider import Gateway
from streetops.store import Store
from streetops.worker import run_one

REPORTS = Path(__file__).resolve().parents[1] / "evaluation" / "reports"
INTERRUPTED = 73


class Unfunded(Settings):
    def credentials(self):
        raise RuntimeError("Checkpoint drills have no credentials")


class ReadCheckpoints(Gateway):
    # Use the production call() to rebuild the full request fingerprint, including all crops.
    # No parent __init__, no HTTP client, and no fallback for a missing receipt.
    def __init__(self, store, item):
        self.store = store
        self.job = item["id"]
        self.token = item["lease"]
        self.model = item["config"].get("model", MODEL)
        self.effort = item["config"].get("effort", EFFORT)
        self.session = None

    def _count(self, payload):
        raise RuntimeError("Missing checkpoint. Offline only.")

    def close(self):
        pass


class CrashAtRender(Store):
    def trace(self, job, token, kind, data=None, stage=None):
        super().trace(job, token, kind, data, stage)
        if kind == "stage" and stage == "render":
            # Only in the disposable subprocess. Leave its committed lease in the database.
            os._exit(INTERRUPTED)


def config(root):
    # The worker needs the initial-mode queue. No new reservations can fit this ledger.
    return Unfunded(Path(root), live=True, budget=0, job_cap=0)


def child():
    def offline(event, args):
        if event in ("socket.connect", "socket.getaddrinfo"):
            raise RuntimeError("Network disabled in checkpoint drill")

    sys.addaudithook(offline)
    root, job, action = sys.argv[1:]
    root = Path(root)
    if not root.name.startswith("streetops-drill-") or (root / "fixture").read_text() != job:
        raise RuntimeError("Missing throwaway workspace")
    cls = CrashAtRender if action == "crash" else Store
    scratch = cls(config(root))
    row = scratch.job(job)
    if row["actor"] != "fixture" or row["cap"] or scratch.ledger()["budget"]:
        raise ValueError("Not a replay fixture")
    if run_one(scratch, job, gateway_factory=ReadCheckpoints) != "review":
        raise RuntimeError("Offline recovery failed closed")


def invoke(root, job, action):
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from scripts.checkpoint_drill import child; child()",
            str(root),
            job,
            action,
        ],
        # Import the same checkout, without inheriting credentials or a caller PYTHONPATH.
        cwd=Path(__file__).resolve().parents[1],
        env={
            key: os.environ[key]
            for key in ("HOME", "PATH", "TMPDIR", "LANG", "SYSTEMROOT")
            if key in os.environ
        },
        timeout=180,
        check=False,
    )
    expected = INTERRUPTED if action == "crash" else 0
    if proc.returncode != expected:
        raise RuntimeError(f"Unexpected {action} status {proc.returncode}")


def exercise(workspace, job, expected_manifest):
    if not re.fullmatch("[a-f0-9]{32}", job):
        raise ValueError("Unknown source job")
    db = workspace.resolve() / "streetops.sqlite3"
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as source:
        source.row_factory = sqlite3.Row
        source.execute("BEGIN")
        item = Store._job(source, job)
        rev = source.execute("SELECT * FROM revisions WHERE job=? AND rev=1", (job,)).fetchone()
        saved = source.execute(
            "SELECT step,signature,result,state FROM calls WHERE job=? ORDER BY started", (job,)
        ).fetchall()
    if (
        not rev
        or rev["manifest"] != expected_manifest
        or item["config"]["workflow"] != workflow_version()
        or item["mode"] != "initial"
        or not saved
        or any(r["state"] != "done" for r in saved)
    ):
        raise ValueError("Expected a matching committed initial draft and completed checkpoints")
    original = workspace / "cases" / job
    version = original / rev["folder"]
    manifest = version / "manifest.json"
    if (
        not version.resolve().is_relative_to(original.resolve())
        or digest(manifest) != expected_manifest
    ):
        raise ValueError("Draft manifest changed")
    data = json.loads(manifest.read_bytes())
    if data["job"] != job or data["source_sha256"] != item["source"] or data["revision"] != 1:
        raise ValueError("Wrong input or version")
    with tempfile.TemporaryDirectory(prefix="streetops-drill-") as temp:
        root = Path(temp)
        (root / "fixture").write_text(job)
        store = Store(config(root))
        folder = store.cases / job
        folder.mkdir()
        shutil.copyfile(original / "input", folder / "input")
        if digest(folder / "input") != item["source"]:
            raise ValueError("Wrong source digest")
        store.submit(
            job,
            item["name"],
            "initial",
            "fixture",
            item["source"],
            [item["width"], item["height"]],
            item["config"],
            0,
            "fixture",
        )
        with store.connection(True) as con:
            for r in saved:
                con.execute(
                    """INSERT INTO calls(id,job,step,signature,reserved,spent,state,started,ended,usage,result)
                     VALUES(?,?,?,?,0,0,'done',?,?,?,?)""",
                    (
                        uuid.uuid4().hex,
                        job,
                        r["step"],
                        r["signature"],
                        time.time(),
                        time.time(),
                        "{}",
                        r["result"],
                    ),
                )
        before = store.ledger()
        invoke(root, job, "crash")
        stopped = store.job(job)
        if (
            stopped["state"] != "running"
            or stopped["stage"] != "render"
            or stopped["revision"]
            or stopped["attempt"] != 1
        ):
            raise RuntimeError("Unexpected crash position")
        with store.connection(True) as con:
            # Accelerate only the lease clock in the isolated replica.
            con.execute("UPDATE jobs SET lease_until=0 WHERE id=?", (job,))
        invoke(root, job, "recover")
        events = store.events(job)
        kinds = [e["kind"] for e in events]
        done = store.job(job)
        final = verify(store, job, store.revision(job, 1))
        steps = [r["step"] for r in saved]
        reused = [e["data"]["step"] for e in events if e["kind"] == "checkpoint_reused"]
        if (
            done["attempt"] != 2
            or done["revision"] != 1
            or done["state"] != "review"
            or store.decision(job)
            or kinds.count("lease_expired") != 1
            or kinds.count("draft") != 1
            or kinds.count("rendered") != 1
            or reused != steps * 2
            or {"reserved", "model", "counted"} & set(kinds)
            or before != store.ledger()
        ):
            raise RuntimeError("Recovery or metering invariant failed")
        outputs = ["mask.png", "inventory.json", "labelme.json", "review.json"]
        if data.get("has_ink_center"):
            outputs.append("ink-center.png")
        if any(data["files"][name] != digest(final / name) for name in outputs):
            raise RuntimeError("Recovered output differs from first draft")
        return dict(
            scope="offline checkpoint replay in an isolated workspace, process exit before rendering, accelerated lease expiry",
            workflow=data["workflow"],
            source_sha256=item["source"],
            revision_one_manifest=expected_manifest,
            saved_checkpoints=len(steps),
            steps_reused_on_restart=steps,
            process_attempts=done["attempt"],
            drafts_published=kinds.count("draft"),
            recognized_lease_expiries=kinds.count("lease_expired"),
            new_count_requests=kinds.count("counted"),
            new_generation_requests=kinds.count("model"),
            new_reservations=kinds.count("reserved"),
            byte_identical=outputs,
            draft_mask_sha256=digest(final / "mask.png"),
            approval=None,
        )


def trial(workspace):
    receipt = json.loads((REPORTS / "a03-ws-receipt.json").read_bytes())
    report = REPORTS / "ny2-a03-ws.json"
    if receipt["report_sha256"] != digest(report):
        raise ValueError("A03.1 report changed")
    t = json.loads(report.read_bytes())["trial"]
    if t["job"] != receipt["job"] or receipt["version_one"] != t["manifest_sha256"]:
        raise ValueError("Wrong archived result")
    result = exercise(workspace, local_pilot(workspace, t), receipt["version_one"])
    if (
        t["scores"]["prediction_sha256"] != result["draft_mask_sha256"]
        or t["requests"] != result["saved_checkpoints"]
    ):
        raise ValueError("Expected all A03.1 steps and the submitted mask")
    return result | {"trial": "ny2-a03-ws"}


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=default_data())
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    report = json.dumps(trial(args.data), indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(report)
    print(report)
