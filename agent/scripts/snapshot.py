"""Copy a quiescent, trusted workspace to a new private directory or verify an existing copy.

Never connect a restored copy to a model provider until its ledger has been reconciled.
The destination is not a new budget. No user registry or external files are copied.
"""

import argparse
import json
import os
import re
import shutil
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from streetops.artifacts import MANDATORY
from streetops.masks import digest, json_bytes

DB = "streetops.sqlite3"
SIDECAR = "snapshot.json"


def index_files(con):
    version = con.execute("pragma user_version").fetchone()[0]
    if version not in (1, 2):
        raise ValueError("Unexpected schema")
    if version == 2:
        tables = {v[0] for v in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if (
            not {"turns", "delays", "provider_gate"} <= tables
            or not con.execute(
                "SELECT 1 FROM provider_gate WHERE id=1 AND failures>=0 AND until>=0"
            ).fetchone()
        ):
            raise ValueError("Incomplete scheduling state")
    if (
        con.execute("pragma integrity_check").fetchall() != [("ok",)]
        or con.execute("pragma foreign_key_check").fetchone()
    ):
        raise ValueError("Corrupt database")
    if (
        con.execute(
            "select 1 from jobs where state in ('running','queued','needs_check')"
        ).fetchone()
        or con.execute("select 1 from calls where spent is null").fetchone()
    ):
        raise ValueError("Require a drained queue and reconciled ledger")
    files = {}
    total = 0
    jobs = con.execute("select id,source,config,revision,state from jobs").fetchall()
    for job, source, config, rev, state in jobs:
        if not re.fullmatch("[0-9a-f]{32}", job):
            raise ValueError("Bad job identifier")
        folder = Path("cases") / job
        files[folder / "input"] = source
        cfg = json.loads(config)
        if "inventory_sha256" in cfg:
            files[folder / "replay.json"] = cfg["inventory_sha256"]
        revisions = con.execute(
            "select rev,folder,manifest,mask from revisions where job=? order by rev", (job,)
        ).fetchall()
        if [r[0] for r in revisions] != list(range(1, rev + 1)):
            raise ValueError("Missing revision")
        total += len(revisions)
        for n, name, sha, mask in revisions:
            if not re.fullmatch("v[0-9a-f]{32}", name):
                raise ValueError("Bad revision directory")
            files[folder / name / "manifest.json"] = (sha, job, n, source, mask)
        decision = con.execute("select decision from decisions where job=?", (job,)).fetchone()
        if state in ("approved", "rejected"):
            action = "approve" if state == "approved" else "reject"
            if not decision or not revisions:
                raise ValueError("Missing decision")
            d = json.loads(decision[0])
            if (
                d["action"] != action
                or d["revision"] != rev
                or d["manifest_sha256"] != revisions[-1][2]
                or d["mask_sha256"] != revisions[-1][3]
            ):
                raise ValueError("Decision does not match revision")
        elif decision:
            raise ValueError("Unexpected decision")
    spend = con.execute("select coalesce(sum(spent),0) from calls").fetchone()[0]
    return files, dict(jobs=len(jobs), revisions=total, spent_nano_usd=spend)


def check_file(root, rel, sha):
    path = root / rel
    if not path.is_file() or path.resolve() != path or digest(path) != sha:
        raise ValueError(f"Missing, linked or corrupt artifact {rel}")
    return path


def scan(root, dbfile, dest=None):
    with closing(sqlite3.connect(dbfile.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        files, totals = index_files(db)
    count = 0
    while files:
        key, expected = files.popitem()
        sha = expected[0] if isinstance(expected, tuple) else expected
        original = check_file(root, key, sha)
        if dest is not None:
            (dest / key.parent).mkdir(mode=0o700, parents=True, exist_ok=True)
            shutil.copyfile(original, dest / key)
            (dest / key).chmod(0o600)
            check_file(dest, key, sha)
        if isinstance(expected, tuple):
            _, job, n, src, mask = expected
            m = json.loads(original.read_bytes())
            required = MANDATORY | ({"mask.tif"} if m["geo"] else set())
            if m.get("has_ink_center"):
                required = required | {"ink-center.png"}
            if (
                m["job"] != job
                or m["revision"] != n
                or m["source_sha256"] != src
                or set(m["files"]) != required
                or m["files"]["mask.png"] != mask
            ):
                raise ValueError("Revision manifest mismatch")
            for part, h in m["files"].items():
                files[key.parent / part] = h
        count += 1
    return totals | dict(format="streetops-snapshot/v1", db_sha256=digest(dbfile), files=count)


def verify(path):
    root = path.resolve()
    sidecar = root / SIDECAR
    db = root / DB
    if sidecar.is_symlink() or db.is_symlink() or (root / (DB + "-wal")).exists():
        raise ValueError("Check an unopened, self-contained snapshot only")
    doc = json.loads(sidecar.read_bytes())
    if digest(db) != doc["db_sha256"] or scan(root, db) != doc:
        raise ValueError("Snapshot verification failed")
    return doc


def capture(source, target):
    source = source.resolve()
    target = target.absolute()
    db = source / DB
    if (
        target.exists()
        or target.is_symlink()
        or target.resolve().is_relative_to(source)
        or not db.is_file()
        or db.resolve() != db
    ):
        raise ValueError("Choose a new, separate destination and an existing trusted database")
    with tempfile.TemporaryDirectory(prefix=".streetops-snapshot-", dir=target.parent) as temp:
        staging = Path(temp).resolve() / "copy"
        staging.mkdir(mode=0o700)
        (staging / "cases").mkdir(mode=0o700)
        with (
            closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as src,
            closing(sqlite3.connect(staging / DB)) as dst,
        ):
            src.backup(dst)
            dst.execute("pragma journal_mode=delete")
        (staging / DB).chmod(0o600)
        doc = scan(source, staging / DB, staging)
        (staging / SIDECAR).write_bytes(json_bytes(doc) + b"\n")
        verify(staging)
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        staging.rename(target)
    return doc


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--from-workspace", type=Path)
    args = parser.parse_args()
    if args.from_workspace:
        obj = capture(args.from_workspace, args.destination)
    else:
        obj = verify(args.destination)
    print(json.dumps(obj, indent=2))
