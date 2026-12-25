"""Resolve a public trial alias only inside its matching local review ledger."""

import sqlite3
from contextlib import closing


def local_pilot(workspace, trial):
    uri = (workspace.resolve() / "streetops.sqlite3").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        job = db.execute(
            """SELECT j.id FROM jobs AS j JOIN revisions AS r ON j.id = r.job
               WHERE j.actor='pilot' AND j.idem=? AND r.rev=1 AND r.manifest=?""",
            (trial["id"], trial["manifest_sha256"]),
        ).fetchone()
    if job is None or trial["job"] != "snapshot-" + trial["id"]:
        raise ValueError("Matching private pilot workspace required")
    return job[0]
