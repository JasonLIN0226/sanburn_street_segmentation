"""Single-host control plane with transactional submission, leases and a cost ledger."""

from __future__ import annotations

import json
import random
import sqlite3
import time
import uuid
from contextlib import contextmanager

from . import scheduling
from .config import LEAN_MODES, MAX_CALLS, Settings
from .masks import fingerprint, json_bytes

# These releases use the same survey prompts, validators and receipt format.
# Keep the migration explicit. Unknown workflows never qualify by recency alone.
A07_SURVEY_WORKFLOW = "9c753f08ebd66c008dd1f70ba9907fb19f15f1c38fc964ccd02737688d7697a5"
A071_SURVEY_WORKFLOW = "ab5cf02a70a344dc433ad59b3804d4136699a744cf3162bdb5e459e025bcf1d7"
A08_SURVEY_WORKFLOW = "35ed00619db79c980949f7b58b8f65af7041d189476c4a2bcc7da84b158f1fda"


class Conflict(Exception):
    """The request refers to stale state or violates an execution precondition."""


class LostLease(Conflict):
    pass


class QueueFull(Conflict):
    """Retry the same idempotent request once a lane has capacity."""


class InvalidCheckpoint(Conflict):
    """A paid step already returned an unusable result in this recovery cycle."""


class Limit(Conflict):
    pass


def encode(data):
    return json_bytes(data).decode()


DDL = (
    """
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS jobs(
 id TEXT PRIMARY KEY, name TEXT NOT NULL, mode TEXT NOT NULL, state TEXT NOT NULL,
 stage TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL, started REAL,
 ready REAL, decided REAL, actor TEXT NOT NULL, source TEXT NOT NULL,
 width INTEGER NOT NULL, height INTEGER NOT NULL, config TEXT NOT NULL,
 cap INTEGER NOT NULL, attempt INTEGER NOT NULL DEFAULT 0, lease TEXT,
 lease_until REAL, revision INTEGER NOT NULL DEFAULT 0, error TEXT,
 idem TEXT NOT NULL, request_hash TEXT NOT NULL, UNIQUE(actor,idem));
CREATE INDEX IF NOT EXISTS queue ON jobs(state,created);
CREATE TABLE IF NOT EXISTS events(
 seq INTEGER PRIMARY KEY AUTOINCREMENT, job TEXT NOT NULL REFERENCES jobs(id),
 at REAL NOT NULL, who TEXT NOT NULL, kind TEXT NOT NULL, data TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS event_job ON events(job,seq);
CREATE TABLE IF NOT EXISTS calls(
 id TEXT PRIMARY KEY, job TEXT NOT NULL REFERENCES jobs(id),step TEXT NOT NULL,
 signature TEXT NOT NULL, reserved INTEGER NOT NULL, spent INTEGER, state TEXT NOT NULL,
 started REAL NOT NULL, ended REAL, usage TEXT, result TEXT);
CREATE INDEX IF NOT EXISTS by_step ON calls(job,step,state);
CREATE INDEX IF NOT EXISTS survey_lookup ON calls(signature,ended DESC)
 WHERE step='survey.0' AND state='done';
CREATE UNIQUE INDEX IF NOT EXISTS one_result ON calls(job,step) WHERE state='done';
CREATE TABLE IF NOT EXISTS revisions(
 job TEXT NOT NULL REFERENCES jobs(id),rev INTEGER NOT NULL, folder TEXT NOT NULL,
 manifest TEXT NOT NULL, mask TEXT NOT NULL, meta TEXT NOT NULL, actor TEXT NOT NULL,
 created REAL NOT NULL, PRIMARY KEY(job,rev));
CREATE TABLE IF NOT EXISTS decisions(
 job TEXT PRIMARY KEY REFERENCES jobs(id),rev INTEGER NOT NULL, actor TEXT NOT NULL,
 at REAL NOT NULL, decision TEXT NOT NULL);
"""
    + scheduling.SCHEMA
    + "\nPRAGMA user_version=2;"
)


def local_contention(error):
    # Extended SQLite errors retain their primary code in the low byte.
    return (getattr(error, "sqlite_errorcode", 0) & 255) in (
        sqlite3.SQLITE_BUSY,
        sqlite3.SQLITE_LOCKED,
    )


class Store:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.root = settings.data.resolve()
        self.root.mkdir(exist_ok=True, parents=True, mode=0o700)
        self.db = self.root / "streetops.sqlite3"
        self.cases = self.root / "cases"
        self.cases.mkdir(exist_ok=True, mode=0o700)
        # WAL negotiation can report BUSY immediately, before SQLite starts
        # its normal busy timeout. Retry only the idempotent open transaction,
        # on a fresh connection, before a task or model call can be claimed.
        deadline = time.monotonic() + 15
        for attempt in range(7):
            try:
                self._initialize(max(0.0, deadline - time.monotonic()))
                break
            except sqlite3.OperationalError as error:
                left = deadline - time.monotonic()
                if not local_contention(error) or attempt == 6 or left <= 0:
                    raise
                time.sleep(min(left, random.uniform(0.025, 0.05) * 2**attempt))

    def _initialize(self, timeout):
        settings = self.settings
        with self.connection(timeout=timeout) as con:
            if con.execute("PRAGMA user_version").fetchone()[0] not in (0, 1, 2):
                raise RuntimeError("Unsupported database version")
            if con.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                raise RuntimeError("A WAL-capable local database is required")
            con.executescript("BEGIN IMMEDIATE;\n" + DDL)
            con.execute("INSERT OR IGNORE INTO settings VALUES ('budget',?)", (settings.budget,))
            con.execute(
                "UPDATE settings SET value=min(value,?) WHERE key='budget'", (settings.budget,)
            )

    @contextmanager
    def connection(self, write=False, *, timeout=15):
        con = sqlite3.connect(self.db, timeout=timeout, isolation_level=None)
        con.row_factory = sqlite3.Row
        try:
            con.execute("PRAGMA foreign_keys=ON")
            con.execute("PRAGMA synchronous=FULL")
            if write:
                con.execute("BEGIN IMMEDIATE")
            yield con
            con.commit()
        except BaseException:
            con.rollback()
            raise
        finally:
            con.close()

    @staticmethod
    def _event(con, job, who, kind, data=None):
        con.execute(
            "INSERT INTO events(job,at,who,kind,data) VALUES(?,?,?,?,?)",
            (job, time.time(), who, kind, encode(data or {})),
        )

    @staticmethod
    def _job(con, job):
        row = con.execute("SELECT * FROM jobs WHERE id=?", (job,)).fetchone()
        if not row:
            raise KeyError("Unknown job")
        return dict(row) | {"config": json.loads(row["config"])}

    def job(self, job):
        with self.connection() as con:
            return self._job(con, job)

    def _admit(self, con, mode):
        total = con.execute(
            """SELECT count(*) FROM jobs WHERE state IN ('queued','running')
               AND (mode='replay')=?""",
            (mode == "replay",),
        ).fetchone()[0]
        lane = "replay_limit" if mode == "replay" else "live_limit"
        limit = scheduling.ceiling(con, lane, self.settings.lane_limit, reset=not total, pin=True)
        if mode != "replay":
            scheduling.ceiling(
                con, "live_slots", self.settings.live_slots, reset=not total, pin=True
            )
        if total >= limit:
            raise QueueFull("Task queue full. Retry later with the same idempotency key.")

    def submit(self, job, name, mode, actor, sha, size, config, cap, idem):
        if not idem or len(idem) > 128:
            raise ValueError("Invalid idempotency key")
        sig = fingerprint([name, mode, sha, size, config, cap])
        with self.connection(True) as con:
            known = con.execute(
                "SELECT id,request_hash FROM jobs WHERE actor=? AND idem=?", (actor, idem)
            ).fetchone()
            if known:
                if sig != known["request_hash"]:
                    raise Conflict("Idempotency key reused with different input")
                return known["id"]
            self._admit(con, mode)
            now = time.time()
            con.execute(
                """INSERT INTO jobs(id,name,mode,state,stage,created,updated,actor,source,
                          width,height,config,cap,idem,request_hash)
                          VALUES(?,?,?,'queued','submitted',?,?,?,?,?,?,?,?,?,?)""",
                (job, name, mode, now, now, actor, sha, *size, encode(config), cap, idem, sig),
            )
            self._event(
                con,
                job,
                actor,
                "submitted",
                {"mode": mode, "workflow": config["workflow"], "source": sha},
            )
        return job

    def claim(self, only=None):
        with self.connection(True) as con:
            now = time.time()
            for row in con.execute(
                "SELECT id,attempt FROM jobs WHERE state='running' AND lease_until<=?", (now,)
            ).fetchall():
                job = row["id"]
                pending = con.execute(
                    "SELECT 1 FROM calls WHERE job=? AND state IN ('pending','unknown')", (job,)
                ).fetchone()
                state = (
                    "needs_check" if pending else ("failed" if row["attempt"] >= 3 else "queued")
                )
                message = {
                    "queued": None,
                    "failed": "Repeated worker interruption",
                    "needs_check": "Uncertain model charge after interruption",
                }[state]
                con.execute(
                    "UPDATE jobs SET state=?,updated=?,lease=NULL,lease_until=NULL,error=? WHERE id=?",
                    (state, now, message, job),
                )
                self._event(con, job, "system", "lease_expired", {"next": state})
            token = uuid.uuid4().hex
            job = scheduling.select(con, self.settings, only, token, now)
            if job is None:
                return None
            con.execute(
                """UPDATE jobs SET state='running',lease=?,lease_until=?,attempt=attempt+1,
                         started=COALESCE(started,?),updated=?,error=NULL WHERE id=?""",
                (token, now + self.settings.lease_seconds, now, now, job),
            )
            self._event(con, job, "worker", "claimed")
            return self._job(con, job)

    def _owned(self, con, job, token):
        item = self._job(con, job)
        if (
            item["state"] != "running"
            or not token
            or item["lease"] != token
            or item["lease_until"] <= time.time()
        ):
            raise LostLease("Worker no longer owns job")
        return item

    def check(self, job, token):
        with self.connection() as con:
            self._owned(con, job, token)

    def check_provider(self, job, token):
        with self.connection() as con:
            self._owned(con, job, token)
            scheduling.check_gate(con, token, time.time())

    def pause_provider(self, job, token, seconds=0):
        """Called on a failed token count, before any billable generation."""
        with self.connection(True) as con:
            self._owned(con, job, token)
            until = scheduling.trip(con, time.time(), seconds)
            self._event(con, job, "worker", "provider_paused", {"until": until})

    def heartbeat(self, job, token):
        with self.connection(True) as con:
            self._owned(con, job, token)
            # A wedged process can still have a healthy heartbeat thread.
            started = con.execute(
                "SELECT at FROM events WHERE job=? AND kind='claimed' ORDER BY seq DESC LIMIT 1",
                (job,),
            ).fetchone()[0]
            deadline = started + self.settings.attempt_seconds
            until = min(deadline, time.time() + self.settings.lease_seconds)
            con.execute("UPDATE jobs SET lease_until=? WHERE id=?", (until, job))

    def trace(self, job, token, kind, data=None, stage=None):
        with self.connection(True) as con:
            self._owned(con, job, token)
            if stage:
                data = {**(data or {}), "stage": stage}
                con.execute(
                    "UPDATE jobs SET stage=?,updated=? WHERE id=?", (stage, time.time(), job)
                )
            self._event(con, job, "worker", kind, data)

    def fail(self, job, token, reason, *, temporary=None):
        with self.connection(True) as con:
            item = self._owned(con, job, token)
            uncertain = con.execute(
                "SELECT 1 FROM calls WHERE job=? AND state IN ('pending','unknown')", (job,)
            ).fetchone()
            if temporary and not uncertain and item["mode"] != "replay":
                now = time.time()
                details = scheduling.defer(con, item, temporary.reason, now)
                if details:
                    con.execute(
                        """UPDATE jobs SET state='queued',stage='backoff',lease=NULL,
                           lease_until=NULL,updated=?,error=NULL WHERE id=?""",
                        (now, job),
                    )
                    self._event(con, job, "worker", "deferred", details)
                    return
                reason = "Automatic recovery exhausted. Check provider status before retry."
            state = "needs_check" if uncertain else "failed"
            con.execute(
                "UPDATE jobs SET state=?,lease=NULL,lease_until=NULL,updated=?,error=? WHERE id=?",
                (state, time.time(), reason, job),
            )
            self._event(con, job, "worker", state, {"reason": reason})

    def control(self, job, actor, action):
        with self.connection(True) as con:
            current = self._job(con, job)
            allowed = {
                "cancel": ({"running", "queued"}, "cancelled"),
                "retry": ({"failed", "cancelled"}, "queued"),
            }
            if action not in allowed or current["state"] not in allowed[action][0]:
                raise Conflict("Operation is unavailable in this state")
            if action == "retry" and current["attempt"] >= scheduling.MAX_CLAIMS:
                raise Conflict("Retry budget exhausted")
            if (
                action == "retry"
                and con.execute(
                    "SELECT 1 FROM calls WHERE job=? AND state IN ('pending','unknown')", (job,)
                ).fetchone()
            ):
                raise Conflict("An outstanding model request must be reconciled first")
            if action == "retry":
                self._admit(con, current["mode"])
            state = allowed[action][1]
            con.execute(
                "UPDATE jobs SET state=?,lease=NULL,lease_until=NULL,updated=?,error=NULL WHERE id=?",
                (state, time.time(), job),
            )
            self._event(con, job, actor, action)

    def events(self, job):
        with self.connection() as con:
            self._job(con, job)
            return [
                dict(e) | {"data": json.loads(e["data"])}
                for e in con.execute(
                    "SELECT seq,at,who,kind,data FROM events WHERE job=? ORDER BY seq", (job,)
                )
            ]

    def jobs(self, limit=200, offset=0):
        with self.connection() as con:
            return [
                dict(row)
                for row in con.execute(
                    """SELECT j.id,name,mode,j.state,stage,created,updated,
                j.started,ready,decided,actor,width,height,attempt,revision,error,
                (SELECT COALESCE(SUM(spent),0) FROM calls WHERE job=j.id) spent,
                (SELECT COUNT(*) FROM calls WHERE job=j.id) requests,
                (SELECT COALESCE(SUM(reserved),0) FROM calls WHERE job=j.id AND spent IS NULL) pending
                FROM jobs j ORDER BY created DESC,id LIMIT ? OFFSET ?""",
                    (limit, offset),
                )
            ]

    @staticmethod
    def _ledger(con):
        totals = con.execute("""SELECT COALESCE(SUM(spent),0) spent,
            COALESCE(SUM(CASE WHEN spent IS NULL THEN reserved ELSE 0 END),0) pending,
            COUNT(*) requests FROM calls""").fetchone()
        budget = con.execute("SELECT value FROM settings WHERE key='budget'").fetchone()[0]
        return dict(totals) | {
            "budget": budget,
            "available": budget - totals["spent"] - totals["pending"],
        }

    def ledger(self):
        with self.connection() as con:
            return self._ledger(con)

    @staticmethod
    def _check_invalid(con, job, step):
        # An explicit retry starts a new cycle. Lease expiry and automatic
        # deferral do not grant permission to buy the same failed step again.
        prior = con.execute(
            """SELECT 1 FROM calls WHERE job=? AND step=? AND state='invalid'
               AND ended>=COALESCE((SELECT MAX(at) FROM events
                                     WHERE job=? AND kind='retry'),0) LIMIT 1""",
            (job, step, job),
        ).fetchone()
        if prior:
            raise InvalidCheckpoint("Previously billed invalid step. Explicit retry required.")

    def cached(self, job, step, signature):
        with self.connection() as con:
            row = con.execute(
                "SELECT signature,result FROM calls WHERE job=? AND step=? AND state='done'",
                (job, step),
            ).fetchone()
            if row is None:
                self._check_invalid(con, job, step)
                return None
            if signature != row["signature"]:
                raise Conflict("Checkpoint input changed")
            return json.loads(row["result"])

    def reuse_survey(self, job, token, signature):
        """Share one validated, immutable source survey. No label, edit or final trace lookup."""
        with self.connection(True) as con:
            item = self._owned(con, job, token)
            cfg = item["config"]
            if (
                item["mode"] != "initial"
                or cfg.get("route") != "compact"
                or cfg.get("memory") not in LEAN_MODES
            ):
                return None
            # Pin the digest on first use. A restarted trace must see the very same notes,
            # even if another draft has since been created or the discovery window elapsed.
            event = con.execute(
                "SELECT data FROM events WHERE job=? AND kind='survey_reused' LIMIT 1", (job,)
            ).fetchone()
            pin = json.loads(event["data"]) if event else None
            if pin and pin["signature"] != signature:
                raise Conflict("Survey input changed")
            # Match the original request. A repair has a different prompt containing
            # validation feedback. Only its final, validated arguments may be returned.
            row = con.execute(
                """SELECT final.result, final.step, json_extract(e.data,'$.input_sha256') AS digest
                   FROM calls c JOIN jobs j ON j.id=c.job JOIN events e ON e.job=c.job
                   JOIN calls final ON final.job=c.job AND final.state='done'
                       AND final.step=json_extract(e.data,'$.step')
                   WHERE c.step='survey.0' AND c.state='done' AND c.signature=?
                     AND j.actor=? AND j.source=? AND j.id<>? AND j.mode='initial'
                     AND json_extract(j.config,'$.workflow') IN (?,?,?,?)
                     AND json_extract(j.config,'$.route')='compact'
                     AND e.kind='tool_valid' AND json_extract(e.data,'$.tool')='remember_map'
                     AND (final.step='survey.0' OR
                         (final.step='survey.1' AND EXISTS (
                            SELECT 1 FROM events bad WHERE bad.job=j.id AND bad.kind='tool_rejected'
                            AND bad.seq<e.seq AND json_extract(bad.data,'$.step')='survey.0'
                         )))
                     AND ((? IS NULL AND j.state IN ('review','approved') AND final.ended>=?)
                          OR json_extract(e.data,'$.input_sha256')=?)
                   ORDER BY final.ended DESC LIMIT 1""",
                (
                    signature,
                    item["actor"],
                    item["source"],
                    job,
                    cfg["workflow"],
                    A07_SURVEY_WORKFLOW,
                    A071_SURVEY_WORKFLOW,
                    A08_SURVEY_WORKFLOW,
                    pin and pin["input_sha256"],
                    time.time() - 86400,
                    pin and pin["input_sha256"],
                ),
            ).fetchone()
            if row is None:
                if pin:
                    raise Conflict("Pinned survey unavailable")
                return None
            result = json.loads(row["result"])
            if (
                result["name"] != "remember_map"
                or fingerprint(result["arguments"]) != row["digest"]
            ):
                raise Conflict("Survey receipt mismatch")
            if not pin:
                self._event(
                    con,
                    job,
                    "worker",
                    "survey_reused",
                    {
                        "signature": signature,
                        "input_sha256": row["digest"],
                        "validated_step": row["step"],
                    },
                )
            return result

    def reserve(self, job, token, step, signature, amount):
        with self.connection(True) as con:
            item = self._owned(con, job, token)
            if not self.settings.live or item["mode"] == "replay" or amount <= 0:
                raise Limit("Model invocation not allowed")
            scheduling.check_gate(con, token, time.time())
            self._check_invalid(con, job, step)
            total, charges, pending = con.execute(
                """SELECT COUNT(*),COALESCE(SUM(COALESCE(spent,reserved)),0),
                     COUNT(*) FILTER (WHERE spent IS NULL) FROM calls WHERE job=?""",
                (job,),
            ).fetchone()
            if pending:
                raise Conflict("Outstanding request")
            if total >= MAX_CALLS or charges + amount > min(item["cap"], self.settings.job_cap):
                raise Limit("Per-job limit reached before inference")
            if self._ledger(con)["available"] < amount:
                raise Limit("Project budget insufficient before inference")
            if con.execute(
                "SELECT 1 FROM calls WHERE job=? AND step=? AND state='done'", (job, step)
            ).fetchone():
                raise Conflict("Already completed model step")
            ref = uuid.uuid4().hex
            con.execute(
                """INSERT INTO calls(id,job,step,signature,reserved,state,started)
                            VALUES(?,?,?,?,?,'pending',?)""",
                (ref, job, step, signature, amount, time.time()),
            )
            self._event(
                con, job, "worker", "reserved", {"id": ref, "step": step, "reserved": amount}
            )
            return ref

    def settle(self, ref, state, spent=None, usage=None, result=None, *, cooldown=None):
        """Always account for an in-flight call even if a user cancelled meanwhile."""
        if state not in ("done", "unknown", "refused", "invalid"):
            raise ValueError("Bad settlement")
        if (state == "unknown") != (spent is None) or (spent is not None and spent < 0):
            raise ValueError("Bad charge")
        if state == "done" and (result is None or usage is None):
            raise ValueError("Missing checkpoint")
        with self.connection(True) as con:
            row = con.execute(
                "SELECT * FROM calls WHERE id=? AND state='pending'", (ref,)
            ).fetchone()
            if not row:
                raise Conflict("Not a pending reservation")
            now = time.time()
            con.execute(
                "UPDATE calls SET state=?,spent=?,usage=?,result=?,ended=? WHERE id=?",
                (state, spent, encode(usage or {}), encode(result), now, ref),
            )
            self._event(
                con,
                row["job"],
                "worker",
                "model",
                {
                    "step": row["step"],
                    "id": ref,
                    "status": state,
                    "seconds": round(now - row["started"], 4),
                    "spent": spent,
                    "usage": usage or {},
                },
            )
            if cooldown is not None:
                until = scheduling.trip(con, now, cooldown)
                self._event(con, row["job"], "worker", "provider_paused", {"until": until})
            elif state in {"done", "invalid"} and spent <= row["reserved"]:
                scheduling.receipt(con, row["job"], now)
            if spent is not None:
                # A receipt may arrive after a different worker recovered an expired lease.
                # Only the last unresolved charge unlocks an explicit, checkpointed retry.
                late = con.execute(
                    """UPDATE jobs SET state='failed',updated=?,error=?
                         WHERE id=? AND state='needs_check' AND NOT EXISTS
                         (SELECT 1 FROM calls WHERE job=? AND spent IS NULL)""",
                    (
                        now,
                        "Late charge settled after lease loss. Inspect before retry.",
                        row["job"],
                        row["job"],
                    ),
                )
                if late.rowcount:
                    self._event(con, row["job"], "system", "late_receipt", {"id": ref})
            if spent is not None and spent > row["reserved"]:
                con.execute("UPDATE settings SET value=0 WHERE key='budget'")
                self._event(con, row["job"], "system", "charge_above_reservation")
                return False
        return True

    def record_revision(
        self, job, actor, expected, folder, meta, manifest, *, token=None, edits=None
    ):
        with self.connection(True) as con:
            if token:
                item = self._owned(con, job, token)
            else:
                item = self._job(con, job)
                if item["state"] != "review" or not edits:
                    raise Conflict("Corrections require a candidate in review")
            if con.execute("SELECT 1 FROM calls WHERE job=? AND spent IS NULL", (job,)).fetchone():
                raise Conflict("Cannot publish while a model charge is unresolved")
            if item["revision"] != expected:
                raise Conflict("Candidate has changed. Refresh before saving.")
            rev = expected + 1
            now = time.time()
            con.execute(
                "INSERT INTO revisions VALUES(?,?,?,?,?,?,?,?)",
                (job, rev, folder, manifest, meta["mask_sha256"], encode(meta), actor, now),
            )
            con.execute(
                """UPDATE jobs SET revision=?,state='review',stage='review',lease=NULL,
                         lease_until=NULL,updated=?,ready=COALESCE(ready,?) WHERE id=?""",
                (rev, now, now, job),
            )
            self._event(
                con,
                job,
                actor,
                "draft" if token else "edited",
                {
                    "revision": rev,
                    "mask": meta["mask_sha256"],
                    "manifest": manifest,
                    **(edits or {}),
                },
            )
            return rev

    def revision(self, job, rev=None):
        with self.connection() as con:
            if rev is None:
                rev = self._job(con, job)["revision"]
            row = con.execute(
                "SELECT * FROM revisions WHERE job=? AND rev=?", (job, rev)
            ).fetchone()
            if not row:
                raise KeyError("Missing revision")
            return dict(row) | {"meta": json.loads(row["meta"])}

    def decide(self, job, actor, decision):
        with self.connection(True) as con:
            item = self._job(con, job)
            if item["state"] != "review" or item["revision"] != decision.revision:
                raise Conflict("Review no longer current")
            record = con.execute(
                "SELECT mask,manifest,meta FROM revisions WHERE job=? AND rev=?",
                (job, decision.revision),
            ).fetchone()
            if record["mask"] != decision.mask_sha256:
                raise Conflict("Stale mask")
            required = {a["id"] for a in json.loads(record["meta"])["alerts"]}
            if decision.action == "approve" and set(decision.acknowledged) != required:
                raise Conflict("All review alerts need explicit acknowledgement")
            now = time.time()
            state = {"approve": "approved", "reject": "rejected"}[decision.action]
            audit = decision.model_dump() | {"manifest_sha256": record["manifest"]}
            con.execute(
                "INSERT INTO decisions VALUES (?,?,?,?,?)",
                (job, decision.revision, actor, now, encode(audit)),
            )
            con.execute(
                "UPDATE jobs SET state=?,stage=?,decided=?,updated=? WHERE id=?",
                (state, state, now, now, job),
            )
            self._event(con, job, actor, state, audit)
            return state

    def decision(self, job):
        with self.connection() as con:
            row = con.execute("SELECT * FROM decisions WHERE job=?", (job,)).fetchone()
            if not row:
                return None
            return json.loads(row["decision"]) | {"reviewer": row["actor"], "at": row["at"]}

    def reconcile(self, ref, actor, charged, evidence):
        """Resolve an abandoned reservation only after operator verification with billing."""
        if type(charged) is not int or charged < 0 or not evidence.strip() or len(evidence) > 300:
            raise ValueError("An audited amount and a receipt reference are required")
        with self.connection(True) as con:
            row = con.execute("SELECT * FROM calls WHERE id=?", (ref,)).fetchone()
            if not row or row["state"] not in ("pending", "unknown"):
                raise Conflict("No outstanding charge with this ID")
            job = row["job"]
            item = self._job(con, job)
            if item["state"] not in ("needs_check", "cancelled"):
                raise Conflict("Stop the worker and let the lease expire first")
            now = time.time()
            con.execute(
                "UPDATE calls SET state='reconciled',spent=?,ended=? WHERE id=?",
                (charged, now, ref),
            )
            self._event(
                con,
                job,
                actor,
                "reconciled",
                {"id": ref, "spent": charged, "receipt": evidence.strip()},
            )
            if item["state"] == "needs_check":
                con.execute(
                    "UPDATE jobs SET state='failed',error=?,updated=? WHERE id=?",
                    ("Reconciled by operator. Explicit retry required.", now, job),
                )
            if charged > row["reserved"]:
                con.execute("UPDATE settings SET value=0 WHERE key='budget'")
                self._event(con, job, "system", "charge_above_reservation")
        return job

    def amounts(self, job):
        with self.connection() as con:
            return dict(
                con.execute(
                    """SELECT COUNT(*) requests,
                COALESCE(SUM(spent),0) spent,
                COALESCE(SUM(CASE WHEN spent IS NULL THEN reserved ELSE 0 END),0) pending
                FROM calls WHERE job=?""",
                    (job,),
                ).fetchone()
            )
