"""Single-host dispatch policy. All mutations run in the caller's SQLite transaction."""

from __future__ import annotations

import math
import random
from email.utils import parsedate_to_datetime

MAX_RETRIES = 2
MAX_CLAIMS = 5
RATE_CODES = ("rate_limit_exceeded", "rate_limit_error")

SCHEMA = """
CREATE TABLE IF NOT EXISTS turns(actor TEXT PRIMARY KEY, served REAL NOT NULL);
CREATE TABLE IF NOT EXISTS delays(
 job TEXT PRIMARY KEY REFERENCES jobs(id), due REAL NOT NULL, retries INTEGER NOT NULL,
 reason TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS provider_gate(
 id INTEGER PRIMARY KEY CHECK(id=1), until REAL NOT NULL, failures INTEGER NOT NULL, probe TEXT);
INSERT OR IGNORE INTO provider_gate VALUES(1,0,0,NULL);
CREATE INDEX IF NOT EXISTS active_leases ON jobs(lease_until) WHERE state='running';
CREATE INDEX IF NOT EXISTS degraded_jobs ON events(job) WHERE kind='degraded';
"""


class Temporary(Exception):
    """Only before generation, or after a confirmed rejection with a zero receipt."""

    def __init__(self, reason):
        if reason not in ("rate_limit", "count_unavailable", "circuit"):
            raise ValueError("Unrecognised retry reason")
        self.reason = reason
        super().__init__(reason)


def retry_after(value, now):
    """Seconds or HTTP-date. Refuse unbounded or malformed hints without spinning."""
    if value is None:
        return 0
    try:
        try:
            delay = float(value)
        except ValueError:
            stamp = parsedate_to_datetime(value)
            if stamp.tzinfo is None:
                return None
            delay = max(0, stamp.timestamp() - now)
        if math.isfinite(delay) and 0 <= delay <= 86400:
            return delay
    except (ValueError, TypeError, OverflowError, OSError, IndexError):
        pass
    return None


def _gate(con, now):
    row = con.execute(
        """SELECT until,failures,
             (SELECT lease FROM jobs WHERE state='running' AND lease_until>?
              AND lease=provider_gate.probe) AS probe FROM provider_gate WHERE id=1""",
        (now,),
    ).fetchone()
    phase = (
        "closed"
        if not row["failures"]
        else "open"
        if row["until"] > now
        else "probing"
        if row["probe"]
        else "half_open"
    )
    return dict(row) | {"phase": phase}


def trip(con, now, minimum=0):
    """One backoff window for concurrent failures. A late failure cannot shorten it."""
    gate = _gate(con, now)
    failures = min(6, gate["failures"] + int(gate["phase"] != "open"))
    delay = 2**failures
    until = max(gate["until"], now + minimum)
    if gate["phase"] != "open":
        until = max(until, now + delay + random.uniform(0, delay / 2))
    con.execute("UPDATE provider_gate SET until=?,failures=?,probe=NULL", (until, failures))
    return until


def check_gate(con, token, now):
    """Recheck on both count and reserve. Other workers may already be mid-job."""
    gate = _gate(con, now)
    if gate["failures"] and gate["probe"] != token:
        raise Temporary("circuit")


def receipt(con, job, now):
    # A cached answer, cancelled worker or late receipt cannot close a newer outage.
    con.execute(
        """UPDATE provider_gate SET until=0,failures=0,probe=NULL
           WHERE probe=(SELECT lease FROM jobs WHERE id=? AND state='running' AND lease_until>?)""",
        (job, now),
    )


def ceiling(con, key, configured, *, reset=False, pin=False):
    """Keep a shared ceiling while a lane is busy, even across restarts.

    A worker with a higher local limit cannot relax an active admission policy.
    A drained lane adopts its submitter's configuration with the next batch.
    """
    row = con.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    limit = configured if reset or not row else min(configured, row[0])
    if pin and (not row or row[0] != limit):
        con.execute("INSERT OR REPLACE INTO settings VALUES (?,?)", (key, limit))
    return limit


def _capacity(con, now):
    return con.execute(
        "SELECT count(*) FROM jobs WHERE state='running' AND mode!='replay' AND lease_until>?",
        (now,),
    ).fetchone()[0]


def select(con, settings, only, token, now):
    gate = _gate(con, now)
    live = settings.live and gate["phase"] in ("closed", "half_open")
    if live:
        slots = ceiling(con, "live_slots", settings.live_slots, pin=True)
        live = _capacity(con, now) < slots
    # FIFO per operator. One turn per backlogged operator. An idle operator earns no
    # credit before the creation time of its oldest eligible request.
    row = con.execute(
        """SELECT j.id,j.actor,j.mode FROM jobs j
           LEFT JOIN turns t ON t.actor=j.actor LEFT JOIN delays d ON d.job=j.id
           WHERE j.state='queued' AND (:only IS NULL OR j.id=:only)
             AND (:live OR j.mode='replay') AND COALESCE(d.due,0)<=:now
           ORDER BY max(j.created,COALESCE(t.served,0)), j.created,j.id LIMIT 1""",
        dict(only=only, live=live, now=now),
    ).fetchone()
    if row is None:
        return None
    con.execute("INSERT OR REPLACE INTO turns VALUES(?,?)", (row["actor"], now))
    if row["mode"] != "replay" and gate["phase"] == "half_open":
        con.execute("UPDATE provider_gate SET probe=?", (token,))
    return row["id"]


def defer(con, item, reason, now):
    previous = con.execute("SELECT retries FROM delays WHERE job=?", (item["id"],)).fetchone()
    retries = (previous[0] if previous else 0) + int(reason != "circuit")
    if retries > MAX_RETRIES or item["attempt"] >= MAX_CLAIMS:
        return None
    # Include a per-job bound even if another probe succeeds first.
    wait = 2**retries
    due = max(now + wait + random.uniform(0, wait / 2), _gate(con, now)["until"])
    con.execute("INSERT OR REPLACE INTO delays VALUES(?,?,?,?)", (item["id"], due, retries, reason))
    return dict(reason=reason, retries=retries, not_before=due, seconds=round(due - now, 3))


def snapshot(con, settings, now):
    gate = _gate(con, now)
    delayed, waiting = con.execute(
        """SELECT count(*) FILTER(WHERE d.due>?), count(*) FILTER(WHERE j.mode!='replay')
           FROM jobs j LEFT JOIN delays d ON j.id=d.job WHERE j.state='queued'""",
        (now,),
    ).fetchone()
    degraded = con.execute(
        """SELECT count(DISTINCT job) FROM events e JOIN jobs j ON j.id=e.job
           WHERE e.kind='degraded' AND j.state='review'
           AND e.seq>(SELECT max(seq) FROM events WHERE job=e.job AND kind='claimed')"""
    ).fetchone()[0]
    running = _capacity(con, now)
    replay = con.execute(
        "SELECT COUNT(*) FROM jobs WHERE state IN ('queued','running') AND mode='replay'"
    ).fetchone()[0]
    return dict(
        live_slots=ceiling(con, "live_slots", settings.live_slots)
        if waiting or running
        else settings.live_slots,
        lane_limit=settings.lane_limit,
        live_limit=ceiling(con, "live_limit", settings.lane_limit)
        if waiting or running
        else settings.lane_limit,
        replay_limit=ceiling(con, "replay_limit", settings.lane_limit)
        if replay
        else settings.lane_limit,
        replay_active=replay,
        live_running=running,
        live_waiting=waiting,
        delayed=delayed,
        degraded_in_review=degraded,
        circuit=gate["phase"],
        cooldown_s=math.ceil(max(0, gate["until"] - now)),
    )


def waiting(con, item, settings, now):
    row = con.execute("SELECT due,retries,reason FROM delays WHERE job=?", (item["id"],)).fetchone()
    delay = row["due"] if row else 0
    reason = row["reason"] if delay > now else "queue"
    if item["mode"] != "replay":
        gate = _gate(con, now)
        if gate["phase"] in {"open", "probing"}:
            delay = max(delay, gate["until"])
            reason = "circuit" if reason == "queue" else reason
        elif reason == "queue" and _capacity(con, now) >= ceiling(
            con, "live_slots", settings.live_slots
        ):
            reason = "capacity"
    return dict(
        reason=reason,
        retries=row["retries"] if row else 0,
        not_before=delay if delay > now else None,
        retry_in_s=math.ceil(max(0, delay - now)),
    )
