"""Exercise real lease, gateway, pricing, checkpoint and review paths without the network."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO

import httpx
import numpy as np
import pytest
from test_agent import Simulator, amount
from test_lifecycle import approval, expire, make

from streetops import artifacts, continuation, scheduling, worker
from streetops.config import USD, Settings
from streetops.metrics import prometheus, public_job, summary
from streetops.provider import Gateway
from streetops.store import Conflict, LostLease, Store
from streetops.worker import run_one


def advance(store):
    """Advance only dispatch deadlines. No lease expiry or wall-clock sleeps."""
    with store.connection(True) as con:
        con.execute("UPDATE provider_gate SET until=0")
        con.execute("UPDATE delays SET due=0")


def post(store, scan, key="1"):
    return artifacts.submit(store, BytesIO(scan), "Roads", "initial", "ops", key, confirm=True)


def test_additive_migration_and_capacity(tmp_path):
    settings = Settings(tmp_path, live=True, budget=USD)
    db = Store(settings)
    job = make(db, "prior")
    token = db.claim()["lease"]
    db.reserve(job, token, "trace", "1", 120)
    with db.connection(True) as con:
        for table in ("delays", "turns", "provider_gate"):
            con.execute("DROP TABLE " + table)
        con.execute("PRAGMA user_version=1")
    migrated = Store(replace(settings, budget=30 * USD))
    assert migrated.job(job)["lease"] == token
    assert migrated.ledger()["pending"] == 120
    assert migrated.ledger()["budget"] == USD
    assert Store(settings).job(job)["attempt"] == 1
    with db.connection(True) as con:
        assert con.execute("PRAGMA user_version").fetchone()[0] == 2
        con.execute("PRAGMA user_version=9")
    with pytest.raises(RuntimeError):
        Store(settings)


@pytest.mark.parametrize("slots", [0, True, 1.5, 65])
def test_slots_bounded(tmp_path, slots):
    with pytest.raises(ValueError):
        Settings(tmp_path, live_slots=slots)


def test_fair_dispatch_live_slots_and_replay(live):
    for who in "AAABC":
        key = who + str(len(live.jobs()))
        live.submit(key, key, "initial", who, "sha", (3, 4), {"workflow": "one"}, USD, key)
    assert live.claim()["id"] == "A0"
    assert live.claim()["id"] == "B3"
    assert live.claim("C4") is None
    assert summary(live)["scheduler"]["live_running"] == 2
    live.submit("demo", "demo", "replay", "A", "sha", (3, 4), {"workflow": "one"}, 0, "demo")
    assert live.claim()["id"] == "demo"
    live.control("A0", "A", "cancel")
    assert live.claim()["id"] == "C4"
    assert Store(replace(live.settings, live=False)).claim() is None


def test_checkpoint_resume_after_429_and_reopen(live, scan, inventory, envelope):
    job = post(live, scan)

    class Delayed(Simulator):
        def respond(self, request):
            response = super().respond(request)
            if response.status_code == 429:
                response.headers["retry-after"] = "120"
            return response

    sim = Delayed(inventory, ["read", "429", "plan"])
    assert run_one(live, job, gateway_factory=sim.gateway) == "queued"
    row = public_job(live, job)
    assert row["stage"] == "backoff" and row["scheduling"]["retry_in_s"] > 0
    assert row["scheduling"]["retries"] == 1 and row["pending_usd"] == 0
    assert row["metrics"]["dispatch_deferrals"] == 1 and not row["revision"]
    assert not live.claim(job)
    assert not live.job(job)["lease"]
    replay = artifacts.submit(
        live, BytesIO(scan), "Replay", "replay", "ops", "demo", replay=envelope
    )
    assert run_one(live) == "review" and live.job(replay)["revision"] == 1
    restarted = Store(live.settings)
    assert restarted.claim() is None
    with pytest.raises(Conflict):
        restarted.control(job, "ops", "retry")
    advance(restarted)
    assert run_one(restarted, job, gateway_factory=sim.gateway) == "review"
    result = public_job(restarted, job)
    assert result["metrics"]["checkpoints_used"] == 1
    assert result["metrics"]["trajectory_pass"]
    assert result["requests"] == 3 and result["spent_usd"] == amount() * 2 / USD
    assert len(sim.counted) == len(sim.paid) == 3
    assert summary(restarted)["scheduler"]["circuit"] == "closed"


def test_no_sleep_and_retry_exhaustion(live, scan, inventory):
    job = post(live, scan)
    sim = Simulator(inventory, ["429"] * 3)
    for i in range(3):
        assert run_one(live, job, gateway_factory=sim.gateway) == ("queued" if i < 2 else "failed")
        assert live.claim(job) is None
        assert len(sim.paid) == i + 1
        advance(live)
    assert not live.ledger()["spent"] and not live.ledger()["pending"]
    assert live.job(job)["attempt"] == 3
    assert "exhausted" in live.job(job)["error"]
    assert live.claim() is None


def test_only_one_half_open_worker_after_cancel_and_crash(live):
    for i in range(9):
        make(live, i)
    first = live.claim()
    other = live.claim()
    live.pause_provider(first["id"], first["lease"], 20)
    with pytest.raises(scheduling.Temporary):
        live.reserve(other["id"], other["lease"], "trace", "sig", 1)
    for row in (first, other):
        live.control(row["id"], "ops", "cancel")
    assert not live.claim()
    advance(live)
    with ThreadPoolExecutor(max_workers=6) as pool:
        winners = [r for r in pool.map(lambda _: live.claim(), range(6)) if r]
    (probe,) = winners
    assert summary(live)["scheduler"]["circuit"] == "probing"
    expire(live, probe["id"])
    again = live.claim()
    assert again and again["lease"] != probe["lease"]
    assert not live.claim()
    with pytest.raises(LostLease):
        live.check_provider(probe["id"], probe["lease"])
    ref = live.reserve(again["id"], again["lease"], "step", "abc", 50)
    live.control(again["id"], "ops", "cancel")
    third = live.claim()
    live.settle(ref, "done", 1, {}, {"name": "late"})
    assert third and not live.claim()
    probe_ref = live.reserve(third["id"], third["lease"], "step", "abc", 50)
    live.settle(probe_ref, "done", 1, {}, {"name": "verified"})
    assert live.claim() and not live.claim()


def test_pending_charge_beats_even_an_incorrect_retry_signal(live):
    job = make(live, 0)
    token = live.claim()["lease"]
    live.reserve(job, token, "trace", "sig", 90)
    with pytest.raises(Conflict, match="unresolved"):
        live.record_revision(job, "worker", 0, "unused", {}, "unused", token=token)
    live.fail(job, token, "unresolved", temporary=scheduling.Temporary("rate_limit"))
    assert live.job(job)["state"] == "needs_check"
    assert live.ledger()["pending"] == 90 and not live.claim()
    with pytest.raises(Conflict):
        live.control(job, "ops", "retry")


@pytest.mark.parametrize(
    ("hint", "delay"),
    [
        (None, 0),
        ("0", 0),
        ("16.5", 16.5),
        ("Thu, 01 Jan 1970 00:00:50 GMT", 40),
        ("-45", None),
        ("nan", None),
        ("1e20", None),
        ("never", None),
        ("inf", None),
    ],
)
def test_retry_after(hint, delay):
    assert scheduling.retry_after(hint, 10) == delay


@pytest.mark.parametrize("fault", ["timeout", 503, 429, 403, "malformed", "long", "quota"])
def test_count_outage_never_generates(fault, live, scan):
    job = post(live, scan)

    def respond(req):
        assert req.url.path.endswith("/input_tokens")
        if fault == "timeout":
            raise httpx.ReadTimeout("secret")
        if fault == "malformed":
            return httpx.Response(200, text="private")
        if fault == "quota":
            return httpx.Response(429, json={"error": {"code": "insufficient_quota"}})
        return httpx.Response(
            429 if fault == "long" else fault,
            headers={"retry-after": "100000000" if fault == "long" else "61"},
            json={"error": {"code": "rate_limit_error"}},
        )

    def gateway(db, item):
        return Gateway(db, item, transport=httpx.MockTransport(respond))

    deferred = fault in ("timeout", 503, 429)
    assert run_one(live, job, gateway_factory=gateway) == ("queued" if deferred else "failed")
    assert not live.ledger()["requests"]
    if fault == "quota":
        assert "quota" in live.job(job)["error"]
        assert summary(live)["scheduler"]["circuit"] == "open"
        advance(live)
        assert not live.claim()
    if fault in (503, 429):
        assert public_job(live, job)["scheduling"]["retry_in_s"] >= 60
        live.control(job, "ops", "cancel")
        advance(live)
        assert not live.claim()
    assert "secret" not in json.dumps(public_job(live, job))


@pytest.mark.parametrize("started", [False, True])
def test_socket_quota_must_be_confirmed_before_generation(live, scan, inventory, started):
    db = Store(replace(live.settings, compact=True, transport="websocket"))
    job = post(db, scan)
    responses = []
    if started:
        responses.append({"type": "response.created", "response": {"id": "pending"}})
    responses.append({"type": "error", "status": 429, "error": {"code": "insufficient_quota"}})

    class Socket:
        sends = 0

        def send(self, payload, *, text):
            self.sends += 1
            assert text and self.sends == 1

        def recv(self, **kwargs):
            return json.dumps(responses.pop(0))

        def close(self):
            pass

    ws = Socket()

    survey = Simulator(inventory, ["survey"])

    def gateway(store, item):
        return Gateway(store, item, transport=httpx.MockTransport(survey.respond), dial=lambda: ws)

    state = run_one(db, job, gateway_factory=gateway)
    assert not responses and ws.sends == 1 and db.ledger()["requests"] == 2
    assert db.ledger()["spent"] == amount()
    assert not db.job(job)["revision"]
    if started:
        assert state == "needs_check" and db.ledger()["pending"] > 0
    else:
        assert state == "failed" and db.ledger()["pending"] == 0
        assert "quota" in db.job(job)["error"]
        assert summary(db)["scheduler"]["cooldown_s"] > 290
    advance(db)
    assert db.claim() is None


def test_websocket_refusal_only_before_response():
    class Socket:
        def __init__(self, events):
            self.events = iter(events)

        def recv(self, **kwargs):
            return json.dumps(next(self.events))

    refusal = dict(type="error", status=429, error=dict(code="rate_limit_exceeded"))
    with pytest.raises(continuation.Throttled):
        continuation.receive(Socket([refusal]))
    with pytest.raises(continuation.Unconfirmed):
        continuation.receive(
            Socket([dict(type="response.created", response=dict(id="abc")), refusal])
        )


@pytest.mark.parametrize("failure", ["429", "incomplete", "lost", "5xx", "quota", "count_quota"])
def test_optional_provider_failure_keeps_only_billable_safe_draft(
    live, scan, inventory, monkeypatch, failure
):
    db = Store(replace(live.settings, compact=True, street_policy="evidence", guard="network"))
    job = post(db, scan)

    def target(*args, **kwargs):
        grid = np.zeros((30, 45), np.uint8)
        return grid, grid, [dict(target=1, action="add", box=[0, 0, 180, 120])]

    monkeypatch.setattr("streetops.focus.targets", target)

    class Review(Simulator):
        def respond(self, req):
            if failure == "count_quota" and len(self.paid) == 2:
                assert req.url.path.endswith("/input_tokens")
                return httpx.Response(
                    429,
                    headers={"Retry-After": "601"},
                    json={"error": {"code": "insufficient_quota"}},
                )
            result = super().respond(req)
            if failure == "quota" and result.status_code == 429:
                result.headers["Retry-After"] = "601"
            return result

    sim = Review(inventory, ["survey", "trace", failure])
    state = run_one(db, job, gateway_factory=sim.gateway)
    assert len(sim.paid) == (2 if failure == "count_quota" else 3)
    if failure in ("lost", "5xx"):
        assert state == "needs_check" and db.ledger()["pending"] > 0
        assert not db.job(job)["revision"]
        return
    assert state == "review" and not db.ledger()["pending"]
    result = public_job(db, job)
    assert result["metrics"]["degraded"]
    stats = summary(db)
    assert stats["scheduler"]["degraded_in_review"] == 1
    assert "streetops_scheduler_degraded_in_review 1" in prometheus(stats)
    record = db.revision(job)
    warning = record["meta"]["alerts"][-1]
    assert warning["kind"] == "escalation" and "focus.0" in warning["description"]
    if failure in ("quota", "count_quota"):
        assert "provider_quota" in warning["description"]
        assert stats["scheduler"]["cooldown_s"] > 590
        assert db.ledger()["spent"] == amount() * 2
        assert not any(e["kind"] == "deferred" for e in db.events(job))
    choice = approval(record)
    with pytest.raises(Conflict, match="acknowledgement"):
        artifacts.decide(
            db,
            job,
            "reviewer",
            choice.model_copy(update={"acknowledged": choice.acknowledged[:-1]}),
        )
    assert artifacts.decide(db, job, "reviewer", choice) == "approved"
    assert not summary(db)["scheduler"]["degraded_in_review"]


@pytest.mark.parametrize(
    "code", [sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_READONLY]
)
def test_worker_recovers_from_busy_only(live, monkeypatch, code):
    delays = []

    class Stop:
        def is_set(self):
            return bool(delays)

        def wait(self, seconds):
            delays.append(seconds)

    def busy(*args):
        exc = sqlite3.OperationalError()
        exc.sqlite_errorcode = code
        raise exc

    monkeypatch.setattr(worker, "run_one", busy)
    if code == sqlite3.SQLITE_READONLY:
        with pytest.raises(sqlite3.OperationalError):
            worker.worker(live, Stop())
    else:
        worker.worker(live, Stop())
        assert len(delays) == 1 and 0.5 <= delays[0] <= 0.75


def test_backpressure_admits_known_keys_and_isolates_replay(tmp_path, scan, envelope):
    from test_api import H, post, web

    with web(Settings(tmp_path, lane_limit=1)) as (client, store):
        original = post(client, scan, envelope).json()["id"]
        assert post(client, scan, envelope).json()["id"] == original
        another = H | {"Idempotency-Key": "new"}
        blocked = post(client, scan, envelope, another)
        assert blocked.status_code == 503 and blocked.headers["Retry-After"] == "30"
        assert len(list(store.cases.iterdir())) == 1
        other = make(store, 1)
        assert store.job(other)["state"] == "queued"
        store.control(original, "operator", "cancel")
        assert post(client, scan, envelope, another).status_code == 202
        with pytest.raises(Conflict, match="full"):
            store.control(original, "operator", "retry")


def test_heartbeat_cannot_keep_a_wedged_attempt_forever(live):
    job = make(live, 1)
    lease = live.claim()["lease"]
    with live.connection(True) as con:
        con.execute("UPDATE events SET at=0 WHERE kind='claimed'")
    live.heartbeat(job, lease)
    with pytest.raises(LostLease):
        live.reserve(job, lease, "trace", "x", 30)
    assert live.claim()["lease"] != lease


def test_one_busy_lane_cannot_be_widened_by_a_misconfigured_worker(tmp_path, scan):
    from streetops.store import QueueFull

    first = Store(Settings(tmp_path, live=True, live_slots=1, lane_limit=2))
    other = Store(replace(first.settings, live_slots=12, lane_limit=12))
    one = post(first, scan, "one")
    two = post(other, scan, "two")
    with pytest.raises(QueueFull):
        post(other, scan, "three")
    assert other.claim(one)
    assert not other.claim(two)
    assert summary(other)["scheduler"]["live_slots"] == 1
    assert summary(other)["scheduler"]["live_limit"] == 2
    assert public_job(other, two)["scheduling"]["reason"] == "capacity"
    first.control(one, "ops", "cancel")
    first.control(two, "ops", "cancel")
    post(other, scan, "three")
    post(other, scan, "four")
    assert other.claim() and other.claim()


def test_paid_invalid_tool_is_not_regenerated_on_automatic_recovery(live, scan, inventory):
    from streetops.store import InvalidCheckpoint

    job = post(live, scan)
    sim = Simulator(inventory, ["incomplete", "read", "plan"])
    assert run_one(live, job, gateway_factory=sim.gateway) == "failed"
    assert len(sim.paid) == 1
    with live.connection(True) as con:
        step = con.execute(
            "SELECT step FROM calls WHERE job=? AND state='invalid'", (job,)
        ).fetchone()[0]
        # Same persisted receipt as a crash immediately before fail().
        con.execute("UPDATE jobs SET state='running',lease_until=0 WHERE id=?", (job,))
    assert run_one(live, job, gateway_factory=sim.gateway) == "failed"
    assert any(e["kind"] == "invalid_reused" for e in live.events(job))
    assert len(sim.paid) == 1
    with pytest.raises(InvalidCheckpoint):
        live.cached(job, step, "any")
    live.control(job, "ops", "retry")
    assert run_one(live, job, gateway_factory=sim.gateway) == "review"
    assert len(sim.paid) == 3 and live.ledger()["pending"] == 0


@pytest.mark.parametrize(
    "code", [sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_BUSY | 256]
)
def test_transient_open_lock_restarts_only_setup(tmp_path, monkeypatch, code):
    from types import SimpleNamespace

    from streetops import store

    calls, waits = [], []
    initialize = Store._initialize

    def raced_open(db, timeout):
        calls.append(timeout)
        if len(calls) < 3:
            error = sqlite3.OperationalError("concurrent WAL negotiation")
            error.sqlite_errorcode = code
            raise error
        return initialize(db, timeout)

    clock = SimpleNamespace(monotonic=lambda: sum(waits), sleep=waits.append)
    monkeypatch.setattr(store, "time", clock)
    monkeypatch.setattr(Store, "_initialize", raced_open)
    db = Store(Settings(tmp_path))
    assert len(calls) == 3 and len(waits) == 2
    assert calls[0] == 15 and 0 < calls[2] < calls[1] < calls[0]
    assert all(0 < wait <= 0.05 * 2**n for n, wait in enumerate(waits))
    assert db.ledger()["requests"] == db.ledger()["pending"] == 0


@pytest.mark.parametrize(
    "code,attempts",
    [
        (sqlite3.SQLITE_BUSY, 7),
        (sqlite3.SQLITE_READONLY, 1),
        (sqlite3.SQLITE_CORRUPT, 1),
        (sqlite3.SQLITE_IOERR, 1),
    ],
)
def test_startup_never_spins_or_hides_persistent_storage_errors(
    tmp_path, monkeypatch, code, attempts
):
    from types import SimpleNamespace

    from streetops import store

    waits = []
    error = sqlite3.OperationalError("no database")
    error.sqlite_errorcode = code

    def locked(db, timeout):
        raise error

    clock = SimpleNamespace(monotonic=lambda: sum(waits), sleep=waits.append)
    monkeypatch.setattr(store, "time", clock)
    monkeypatch.setattr(Store, "_initialize", locked)
    with pytest.raises(sqlite3.OperationalError) as failed:
        Store(Settings(tmp_path))
    assert failed.value is error and len(waits) == attempts - 1 and sum(waits) <= 15


def test_busy_timeout_consumed_during_startup_is_not_granted_again(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from streetops import store

    def timeout(db, remaining):
        assert remaining == 15
        exc = sqlite3.OperationalError("busy timeout")
        exc.sqlite_errorcode = sqlite3.SQLITE_BUSY
        raise exc

    waits = []
    times = iter((0.0, 0.0, 16.0))
    monkeypatch.setattr(
        store, "time", SimpleNamespace(monotonic=lambda: next(times), sleep=waits.append)
    )
    monkeypatch.setattr(Store, "_initialize", timeout)
    with pytest.raises(sqlite3.OperationalError, match="busy timeout"):
        Store(Settings(tmp_path))
    assert not waits


def test_concurrent_cold_open_observes_every_budget_cap(tmp_path):
    import threading

    barrier = threading.Barrier(4)

    def open_store(cap):
        barrier.wait(timeout=20)
        return Store(Settings(tmp_path, budget=cap * USD))

    with ThreadPoolExecutor(max_workers=4) as pool:
        stores = list(pool.map(open_store, (1, 4, 2, 3)))
    for db in stores:
        assert db.ledger()["budget"] == USD
        with db.connection() as con:
            assert con.execute("PRAGMA user_version").fetchone()[0] == 2
            assert con.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            assert con.execute("PRAGMA quick_check").fetchone()[0] == "ok"


def test_reconstruction_does_not_change_a_degraded_draft(live, scan, inventory, monkeypatch):
    db = Store(replace(live.settings, compact=True, street_policy="evidence", guard="reconstruct"))

    def target(*args, **kwargs):
        grid = np.zeros((30, 45), np.uint8)
        return grid, grid, [dict(target=1, action="add", box=[0, 0, 180, 120])]

    monkeypatch.setattr("streetops.focus.targets", target)

    def forbidden(*args, **kwargs):
        pytest.fail("A missing vote must not allow a residual wall trim")

    monkeypatch.setattr("streetops.frontage.verify_frontages", forbidden)
    job = post(db, scan)
    sim = Simulator(inventory, ["survey", "trace", "429"])
    assert run_one(db, job, gateway_factory=sim.gateway) == "review"
    assert public_job(db, job)["metrics"]["degraded"]
    assert len(sim.paid) == 3 and not db.ledger()["pending"]
    assert not any(e["kind"] == "wall_spans" for e in db.events(job))


def test_wall_review_keeps_exact_vote_and_creates_a_signed_checkpoint(
    live, scan, inventory, monkeypatch
):
    db = Store(replace(live.settings, compact=True, street_policy="evidence", guard="reconstruct"))
    keep = [[0, 45], [38, 45], [38, 51], [0, 51]]
    cut = [[71, 40], [116, 40], [116, 45], [71, 45]]

    def consider(agent, mask, inv, suggestions):
        return mask, [dict(polygon=keep, kind="closed_ink", action="remove", outcome="keep")], []

    def trim(image, mask, inv, locked, check):
        assert keep in locked
        out = mask.copy()
        out[40:46, 71:117] = 0
        return out, [
            dict(outcome="applied", polygon=cut, label=inv["roads"][0]["id"], pixels=46 * 6)
        ]

    monkeypatch.setattr("streetops.discovery.complete", consider)
    monkeypatch.setattr("streetops.frontage.verify_frontages", trim)
    job = post(db, scan)
    sim = Simulator(inventory, ["survey", "trace"])
    assert run_one(db, job, gateway_factory=sim.gateway) == "review"
    assert len(sim.paid) == 2 and not db.ledger()["pending"]
    assert sum(e["kind"] == "wall_spans" for e in db.events(job)) == 1
    record = db.revision(job)
    entry = next(
        a for a in record["meta"]["alerts"] if "continuous printed ink" in a["description"]
    )
    assert entry["box"] and entry["label"] == inventory["roads"][0]["id"]
    approval_all = approval(record)
    ids = [v for v in approval_all.acknowledged if v != entry["id"]]
    with pytest.raises(Conflict, match="acknowledgement"):
        artifacts.decide(db, job, "operator", approval_all.model_copy(update={"acknowledged": ids}))
    assert artifacts.decide(db, job, "operator", approval_all) == "approved"


def test_retry_wave_uses_one_probe_even_when_that_probe_exits(live):
    """Competing clients share the longest cooldown and a single recovery lease."""
    from time import time

    db = Store(replace(live.settings, live_slots=4))
    for i in range(16):
        make(db, i)

    def claims(pool):
        return [r for r in pool.map(lambda _: db.claim(), range(12)) if r]

    first = time()
    with ThreadPoolExecutor(max_workers=12) as pool:
        running = claims(pool)
        assert len(running) == 4
        pending = [
            (item, db.reserve(item["id"], item["lease"], "read", "original", USD // 10))
            for item in running
        ]

        def rate_limit(pair, seconds):
            item, ref = pair
            assert db.settle(ref, "refused", 0, cooldown=seconds)
            db.fail(
                item["id"],
                item["lease"],
                "rate limit",
                temporary=scheduling.Temporary("rate_limit"),
            )

        list(pool.map(rate_limit, pending, [90, 120, 60, 45]))
        with db.connection() as con:
            gate = con.execute("SELECT until,failures FROM provider_gate").fetchone()
            assert gate["until"] >= first + 120 and gate["failures"] == 1
        assert db.ledger()["pending"] == db.ledger()["spent"] == 0
        assert claims(pool) == []
        advance(db)
        (probe,) = claims(pool)
        assert summary(db)["scheduler"]["circuit"] == "probing"
        expire(db, probe["id"])
        (replacement,) = claims(pool)
        assert probe["lease"] != replacement["lease"]
        with pytest.raises(LostLease):
            db.reserve(probe["id"], probe["lease"], "read", "original", USD // 10)
        ref = db.reserve(replacement["id"], replacement["lease"], "read", "original", USD // 10)
        assert claims(pool) == []
        assert db.settle(ref, "done", USD // 100, {}, {"valid": True})
        assert len(claims(pool)) == 3
        assert summary(db)["scheduler"]["circuit"] == "closed"
        assert db.ledger()["spent"] == USD // 100
