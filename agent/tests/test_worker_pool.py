"""Black-box process drills in a throw-away database. No real key or external requests."""

from __future__ import annotations

import json
import multiprocessing
import os
import sys
from collections import Counter
from io import BytesIO

import pytest
from test_agent import Simulator, amount
from test_lifecycle import expire

from streetops.artifacts import submit, verify
from streetops.config import Settings
from streetops.metrics import public_job
from streetops.store import Store
from streetops.worker import run_one


def _child(root, inventory, crash, barrier):
    def offline(event, args):
        if event in ("socket.connect", "socket.getaddrinfo"):
            raise RuntimeError("No network in process drills")

    sys.addaudithook(offline)
    os.environ["OPENAI_API_KEY"] = "not-a-real-credential"

    class Crash(Store):
        def trace(self, job, token, kind, data=None, stage=None):
            super().trace(job, token, kind, data, stage)
            if crash == "settled" and stage == "render":
                os._exit(72)
            if crash == "pending" and kind == "transfer" and data["phase"] == "generate":
                os._exit(73)

    store = Crash(Settings(root, live=True, compact=False, live_slots=2))
    if barrier:
        barrier.wait(timeout=60)
    while True:
        sim = Simulator(inventory, ["read", "plan"])
        state = run_one(store, gateway_factory=sim.gateway)
        if state is None:
            return
        assert state == "review"


def _pool(store, inventory, *, count=1, crash=None):
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(count) if count > 1 else None
    pool = [
        ctx.Process(target=_child, args=(store.root, inventory, crash, barrier))
        for _ in range(count)
    ]
    try:
        for proc in pool:
            proc.start()
        for proc in pool:
            proc.join(timeout=100)
            assert proc.exitcode == {None: 0, "settled": 72, "pending": 73}[crash]
    finally:
        for proc in pool:
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=10)


def test_contended_processes(live, scan, inventory):
    actors = {
        submit(live, BytesIO(scan), "Fixture", "initial", owner, str(i), confirm=True): owner
        for owner in ("A", "B", "C")
        for i in range(8)
    }
    _pool(live, inventory, count=4)
    active = set()
    order = []
    high = 0
    with live.connection() as con:
        for job, kind in con.execute(
            "SELECT job,kind FROM events WHERE kind IN ('claimed','draft') ORDER BY seq"
        ):
            if kind == "claimed":
                assert job not in active
                order.append(actors[job])
                active.add(job)
                high = max(high, len(active))
            else:
                active.remove(job)
        assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert Counter(order) == Counter(actors.values())
    assert all(set(order[n : n + 3]) == {"A", "B", "C"} for n in range(0, len(order), 3))
    assert not active and 0 < high <= 2
    assert live.ledger()["spent"] == len(actors) * amount() * 2 and live.ledger()["pending"] == 0
    for job in actors:
        assert live.job(job)["attempt"] == live.job(job)["revision"] == 1
        verify(live, job, live.revision(job))
    print(
        json.dumps(
            dict(
                processes=4,
                actors=3,
                jobs=len(actors),
                peak_live=high,
                unique_drafts=len(order),
                pending=0,
                first_round=order[:3],
            )
        )
    )


@pytest.mark.parametrize("crash", ["pending", "settled"])
def test_process_kill_on_each_side_of_receipt(live, scan, inventory, crash):
    job = submit(live, BytesIO(scan), "Fixture", "initial", "ops", "only", confirm=True)
    _pool(live, inventory, crash=crash)
    before = live.ledger()
    assert live.job(job)["state"] == "running" and live.job(job)["revision"] == 0
    expire(live, job)
    _pool(live, inventory)
    row = public_job(live, job)
    assert live.ledger() == before
    if crash == "pending":
        assert row["state"] == "needs_check" and row["revision"] == 0 and before["pending"] > 0
    else:
        assert row["state"] == "review" and row["revision"] == 1 and before["pending"] == 0
        assert row["metrics"]["checkpoints_used"] == 2
        verify(live, job, live.revision(job))
