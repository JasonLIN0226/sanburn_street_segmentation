import io
import json
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from streetops import artifacts
from streetops.config import USD, Settings, dollars
from streetops.contracts import Correction, Decision
from streetops.masks import json_bytes, load_mask
from streetops.metrics import distribution, public_job, summary
from streetops.store import Conflict, Limit, LostLease, Store
from streetops.worker import run_one


def make(store, i):
    job = uuid.uuid4().hex
    store.submit(
        job, str(i), "initial", "actor", "d" * 64, (12, 12), {"workflow": "test"}, USD, str(i)
    )
    return job


def expire(store, job):
    with store.connection(True) as con:
        con.execute("UPDATE jobs SET lease_until=0 WHERE id=?", (job,))


def test_atomic_project_budget(tmp_path):
    s = Store(Settings(tmp_path, live=True, live_slots=8, budget=dollars("1.5")))
    keys = [make(s, i) for i in range(8)]

    def try_spend(job):
        t = s.claim(job)["lease"]
        try:
            return s.reserve(job, t, "read", "sig", USD // 2)
        except Limit:
            return None

    with ThreadPoolExecutor(8) as pool:
        refs = [r for r in pool.map(try_spend, keys) if r]
    assert len(refs) == 3
    assert s.ledger()["available"] == 0
    assert Store(Settings(tmp_path, live=True, budget=50 * USD)).ledger()["budget"] == dollars(
        "1.5"
    )
    s.settle(refs[0], "invalid", USD // 4)
    assert s.ledger()["available"] == USD // 4


def test_concurrent_idempotency(store, scan, envelope):
    def post(i):
        return artifacts.submit(
            store, io.BytesIO(scan), "Town", "replay", "tester", "abc", replay=envelope
        )

    with ThreadPoolExecutor(5) as pool:
        keys = list(pool.map(post, range(5)))
        claimed = list(pool.map(lambda _: store.claim(), range(5)))
    assert len(set(keys)) == len(list(store.cases.iterdir())) == 1
    assert sum(c is not None for c in claimed) == 1
    with pytest.raises(Conflict):
        artifacts.submit(
            store, io.BytesIO(scan), "Else", "replay", "tester", "abc", replay=envelope
        )
    assert len(list(store.cases.iterdir())) == 1


def test_lease_expiry_and_recovery(store, queued):
    t = store.claim()["lease"]
    store.heartbeat(queued, t)
    expire(store, queued)
    t2 = store.claim()["lease"]
    assert t != t2
    with pytest.raises(LostLease):
        store.trace(queued, t, "unsafe")
    with pytest.raises(LostLease):
        store.fail(queued, t, "old")
    expire(store, queued)
    assert run_one(store, queued) == "review"
    assert store.job(queued)["attempt"] == 3
    assert store.revision(queued)["rev"] == 1


def test_crash_inside_request_and_guarded_cancel(live):
    j = make(live, 0)
    t = live.claim()["lease"]
    ref = live.reserve(j, t, "plan", "x", 50)
    with pytest.raises(Conflict):
        live.reserve(j, t, "plan", "x", 50)
    expire(live, j)
    assert live.claim() is None
    assert live.job(j)["state"] == "needs_check"
    assert live.ledger()["pending"] == 50
    live.reconcile(ref, "tester", 18, "invoice-1")
    assert live.ledger()["spent"] == 18
    live.control(j, "test", "retry")
    t2 = live.claim()["lease"]
    ref2 = live.reserve(j, t2, "plan", "x", 50)
    live.control(j, "test", "cancel")
    with pytest.raises(LostLease):
        live.heartbeat(j, t2)
    with pytest.raises(Conflict):
        live.control(j, "test", "retry")
    live.settle(ref2, "done", 10, {}, {"a": 1})
    live.control(j, "test", "retry")
    assert live.cached(j, "plan", "x") == {"a": 1}
    with pytest.raises(Conflict):
        live.cached(j, "plan", "y")
    assert live.ledger()["spent"] == 28
    assert not live.ledger()["pending"]


def test_receipt_over_reservation_freezes_budget(live):
    j = make(live, 1)
    t = live.claim()["lease"]
    ref = live.reserve(j, t, "step", "x", 100)
    assert not live.settle(ref, "invalid", 101)
    assert live.ledger()["available"] < 0
    with pytest.raises(Limit):
        live.reserve(j, t, "next", "x", 10)


def test_replay_rejects_mismatched_sources(store, scan, envelope):
    data = json.loads(envelope)
    with pytest.raises(ValueError):
        artifacts.submit(
            store,
            io.BytesIO(scan),
            "N",
            "replay",
            "a",
            "1",
            replay=json_bytes(data | {"source_sha256": "a" * 64}),
        )
    with pytest.raises(ValueError):
        artifacts.submit(
            store, io.BytesIO(b"<!DOCTYPE html>"), "N", "replay", "a", "1", replay=envelope
        )
    with pytest.raises(Conflict):
        artifacts.submit(store, io.BytesIO(scan), "N", "max", "a", "1", confirm=True)
    assert not store.jobs() and not list(store.cases.iterdir())


@pytest.mark.parametrize("file", ["input", "replay.json"])
def test_corrupted_input(store, queued, file):
    (store.cases / queued / file).write_bytes(b"broken")
    assert run_one(store) == "failed"
    with pytest.raises(KeyError):
        store.revision(queued)
    assert not store.ledger()["spent"]


def approval(record, action="approve"):
    return Decision(
        revision=record["rev"],
        mask_sha256=record["mask"],
        action=action,
        note="Fixture only",
        acknowledged=[a["id"] for a in record["meta"]["alerts"]],
        active_seconds=23,
    )


def test_edit_decide_and_release(store, queued):
    job = queued
    assert run_one(store, job) == "review"
    first = store.revision(job)
    decision = approval(first)
    with pytest.raises(Conflict):
        artifacts.deliver(store, job)
    with pytest.raises(Conflict):
        artifacts.decide(store, job, "tester", decision.model_copy(update={"acknowledged": []}))
    change = Correction(
        revision=1,
        mask_sha256=first["mask"],
        reason="An obstruction",
        strokes=[dict(mode="erase", radius=6, points=[[20, 60], [70, 60]])],
    )
    assert artifacts.correct(store, job, "reviewer", change) == 2
    with pytest.raises(Conflict):
        artifacts.correct(store, job, "reviewer", change)
    with pytest.raises(Conflict):
        artifacts.decide(store, job, "reviewer", decision)
    current = store.revision(job)
    assert current["mask"] != first["mask"] and first == store.revision(job, 1)
    assert artifacts.decide(store, job, "reviewer", approval(current)) == "approved"
    with pytest.raises(Conflict):
        artifacts.decide(store, job, "reviewer", approval(current))
    with artifacts.deliver(store, job) as zip_file:
        assert artifacts.verify_bundle(zip_file)["revision"] == 2
        with zipfile.ZipFile(zip_file) as archive:
            content = {name: archive.read(name) for name in archive.namelist()}
    fake = io.BytesIO()
    with zipfile.ZipFile(fake, "w") as z:
        for f, data in content.items():
            z.writestr(f, data if f != "mask.png" else b"bad")
    with pytest.raises(ValueError):
        artifacts.verify_bundle(fake)
    folder = store.cases / job / current["folder"]
    (folder / "mask.png").write_bytes(b"modified after approval")
    with pytest.raises(Conflict):
        artifacts.deliver(store, job)
    assert public_job(store, job)["metrics"]["edit_fraction"] > 0
    stats = summary(store)["by_mode"]["replay"]
    assert (
        stats["completion"] == 1 and stats["first_pass_acceptance"] == 0 and stats["decided"] == 1
    )


def test_no_automatic_signoff(store, queued):
    run_one(store)
    assert (
        artifacts.decide(store, queued, "human-fixture", approval(store.revision(queued), "reject"))
        == "rejected"
    )
    assert summary(store)["by_mode"]["replay"]["api_per_accepted_usd"] is None
    with pytest.raises(Conflict):
        artifacts.deliver(store, queued)
    assert distribution(range(29))["p95"] is None
    assert distribution(range(31))["p95"] == 28.5


def test_geotiff_roundtrip(store, inventory):
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin

    transform = from_origin(300000, 4293100, 0.5, 0.5)
    with MemoryFile() as f:
        with f.open(
            driver="GTiff",
            width=180,
            height=120,
            count=1,
            dtype="uint8",
            crs="EPSG:32618",
            transform=transform,
        ) as dst:
            dst.write(np.full((120, 180), 255, np.uint8), 1)
        raw = f.read()
    import hashlib

    replay = json_bytes({"inventory": inventory, "source_sha256": hashlib.sha256(raw).hexdigest()})
    j = artifacts.submit(store, io.BytesIO(raw), "GIS", "replay", "tester", "tif", replay=replay)
    assert run_one(store, j) == "review"
    r = store.revision(j)
    folder = artifacts.verify(store, j, r)
    assert r["meta"]["geo"]
    with rasterio.open(folder / "mask.tif") as src:
        assert src.crs.to_epsg() == 32618 and src.transform == transform and src.nodata is None
        assert np.array_equal(src.read(1) > 0, load_mask(folder / "mask.png"))


def test_camden_real_archive_equivalence(store):
    job = artifacts.example(store, "fixture", "archive")
    assert run_one(store, job) == "review"
    record = store.revision(job)
    m = record["meta"]
    assert m["size_wh"] == [6450, 7650] and m["tiles"] == 12 and len(m["roads"]) == 17
    assert any(
        a["kind"] == "junction" and a["description"] == "market / federal" for a in m["alerts"]
    )
    ref = load_mask(Path(__file__).parent / "camden-reference.png")
    folder = artifacts.verify(store, job, record)
    assert np.array_equal(load_mask(folder / "mask.png"), ref)
    assert np.array_equal(load_mask(folder / "labelme.json"), ref)
    assert store.ledger()["requests"] == 0
    metrics = public_job(store, job)["metrics"]
    assert metrics["trajectory_pass"] and metrics["source_coverage"] is None


def test_multipage_scan_is_not_a_thumbnail(tmp_path):
    from PIL import Image

    first = Image.new("RGB", (180, 120), "white")
    p = tmp_path / "two.tif"
    first.save(p, save_all=True, append_images=[Image.new("RGB", (18, 12), "black")])
    with pytest.raises(ValueError, match="reduced-size"):
        artifacts.inspect_input(p)


def test_reduced_tiff_previews_on_archival_scans(tmp_path):
    from PIL import Image, TiffImagePlugin

    p = tmp_path / "scan.tif"
    with TiffImagePlugin.AppendingTiffWriter(p, new=True) as writer:
        Image.new("RGB", (180, 120), "white").save(writer, format="TIFF")
        writer.newFrame()
        Image.new("RGB", (18, 12), "black").save(writer, format="TIFF", tiffinfo={254: 1})
    assert artifacts.inspect_input(p) == ((180, 120), "TIFF")


def test_late_receipt_unblocks_explicit_retry_only(live):
    j = make(live, 100)
    token = live.claim()["lease"]
    ref = live.reserve(j, token, "read", "sig", 100)
    expire(live, j)
    assert live.claim() is None
    assert live.job(j)["state"] == "needs_check"
    assert live.settle(ref, "done", 53, {}, {"a": 1})
    assert live.ledger()["spent"] == 53 and not live.ledger()["pending"]
    assert live.job(j)["state"] == "failed"
    assert live.claim() is None
    with pytest.raises(Conflict):
        live.reconcile(ref, "operator", 53, "double-settle")
    live.control(j, "test", "retry")
    assert live.claim()["id"] == j
    assert live.cached(j, "read", "sig") == {"a": 1}


def test_operating_metrics_distinguish_missing_from_zero(store, queued):
    from streetops.metrics import prometheus

    before = summary(store)["by_mode"]["replay"]
    assert before["oldest_waiting_s"] is not None and before["oldest_review_s"] is None
    assert run_one(store) == "review"
    pending = summary(store)["by_mode"]["replay"]
    assert pending["oldest_waiting_s"] is None and pending["oldest_review_s"] is not None
    assert (
        pending["mean_recorded_active_s"] is None and pending["mean_approved_edit_fraction"] is None
    )
    assert "streetops_mean_recorded_active_s{" not in prometheus(summary(store))
    artifacts.decide(store, queued, "fixture", approval(store.revision(queued)))
    data = summary(store)
    current = data["by_mode"]["replay"]
    assert current["oldest_review_s"] is None
    assert current["active_review_samples"] == 1 and current["mean_recorded_active_s"] == 23
    assert current["correction_samples"] == 1 and current["mean_approved_edit_fraction"] == 0
    assert 'streetops_mean_recorded_active_s{mode="replay"} 23' in prometheus(data)


def test_metric_detects_unclaimed_expiry(store, queued):
    store.claim(queued)
    expire(store, queued)
    assert summary(store)["by_mode"]["replay"]["expired_leases"] == 1
    assert run_one(store) == "review"
    assert summary(store)["by_mode"]["replay"]["expired_leases"] == 0
