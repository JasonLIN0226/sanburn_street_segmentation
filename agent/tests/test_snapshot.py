import runpy
import shutil
from pathlib import Path

import pytest

from streetops.artifacts import decide, deliver, verify_bundle
from streetops.config import Settings
from streetops.contracts import Decision
from streetops.store import Store
from streetops.worker import run_one

module = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "snapshot.py"))
capture, verify = module["capture"], module["verify"]


@pytest.mark.parametrize("schema", [1, 2])
def test_isolated_backup_restore_and_corruption(store, queued, tmp_path, schema):
    target = tmp_path / "snapshot"
    with pytest.raises(ValueError, match="drained"):
        capture(store.root, target)
    assert not target.exists()
    assert run_one(store) == "review"
    first = store.revision(queued)
    decide(
        store,
        queued,
        "tester",
        Decision(
            revision=1,
            mask_sha256=first["mask"],
            note="Test only",
            action="approve",
            acknowledged=[x["id"] for x in first["meta"]["alerts"]],
            active_seconds=None,
        ),
    )
    # A private side file or unrelated registry must never travel with the backup.
    (store.root / "unexpected.txt").write_text("private")
    (store.cases / queued / "sidecar.bin").write_text("extra")
    with store.connection(True) as con:
        if schema == 1:
            for name in ("delays", "turns", "provider_gate"):
                con.execute("DROP TABLE " + name)
            con.execute("PRAGMA user_version=1")
        else:
            con.execute("UPDATE provider_gate SET failures=2,until=100")
    result = capture(store.root, target)
    assert result == verify(target)
    assert result["jobs"] == result["revisions"] == 1
    assert not (target / "unexpected.txt").exists()
    assert not (target / "cases" / queued / "sidecar.bin").exists()
    with pytest.raises(ValueError):
        capture(store.root, target)
    restore = tmp_path / "restore"
    shutil.copytree(target, restore)
    recovered = Store(Settings(restore))
    assert recovered.job(queued)["state"] == "approved"
    with recovered.connection() as con:
        assert con.execute("PRAGMA user_version").fetchone()[0] == 2
        assert con.execute("SELECT failures FROM provider_gate").fetchone()[0] == (
            2 if schema == 2 else 0
        )
    assert recovered.revision(queued) == first
    with deliver(recovered, queued) as z:
        assert verify_bundle(z)["revision"] == 1
    (target / "cases" / queued / first["folder"] / "mask.png").write_bytes(b"broken")
    with pytest.raises(ValueError, match="corrupt"):
        verify(target)


def test_snapshot_refuses_to_follow_links(store, queued, tmp_path):
    assert run_one(store) == "review"
    path = store.cases / queued / "input"
    source = tmp_path / "outside"
    path.rename(source)
    path.symlink_to(source)
    with pytest.raises(ValueError, match="linked"):
        capture(store.root, tmp_path / "copy")
    assert not (tmp_path / "copy").exists()


def test_snapshot_refuses_missing_scheduler(store, tmp_path):
    with store.connection(True) as con:
        con.execute("DELETE FROM provider_gate")
    with pytest.raises(ValueError, match="scheduling"):
        capture(store.root, tmp_path / "copy")
