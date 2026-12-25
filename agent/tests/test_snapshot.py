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


def test_isolated_backup_restore_and_corruption(store, queued, tmp_path):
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
