import json
import sys

import numpy as np
import pytest
from PIL import Image

from scripts.audit_connections import connections, main


def data():
    mask = np.zeros((250, 300), bool)
    mask[95:155, 20:280] = True
    spec = dict(
        links=[["route", "junction", [0, 55, 300, 190], [55, 125], [245, 125]]],
        controls=[["clear", [175, 211]]],
    )
    return mask, spec


@pytest.mark.parametrize("mode", ["ok", "gap", "outside", "strand", "overfill", "missing"])
def test_check_local_width_and_spill_independently(mode):
    mask, spec = data()
    if mode in {"gap", "outside", "strand"}:
        mask[:, 133:164] = False
    if mode == "outside":
        mask[5:150, 30:86] = mask[5:150, 210:260] = True
        mask[5:45, 30:260] = True
    if mode == "strand":
        mask[121:129, 120:180] = True
    if mode == "overfill":
        mask[:] = True
    if mode == "missing":
        mask[:, 165:] = False
    before = mask.copy()
    info = connections(mask, **spec)
    assert np.array_equal(before, mask)
    link = info["links"][0]
    assert link["entry"] and link["target"] == (mode != "missing")
    assert link["connected"] == (mode in {"ok", "overfill"})
    assert info["controls"][0]["clear"] == (mode != "overfill")


@pytest.mark.parametrize(
    "bad", ["dup", "badkind", "tiny", "edge", "outside", "point", "float", "none"]
)
def test_probe_configuration_rejects_bad_landmarks(bad):
    mask, spec = data()
    q = spec["links"][0]
    if bad == "dup":
        q[0] = "clear"
    if bad == "badkind":
        q[1] = "other"
    if bad == "tiny":
        q[4] = [65, 125]
    if bad == "edge":
        q[3] = [2, 120]
    if bad == "outside":
        q[2] = [0, 0, 450, 100]
    if bad == "point":
        q[4] = [True, 125]
    if bad == "float":
        q[3] = [77.01, 125]
    if bad == "none":
        spec["controls"] = []
    with pytest.raises(ValueError):
        connections(mask, **spec)


def test_native_cli_is_read_only(tmp_path, capsys, monkeypatch):
    mask, spec = data()
    path = tmp_path / "mask.png"
    cfg = tmp_path / "links.json"
    Image.fromarray(mask.astype(np.uint8) * 255).save(path)
    cfg.write_text(json.dumps(spec))
    initial = path.read_bytes(), cfg.read_bytes()
    monkeypatch.setattr(sys, "argv", ["audit_connections", str(path), str(cfg)])
    main()
    assert json.loads(capsys.readouterr().out) == connections(mask, **spec)
    assert (path.read_bytes(), cfg.read_bytes()) == initial


def test_a_saved_trial_sheet_uses_its_own_windows(tmp_path, monkeypatch, capsys):
    import json
    import sys

    from PIL import Image

    from scripts.audit_connections import main

    sheet = {
        "links": [["across", "junction", [0, 0, 200, 160], [40, 70], [155, 70]]],
        "controls": [["empty", [30, 125]]],
    }
    spec = tmp_path / "links.json"
    spec.write_text(json.dumps({"A": sheet, "B": {}}))
    mask = tmp_path / "mask.png"
    raw = np.zeros((160, 200), dtype=np.uint8)
    raw[30:100, :] = 255
    Image.fromarray(raw).save(mask)
    monkeypatch.setattr(sys, "argv", ["audit", str(mask), str(spec), "--sheet", "A"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["links"][0]["connected"] and report["controls"][0]["clear"]
