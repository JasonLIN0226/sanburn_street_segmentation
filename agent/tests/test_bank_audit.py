import numpy as np
import pytest

from scripts.audit_banks import audit


def test_sidedness_rejects_a_full_mask_inverted_mask_or_missing_bank():
    gray = np.full((120, 200), 190, np.uint8)
    gray[60, :] = 30
    mask = np.zeros_like(gray, bool)
    mask[60:] = True
    probes = [["bank", [30, 60], [170, 60], 1], ["reverse", [170, 60], [30, 60], -1]]
    result = audit(gray, mask, probes, [[0, 0, 1, 5], [0, 80, 10, 90]])
    assert result["sidedness"] == 1 and result["low_ink_occupancy"] == 0.5
    assert all(p["near_ink"] == p["correct_sides"] == 101 for p in result["probes"])
    for pred, key in (
        (~mask, "reversed"),
        (mask & False, "both_outside"),
        (mask | True, "both_inside"),
    ):
        other = audit(gray, pred, probes)
        assert other["sidedness"] == 0 and other["low_ink_occupancy"] is None
        assert all(p[key] == 101 for p in other["probes"])


def test_reports_missing_print_without_filtering_and_uses_native_tolerance():
    gray = np.full((200, 200), 252, np.uint8)
    mask = np.zeros_like(gray, bool)
    mask[:, 110:] = True
    probes = [["vertical", [100, 20], [100, 175], -1]]
    assert audit(gray, mask, probes)["probes"][0]["near_ink"] == 0
    assert audit(gray, mask, probes)["sidedness"] == 1
    assert audit(gray, mask, probes, tolerance=8)["sidedness"] == 0


@pytest.mark.parametrize(
    "item",
    [
        ["a", [50, 50], [50, 50], 1],
        ["a", [0, 0], [50, 50], 1],
        ["a", [20, 20], [50, 20], 0],
        ["a", [1], [2], 1],
        ["a", [10, 10.6], [20, 40], 1],
    ],
)
def test_rejects_degenerate_or_off_sheet_probes(item):
    gray = np.zeros((100, 100), np.uint8)
    with pytest.raises(ValueError):
        audit(gray, gray > 0, [item])


def test_any_ink_diagnostic_excludes_frame_and_counts_unrelated_marks():
    from scripts.audit_banks import proximity

    gray = np.full((400, 400), 220, np.uint8)
    mask = np.zeros_like(gray, dtype=bool)
    assert proximity(gray, mask)["fraction"] is None
    mask[180:, :] = True
    assert proximity(gray, mask)["beyond100"] == 398
    gray[170, :] = 30
    assert proximity(gray, mask) == dict(
        boundary_samples=398, within15=398, fraction=1.0, beyond100=0
    )
    with pytest.raises(ValueError):
        proximity(gray, mask.T[:10])


def test_cli_reproduces_native_png_boundary_diagnostic(tmp_path, monkeypatch, capsys):
    import json
    import sys

    import cv2
    from PIL import Image

    from scripts.audit_banks import main, proximity

    source = tmp_path / "scan.png"
    mask_file = tmp_path / "binary.png"
    spec = tmp_path / "banks.json"
    pixels = np.full((180, 240, 3), 215, np.uint8)
    # The luminance falls on opposite sides of the threshold when rounded.
    pixels[90, :] = [144, 145, 145]
    Image.fromarray(pixels).save(source)
    mask = np.zeros(pixels.shape[:2], bool)
    mask[90:] = True
    Image.fromarray(mask.astype(np.uint8) * 255).save(mask_file)
    spec.write_text(json.dumps(dict(probes=[["test", [30, 90], [210, 90], 1]])))
    monkeypatch.setattr(sys, "argv", ["audit_banks", str(source), str(mask_file), str(spec)])
    main()
    result = json.loads(capsys.readouterr().out)
    ink = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
    assert result["proximity"] == proximity(ink, mask)
    assert result["probes"][0]["correct_sides"] == 101


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("side", [-1, 1])
def test_free_end_rejects_missing_and_overshot_streets_even_on_perfect_approaches(direction, side):
    from scripts.audit_banks import audit_tips

    gray = np.full((200, 380), 220, np.uint8)
    x = np.arange(380)
    incoming = (x - 190) * direction <= 0
    gray[99:102, incoming] = 40
    inside = (np.arange(200) - 100) * direction * side >= 0
    tips = [["end", [190 - 100 * direction, 100], [190, 100], side]]
    nominal = inside[:, None] & incoming[None, :]
    for mask, expected in (
        (nominal, (True, False)),
        (nominal | inside[:, None], (True, True)),
        (nominal & False, (False, False)),
        (inside[:, None] & ~incoming[None, :], (False, True)),
    ):
        result = audit_tips(gray, mask, tips)
        row = result["tips"][0]
        assert (row["before"], row["beyond"]) == expected
        assert row["ink_before"] and not row["ink_beyond"]
        assert result["total"] == 1 and result["correct"] == int(expected == (True, False))
    # One isolated pixel beyond the bank cannot decide the entire check.
    nominal[100 + 4 * direction * side, 190 + 15 * direction] = True
    assert audit_tips(gray, nominal, tips)["correct"] == 1


@pytest.mark.parametrize(
    "tips",
    [
        [],
        [["a", [0, 2], [0, 3], 1]],
        [["a", [15, 15], [99, 99], 1]],
        [["a", [-1, 9], [50, 45], 1]],
        [["a", [50, 10], [50, 70], 0]],
        [["a", [50, 10], [50, 70], True]],
    ],
)
def test_free_end_check_requires_on_scan_evidence(tips):
    from scripts.audit_banks import audit_tips

    gray = np.full((100, 100), 200, np.uint8)
    with pytest.raises(ValueError):
        audit_tips(gray, gray < 100, tips)


def test_thick_ink_reports_ambiguous_insets_without_rescoring_a_miss():
    from scripts.audit_banks import audit_tips

    gray = np.full((120, 180), 232, np.uint8)
    gray[45:59, :101] = 42
    mask = np.zeros_like(gray, bool)
    mask[59:, :101] = True
    result = audit_tips(gray, mask, [["wide", [30, 50], [100, 50], 1]])
    row = result["tips"][0]
    assert row["ink_before"] and not row["ink_beyond"]
    assert row["inset_ink"] == [[True] * 3, [False] * 3]
    assert row["inset_street"] == [[False] * 3, [False] * 3]
    assert not row["stops"] and result["correct"] == 0
