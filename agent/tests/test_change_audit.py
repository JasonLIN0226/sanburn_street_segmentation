import numpy as np
import pytest

from scripts.audit_changes import changes


def test_change_boxes_partition_added_and_removed_pixels_once():
    old = np.array([[255, 0, 0, 0, 255], [0, 0, 0, 0, 0]], np.uint8)
    ref = np.array([[0, 1, 1, 0, 1], [1, 0, 1, 0, 0]], bool)
    result = changes(old, 255 - old, ref, {"left": [0, 0, 3, 2], "right": [2, 0, 4, 2]})
    assert result["by_box"]["left"]["added"] == 3
    assert result["by_box"]["left"]["added_in_reference"] == 2
    assert result["by_box"]["right"]["added_in_reference"] == 0
    assert result["shared"]["added_in_reference"] == 2
    assert result["outside"]["removed_in_reference"] == 1
    assert result["total"] == dict(added=8, added_in_reference=4, removed=2, removed_in_reference=1)
    for name, total in result["total"].items():
        assert total == sum(
            v[name] for v in [result["outside"], result["shared"], *result["by_box"].values()]
        )


def test_non_integer_scale_preserves_half_open_native_corners():
    old = np.zeros((7, 7), bool)
    result = changes(old, ~old, np.ones((3, 3), bool), {"corner": [2, 2, 4, 4]})
    assert result["total"]["added"] == 9
    assert result["by_box"]["corner"]["added"] == 1
    assert result["outside"]["added"] == 8


def test_reject_different_grids_or_invalid_boxes():
    old = np.zeros((10, 10), bool)
    for candidate, reference, boxes in [
        (old[:5], old, {}),
        (old, old[:5], {}),
        (old, old, {"one": [0, 0, 11, 1]}),
        (old, old, {"two": [0.1, 0, 2, 1]}),
    ]:
        with pytest.raises(ValueError):
            changes(old, candidate, reference, boxes)
