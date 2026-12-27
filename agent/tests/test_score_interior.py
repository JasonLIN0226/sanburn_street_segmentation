import numpy as np
import pytest

from scripts.grade_exits import evaluate
from scripts.score_interior import weighted_interior


def scene():
    ref = np.zeros((220, 400), bool)
    ref[40:60, :100] = True
    ref[187:209, 200:320] = True
    own = np.zeros(ref.shape, np.uint16)
    own[40:60, :100] = 1
    own[187:209, 200:320] = 2
    return ref.copy(), ref, np.zeros_like(ref), np.zeros_like(own, dtype=np.int8), own


def test_soft_weight_never_clips_a_band_or_uses_prediction_as_reference():
    pred, ref, void, delta, ids = scene()
    delta[50, [0, 1, 10, 19, 20, 21, 90]] = -1
    pred[delta < 0] = False
    s = weighted_interior(pred, ref, void, delta, ids, 2)
    assert s["missed_weight"] == pytest.approx(0 + 0.05 + 0.5 + 0.95 + 1 + 1 + 1)
    k = weighted_interior(pred.T, ref.T, void.T, delta.T, ids.T, 2)
    assert s["f1"] == pytest.approx(k["f1"])
    assert s["coverage"] == pytest.approx(k["coverage"])
    assert s["weight"] == weighted_interior(ref, ref, void, delta * 0)["weight"]
    assert s["covered"] == 2 and s["severe"] == 0


def test_exit_waiver_preserves_off_street_spill_and_ownership():
    pred, ref, void, delta, ids = scene()
    void[40:60, :35] = True
    ids[void] = 0
    pred[void] = False
    pred[62:69, 20:27] = True
    pred[ids == 2] = False
    delta[~pred & ref] = -1
    delta[pred & ~ref] = 1
    s = weighted_interior(pred, ref, void, delta, ids, 3)
    assert s["coverage"] == [1.0, 0.0, None] and s["roads"] == 2
    assert s["severe"] == s["covered"] == 1
    assert s["extra_weight"] == 49
    assert s["missed_weight"] == np.sum(ids == 2)


def test_match_on_full_mask_first_and_share_intersections_only_once():
    pred, ref, void, _, ids = scene()
    ids[:, 50:70] = 0
    pred[40:60, :8] = False
    raw, delta = evaluate(pred, ref, void, ids, [{"id": "a"}, {"id": "b"}])
    result = weighted_interior(pred, ref, void, delta, ids, 2)
    assert result["f1"] == raw["supported"]["tolerant_f1"] == 1
    assert result["iou"] < 1
    assert result["coverage"] == [1.0, 1.0]
    assert result["weight"] > int((ids[:, 20:] != 0).sum())


def test_blank_is_not_a_perfect_positive_and_missing_prediction_scores_zero():
    pred, ref, void, delta, ids = scene()
    assert weighted_interior(pred, void, void, delta)["f1"] is None
    assert weighted_interior(void, void, void, delta)["iou"] is None
    assert weighted_interior(void, ref, void, -ref.astype(np.int8))["f1"] == 0
    for inputs in [
        (pred, ref, void, delta, ids, 1),
        (pred, ref, ~void, delta),
        (pred, ref, void, delta, None, 2),
        (pred, ref, void, delta.astype(np.uint8)),
        (pred, ref, void[1:], delta),
        (pred, ref, void, delta + 1),
    ]:
        with pytest.raises(ValueError):
            weighted_interior(*inputs)
    ids[100, 100] = 1
    with pytest.raises(ValueError):
        weighted_interior(pred, ref, void, delta, ids, 2)


def test_public_pair_entrypoint_handles_binary_and_owned_labels():
    from scripts.score_interior import score_pair

    pred, ref, void, _, ids = scene()
    pred[40:60, :50] = False
    x = score_pair(pred, ref)
    assert x["inner"]["roads"] == 0 and 0 < x["inner"]["f1"] < 1
    assert score_pair(pred, ref, void, ids, [dict(id="a"), dict(id="b")])["inner"]["roads"] == 2
    assert score_pair(pred, void)["empty_false_alarm"]
    with pytest.raises(ValueError):
        score_pair(pred, ref, roads=[dict(id="a")])
