import numpy as np
import pytest

from scripts.proposal_coverage import opportunity_summary, score_candidates


def frame():
    draft = np.zeros((110, 120), bool)
    truth = draft.copy()
    void = draft.copy()
    truth[35:45, 20:100] = True
    owner = truth.astype(np.uint8)
    return draft, truth, void, truth.copy(), owner, [0.0]


def box(x, y):
    return [[x, 35], [y, 35], [y, 44], [x, 44]]


def test_duplicates_never_inflate_area_and_a_fragment_is_not_a_complete_street():
    v = score_candidates(*frame(), [box(20, 49), box(20, 49), box(50, 77)], accepted=[0])
    assert v["total"] == 800 and v["matched"] == v["new"] == 580 and v["accepted"] == 300
    assert v["weak"][0]["single"] == 300 and v["risk"] == 0
    s = opportunity_summary([v])
    assert s["half"] == 0 and s["near_full"] == 0 and s["touched"] == 1
    assert s["precision"] == 1 and s["recall"] == pytest.approx(0.725)


def test_rois_overfill_and_invalid_geometry_receive_no_free_credit():
    malformed = [[-1, 1], [50, 30], [25, 15]]
    v = score_candidates(
        *frame(), [[[10, 9], [109, 9], [109, 95], [10, 95]], malformed, box(20, 99)]
    )
    s = opportunity_summary([v])
    assert s["near_full"] == s["half"] == 1 and s["invalid"] == 1
    assert s["precision"] < 0.1 and s["risk"] > 0 and s["recall"] == 1
    assert s["accepted"] == 0 and s["f1"] < 0.2


def test_skip_void_keep_boundary_weights_and_avoid_false_zeroes():
    draft, truth, void, missed, owner, cov = frame()
    truth[0:20, 10:40] = True
    void[0:20, 10:40] = True
    q = score_candidates(
        draft, truth, void, missed, owner, cov, [[[10, 0], [39, 0], [39, 20], [10, 20]]]
    )
    assert q["new"] == 30 and q["matched"] == 0
    v = opportunity_summary([score_candidates(*frame(), [])])
    assert v["precision"] is None and v["recall"] == 0 and v["f1"] == 0
    blank = np.zeros_like(draft)
    summary = opportunity_summary([score_candidates(blank, blank, blank, blank, None, [], [])])
    assert summary["recall"] is None and summary["f1"] is None
    with pytest.raises(ValueError):
        score_candidates(*frame(), [], accepted=[0])
    with pytest.raises(ValueError):
        score_candidates(truth, truth, void, missed, owner, cov, [])


def test_ragged_and_overflowing_vertices_are_unusable():
    bad = [[[0, 2], [9], [9, 1]], [[2**120, 6], [3, 12], [1, 4]], [[4, 4], [8, 8], [8, 4], [4, 8]]]
    v = score_candidates(*frame(), [*bad, box(20, 99)], accepted=iter([3]))
    assert v["accepted"] == 800
    assert opportunity_summary([v])["invalid"] == 3


def test_non_miss_border_inside_tolerance_is_neither_free_recall_nor_overpaint_risk():
    v = score_candidates(*frame(), [box(10, 117)], accepted=[0])
    # 10 spare columns on one side and 18 on the other. Only the last three
    # exceed 15 px. The width weights are 4/6, 3/6 and 2/6 in those columns.
    assert v["matched"] == 800 and v["accepted"] == 800
    assert v["risk"] == pytest.approx(15.0)
    assert v["new"] > v["matched"] + v["risk"]
    assert opportunity_summary([v])["precision"] < 0.8
