import json

import numpy as np
import pytest
from PIL import Image

from scripts.grade_reference import grade, reference_index
from streetops.masks import digest, fingerprint


def pair(tmp_path, truth, candidate):
    ref = tmp_path / "ref"
    draft = tmp_path / "draft"
    ref.mkdir()
    draft.mkdir()
    for folder, mask in ((ref, truth), (draft, candidate)):
        Image.fromarray(np.uint8(mask) * 255).save(folder / "mask.png")
    dims = list(truth.shape[::-1])
    row = dict(
        key="synthetic",
        source_sha256="scan",
        mask="mask.png",
        sha256=digest(ref / "mask.png"),
        size=dims,
        street_px=int(truth.sum()),
    )
    sha = fingerprint([row])
    (ref / "manifest.json").write_text(
        json.dumps(dict(version="v1", pending=[], reference=[row], reference_sha256=sha))
    )
    (draft / "manifest.json").write_text(
        json.dumps(
            dict(
                format="streetops/v1",
                workflow="test",
                mode="initial",
                revision=1,
                source_sha256="scan",
                size_wh=dims,
                files={"mask.png": digest(draft / "mask.png")},
            )
        )
    )
    return ref, draft, sha


def test_offline_grader_excludes_edges_before_tolerance(tmp_path):
    truth = np.zeros((200, 300), bool)
    truth[20:28, 40:80] = True
    truth[100:120, 130:140] = True
    pred = np.zeros_like(truth)
    pred[19, 40:80] = True
    pred[95:115, 130:140] = True
    pred[140:150, 220:240] = True
    a, b, sha = pair(tmp_path, truth, pred)
    scores, delta = grade(a, b, expected=sha)
    assert scores["missed"] == 320 and scores["extra"] == 200
    assert scores["region_count"] == 2
    assert scores["largest_regions"][0]["missed"] == 320
    assert scores["largest_regions"][1]["extra"] == 200
    assert scores["tolerant_f1"] == pytest.approx(2 * 200 / (520 + 400))
    assert delta.shape == (160, 240) and delta[0, 10] == -1 and delta[120, 190] == 1
    with pytest.raises(ValueError, match="Unapproved"):
        reference_index(a)


@pytest.mark.parametrize(
    "ref,pred,f1,alarm", [(0, 0, None, False), (0, 1, None, True), (1, 0, 0, None), (1, 1, 1, None)]
)
def test_empty_does_not_get_an_automatic_perfect_score(tmp_path, ref, pred, f1, alarm):
    mask = np.zeros((100, 100), bool)
    mask[38:70, 55:67] = True
    a, b, sha = pair(tmp_path, ref * mask, pred * mask)
    s, _ = grade(a, b, expected=sha)
    assert s["tolerant_f1"] == f1 and s["empty_false_alarm"] is alarm


@pytest.mark.parametrize(
    "field", ["source_sha256", "revision", "reference", "draft", "size_wh", "pending"]
)
def test_refuse_mispaired_or_modified_files(tmp_path, field):
    mask = np.zeros((100, 100), bool)
    a, b, sha = pair(tmp_path, mask, mask)
    if field in ("reference", "draft"):
        ((a if field == "reference" else b) / "mask.png").write_bytes(b"changed")
    else:
        path = (a if field == "pending" else b) / "manifest.json"
        d = json.loads(path.read_bytes())
        d[field] = 2
        path.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        grade(a, b, expected=sha)


def test_bundle_checks_all_three_files(tmp_path):
    from scripts.grade_reference import verify_reference
    from streetops.artifacts import labelme

    a = tmp_path / "one"
    a.mkdir()
    mask = np.zeros((72, 128), np.uint8)
    mask[12:24, 16:70] = 255
    Image.fromarray(mask).save(a / "mask.png")
    Image.fromarray(mask).save(a / "scan.jpg")
    (a / "street.json").write_text(json.dumps(labelme(mask)))
    row = dict(
        key="one",
        source_sha256=digest(a / "scan.jpg"),
        mask="one/mask.png",
        sha256=digest(a / "mask.png"),
        labelme_sha256=digest(a / "street.json"),
        size=[128, 72],
        street_px=int((mask > 0).sum()),
    )

    def write():
        sha = fingerprint([row])
        (tmp_path / "manifest.json").write_text(
            json.dumps(dict(version="v1", pending=[], reference=[row], reference_sha256=sha))
        )
        return sha

    assert verify_reference(tmp_path, write())["sheets"] == 1
    (a / "street.json").write_text(json.dumps(labelme(mask * 0)))
    row["labelme_sha256"] = digest(a / "street.json")
    with pytest.raises(ValueError, match="disagree"):
        verify_reference(tmp_path, write())
