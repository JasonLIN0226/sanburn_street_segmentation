"""No network or real labels. Exercise the paid path with metered fake Responses calls."""

import base64
import json
from dataclasses import replace
from io import BytesIO
from itertools import pairwise

import httpx
import pytest
from conftest import as_sketch
from PIL import Image

from streetops.agent import VisionAgent, policy
from streetops.artifacts import submit
from streetops.config import MODEL, Settings
from streetops.contracts import tiles, trim_windows
from streetops.metrics import public_job
from streetops.provider import Gateway, count_views, pixels
from streetops.store import Conflict, Store
from streetops.worker import run_one


@pytest.mark.parametrize(
    "size", [(1, 1), (2304, 2305), (4400, 4400), (4417, 4417), (6450, 7650), (8400, 7300)]
)
def test_windows_cover_the_same_sheet_with_no_redundant_tail(size):
    original = tiles(*size)
    new = trim_windows(original)
    assert original == tiles(*size)
    assert [t["id"] for t in original] == [t["id"] for t in new]
    for old, tile in zip(original, new, strict=True):
        for axis in (0, 1):
            x, y = old["box"][axis::2]
            a, b = tile["box"][axis::2]
            assert x <= a < b <= y
    for axis in (0, 1):
        intervals = sorted({tuple(t["box"][axis::2]) for t in new})
        assert intervals[0][0] == 0 and intervals[-1][1] == size[axis]
        assert all(a[1] - b[0] == 192 for a, b in pairwise(intervals))


def test_evidence_is_explicit_and_limit_is_local_to_trace(monkeypatch):
    monkeypatch.setenv("STREETOPS_STREET_POLICY", "evidence")
    monkeypatch.setenv("STREETOPS_MEMORY", "lean")
    monkeypatch.setenv("STREETOPS_TRIM_OVERLAP", "1")
    cfg = Settings.load()
    assert cfg.street_policy == "evidence" and cfg.memory == "lean" and cfg.trim_overlap
    image = Image.new("RGB", (90, 90))
    agent = VisionAgent(image, None, None, None, street_policy="evidence")
    guide, _, _, tools = agent.instructions("trace", ["trace_map"])
    assert "elevated" in guide and "predominantly dashed" in guide
    assert "width" in tools["trace_map"][1]
    assert "Stop where either side ends" in policy("trace")
    assert "width" not in agent.instructions("select", ["remember_map"])[3]["trace_map"][1]
    with pytest.raises(ValueError):
        replace(cfg, street_policy="bogus")


def test_trimmed_views_preserve_scale_offsets_and_native_details():
    class Inspect:
        def call(self, step, guide, content, *args, **kwargs):
            if step == "survey.0":
                return dict(
                    name="remember_map",
                    arguments=dict(
                        landmarks=[], regions=[dict(box=[690, 90, 1810, 190], question="Corner?")]
                    ),
                )
            for i in range(1, len(content), 2):
                desc = json.loads(content[i]["text"])
                x, y, r, b = desc["box"]
                scale = 1 if desc.get("native") else 2 / 3
                im = Image.open(
                    BytesIO(base64.b64decode(content[i + 1]["image_url"].split(",")[1]))
                )
                assert list(im.size) == desc["display_wh"]
                assert (
                    abs(im.width - (r - x) * scale) <= 1 and abs(im.height - (b - y) * scale) <= 1
                )
            assert len(content) == 11 and desc["native"] and im.size == (1120, 100)
            return dict(name="trace_map", arguments=as_sketch(dict(roads=[])))

    agent = VisionAgent(
        Image.new("RGB", (3050, 2620)), Inspect(), lambda *a: None, lambda: None, trim_overlap=True
    )
    assert len(agent.compact()["tiles"]) == 4


def test_nonstandard_images_use_real_count():
    part = pixels(Image.new("RGB", (100, 50)), "caption")[1]
    for candidate in [dict(part, detail="auto"), dict(part, image_url="file-id")]:
        before = candidate.copy()
        assert count_views([candidate]) == 0 and candidate == before


class Meter:
    def __init__(self, inventory):
        self.inventory = inventory
        self.counts = []
        self.generated = []
        self.input_tokens = 1600

    def request(self, req):
        body = json.loads(req.content)
        assert "labelme" not in str(body) and "Ground-Truth" not in str(body)
        if req.url.path.endswith("/input_tokens"):
            self.counts.append(body)
            return httpx.Response(200, json={"input_tokens": 1600})
        self.generated.append(body)
        tool = body["tools"][0]["name"]
        args = (
            dict(landmarks=[dict(kind="street", at=[71, 59], evidence="Two banks")], regions=[])
            if tool == "remember_map"
            else as_sketch(self.inventory)
        )
        return httpx.Response(
            200,
            json=dict(
                model=MODEL,
                status="completed",
                usage=dict(input_tokens=self.input_tokens, output_tokens=220),
                output=[dict(type="function_call", name=tool, arguments=json.dumps(args))],
            ),
        )

    def gateway(self, s, item):
        return Gateway(s, item, transport=httpx.MockTransport(self.request))


def job(store, scan, key, actor="alice", **kwargs):
    return submit(store, BytesIO(scan), "Source", "initial", actor, key, confirm=True, **kwargs)


def test_evidence_uses_identical_survey_and_pixels_without_early_verdict(live, scan, inventory):
    from streetops.store import A071_SURVEY_WORKFLOW

    old = Store(replace(live.settings, compact=True, memory="lean", street_policy="evidence"))
    new = Store(replace(old.settings, memory="evidence"))
    meter = Meter(inventory)
    first = job(old, scan, "baseline")
    assert run_one(old, first, gateway_factory=meter.gateway) == "review"
    with old.connection(True) as con:
        con.execute(
            "UPDATE jobs SET config=json_set(config,'$.workflow',?) WHERE id=?",
            (A071_SURVEY_WORKFLOW, first),
        )
    second = job(new, scan, "evidence")
    assert run_one(new, second, gateway_factory=meter.gateway) == "review"
    assert len(meter.generated) == len(meter.counts) == 3
    before, after = meter.generated[1:]
    assert "Two banks" in str(before) and "Two banks" not in str(after)
    assert "Two banks" not in str(meter.counts[-1])
    b, a = (x["input"][1]["content"] for x in (before, after))
    assert json.loads(a[0]["text"])["anchors_by_image"] == {"1": [[71, 59]]}
    assert b[1:] == a[1:] and before["input"][0] == after["input"][0]
    assert before["tools"] == after["tools"]
    rec = public_job(new, second)
    assert rec["requests"] == 1 and rec["metrics"]["survey_reused"]
    assert rec["metrics"]["trajectory_pass"] and rec["candidate"]["memory"] == "evidence"
    third = job(new, scan, "cold", actor="bob")
    assert run_one(new, third, gateway_factory=meter.gateway) == "review"
    assert meter.generated[3] == meter.generated[0] and meter.generated[4] == after


@pytest.mark.parametrize("source", ["A07.1", "A08"])
def test_facts_reuse_only_the_survey_and_leave_all_drawing_views_intact(
    live, scan, inventory, source
):
    from streetops.store import A071_SURVEY_WORKFLOW, A08_SURVEY_WORKFLOW

    old = Store(
        replace(
            live.settings,
            compact=True,
            memory="lean" if source == "A07.1" else "evidence",
            street_policy="evidence",
        )
    )
    new = Store(replace(old.settings, memory="facts"))
    meter = Meter(inventory)
    first = job(old, scan, "original")
    assert run_one(old, first, gateway_factory=meter.gateway) == "review"
    with old.connection(True) as con:
        con.execute(
            "UPDATE jobs SET config=json_set(config,'$.workflow',?) WHERE id=?",
            (A071_SURVEY_WORKFLOW if source == "A07.1" else A08_SURVEY_WORKFLOW, first),
        )
    second = job(new, scan, "facts")
    assert run_one(new, second, gateway_factory=meter.gateway) == "review"
    assert len(meter.generated) == len(meter.counts) == 3
    b, a = meter.generated[1:]
    left, right = (req["input"][1]["content"] for req in (b, a))
    assert json.loads(right[0]["text"])["facts_by_image"] == {"1": [[71, 59, "Two banks"]]}
    assert left[1:] == right[1:] and b["input"][0] == a["input"][0] and a["tools"] == b["tools"]
    rec = public_job(new, second)
    assert (
        rec["requests"] == 1
        and rec["metrics"]["survey_reused"]
        and rec["metrics"]["trajectory_pass"]
    )
    third = job(new, scan, "cold", actor="someone-else")
    assert run_one(new, third, gateway_factory=meter.gateway) == "review"
    assert meter.generated[3:] == [meter.generated[0], a]


def test_lean_counts_are_small_and_traces_are_never_inherited(live, scan, inventory):
    full = Store(replace(live.settings, compact=True, street_policy="evidence"))
    lean = Store(replace(full.settings, memory="lean"))
    meter = Meter(inventory)
    first = job(full, scan, "baseline")
    assert run_one(full, first, gateway_factory=meter.gateway) == "review"
    second = job(lean, scan, "resume")
    assert run_one(lean, second, gateway_factory=meter.gateway) == "review"
    assert len(meter.generated) == len(meter.counts) == 3
    assert meter.generated[1] == meter.generated[2]
    orig = meter.generated[-1]["input"][1]["content"]
    probe = meter.counts[-1]["input"][1]["content"]
    assert orig[:-1] == probe[:-1]
    assert orig[-1]["image_url"].startswith("data:image/jpeg")
    assert probe[-1]["image_url"].startswith("data:image/png")
    blank = Image.open(BytesIO(base64.b64decode(probe[-1]["image_url"].split(",")[1])))
    assert blank.size == (180, 120) and blank.getbbox() is None
    rec = public_job(lean, second)
    assert rec["requests"] == 1 and rec["metrics"]["trajectory_pass"]
    assert rec["metrics"]["survey_reused"] and rec["metrics"]["transport"]["source_views"] == 1
    assert rec["candidate"]["memory"] == "lean" and rec["candidate"]["street_policy"] == "evidence"
    assert "Two banks" not in str(rec["events"])


@pytest.mark.parametrize(
    "condition", ["operator", "source", "prompt", "workflow", "expired", "unvalidated", "rejected"]
)
def test_lean_misses_on_untrusted_receipts(live, scan, inventory, condition):
    lean = Store(replace(live.settings, compact=True, memory="lean"))
    meter = Meter(inventory)
    first = job(lean, scan, "first")
    assert run_one(lean, first, gateway_factory=meter.gateway) == "review"
    with lean.connection(True) as con:
        if condition == "expired":
            con.execute("UPDATE calls SET ended=ended-86401 WHERE job=?", (first,))
        if condition == "unvalidated":
            con.execute("DELETE FROM events WHERE job=? AND kind='tool_valid'", (first,))
        if condition == "rejected":
            con.execute("UPDATE jobs SET state='rejected' WHERE id=?", (first,))
        if condition == "workflow":
            con.execute(
                "UPDATE jobs SET config=json_set(config,'$.workflow','other') WHERE id=?", (first,)
            )
    if condition == "prompt":
        lean = Store(replace(lean.settings, street_policy="evidence"))
    second = job(
        lean,
        scan + b"x" if condition == "source" else scan,
        "second",
        "bob" if condition == "operator" else "alice",
    )
    assert run_one(lean, second, gateway_factory=meter.gateway) == "review"
    assert len(meter.generated) == 4
    assert not public_job(lean, second)["metrics"]["survey_reused"]


def test_digest_pinned_on_retry_and_no_silent_rebill(live, scan, inventory):
    s = Store(replace(live.settings, compact=True, memory="lean"))
    first = job(s, scan, "a")
    assert run_one(s, first, gateway_factory=Meter(inventory).gateway) == "review"
    j = job(s, scan, "b")
    token = s.claim(j)["lease"]
    with s.connection() as con:
        sig = con.execute(
            "SELECT signature FROM calls WHERE job=? AND step='survey.0'", (first,)
        ).fetchone()[0]
    memo = s.reuse_survey(j, token, sig)
    assert memo["name"] == "remember_map"
    with s.connection(True) as con:
        con.execute("UPDATE calls SET ended=0 WHERE job=?", (first,))
        con.execute("UPDATE jobs SET lease_until=0 WHERE id=?", (j,))
    token = s.claim(j)["lease"]
    assert s.reuse_survey(j, token, sig) == memo
    assert len([e for e in s.events(j) if e["kind"] == "survey_reused"]) == 1
    with pytest.raises(Conflict, match="input changed"):
        s.reuse_survey(j, token, "another")
    with s.connection(True) as con:
        con.execute(
            "UPDATE calls SET result=json_set(result,'$.arguments.landmarks',json('[]')) WHERE job=?",
            (first,),
        )
    with pytest.raises(Conflict, match="receipt mismatch"):
        s.reuse_survey(j, token, sig)
    assert s.amounts(j)["requests"] == 0


def test_drift_is_billed_and_halts_before_trace(live, scan, inventory):
    s = Store(replace(live.settings, compact=True, memory="lean"))
    meter = Meter(inventory)
    meter.input_tokens = 2600
    j = job(s, scan, "drift")
    assert run_one(s, j, gateway_factory=meter.gateway) == "failed"
    rec = public_job(s, j)
    assert rec["requests"] == 1 and rec["metrics"]["count_drift"] == 1
    assert rec["spent_usd"] > 0 and rec["pending_usd"] == 0
    small = job(s, scan, "budget", cap=10000)
    assert run_one(s, small, gateway_factory=meter.gateway) == "failed"
    assert len(meter.generated) == 1 and s.amounts(small)["requests"] == 0


def test_offline_view_meter_never_calls_provider():
    from scripts.measure_views import measure

    single = measure(Image.new("RGB", (300, 200)))
    assert single["views"] == 2 and single["original_twice"] > single["probes_only"]
    assert single["probes_only"] == single["probes_trim"]
    overlap = measure(Image.new("RGB", (2600, 720)))
    assert overlap["views"] == 3 and overlap["after"] == (2600 + 192) * 720
    assert overlap["probes_only"] > overlap["probes_trim"]


def test_a07_discloses_the_boundary_between_receipts_and_offline_estimates():
    from pathlib import Path

    from scripts.grade_reference import V1_SHA256
    from streetops.config import USD
    from streetops.provider import cost

    root = Path(__file__).resolve().parents[1] / "evaluation"
    data = json.loads((root / "reports/sol-a07.json").read_bytes())
    assert data["trial"] == json.loads((root / "trials/sol-a07.json").read_bytes())
    ref, views = data["reference"], data["payload"]
    assert ref["reference_sha256"] == data["trial"]["reference_sha256"] == V1_SHA256
    assert ref["sheets"] == 25 and views["compact"] + views["staged"] == ref["sheets"]
    assert views["views"] == views["compact"] + views["tiles"]
    assert views["native"] <= views["after"] < views["before"]
    assert views["original_twice"] / 2 < views["probes_only"] < views["original_twice"]
    assert views["probes_trim"] < views["probes_only"]
    c = data["camden"]
    m = c["fresh_baseline"]["metrics"]
    assert m["calls"] == len(c["model_usage"]) == 2
    for entry in c["model_usage"]:
        assert cost(entry) == round(entry["spent_usd"] * USD)
    assert m["cost"] == pytest.approx(sum(row["spent_usd"] for row in c["model_usage"]))
    assert m["tokens"] == sum(row["input_tokens"] for row in c["model_usage"])
    assert m["attempted_json_bytes"] == m["generate_bytes"] + m["count_bytes"]
    sizes = c["counterfactual_bytes"]
    assert sizes["base"] == m["attempted_json_bytes"] > sizes["cold"] > sizes["warm"]
    assert sizes["survey_usd"] == c["model_usage"][0]["spent_usd"]
    assert c["paid_reuse_arm"] is None
    for local in c["local_survey_lookup"]:
        assert local["live_requests"] == 0 and not local["trace_executed"]
        assert local["same_trace_signature"] != local["trim"]
    a04 = json.loads((root / "reports/sol-a04.json").read_bytes())["total"]
    loc, notes = data["archived_a04_gt_v1"]["arms"]
    for entry, total in [(loc, a04["blind"]), (notes, a04["memo"])]:
        assert entry["n"] == 3
        assert entry["mean_full_cost_usd"] * 3 == pytest.approx(
            total.get("with_survey_usd", total["usd"])
        )
        assert entry["mean_full_seconds"] * 3 == pytest.approx(
            total.get("with_survey_seconds", total["seconds"])
        )


@pytest.mark.parametrize(
    "condition",
    [
        "accepted",
        "prior_release",
        "missing_rejection",
        "wrong_tool",
        "wrong_digest",
        "not_validated",
    ],
)
def test_repaired_survey_reuses_only_the_verified_second_reply(live, scan, inventory, condition):
    from streetops.store import A07_SURVEY_WORKFLOW

    class OneBadBox(Meter):
        def request(self, req):
            response = super().request(req)
            if req.url.path.endswith("/input_tokens") or len(self.generated) != 1:
                return response
            data = response.json()
            data["output"][0]["arguments"] = json.dumps(
                dict(landmarks=[], regions=[dict(box=[0, 0, 2600, 80], question="Bad crop")])
            )
            return httpx.Response(200, json=data)

    s = Store(replace(live.settings, compact=True, memory="lean"))
    meter = OneBadBox(inventory)
    donor = job(s, scan, "needs-repair")
    assert run_one(s, donor, gateway_factory=meter.gateway) == "review"
    assert len(meter.generated) == 3
    assert "Bad crop" in str(meter.generated[1])
    assert "Two banks" in str(meter.generated[2])
    assert "Bad crop" not in str(meter.generated[2])
    amount = s.amounts(donor)
    assert amount["requests"] == 3 and amount["pending"] == 0
    with s.connection(True) as con:
        if condition == "prior_release":
            con.execute(
                "UPDATE jobs SET config=json_set(config,'$.workflow',?) WHERE id=?",
                (A07_SURVEY_WORKFLOW, donor),
            )
        if condition == "missing_rejection":
            con.execute("DELETE FROM events WHERE kind='tool_rejected' AND job=?", (donor,))
        if condition == "wrong_tool":
            con.execute(
                "UPDATE events SET data=json_set(data,'$.tool','trace_map') WHERE kind='tool_valid' AND job=?",
                (donor,),
            )
        if condition == "wrong_digest":
            con.execute(
                "UPDATE calls SET result=json_set(result,'$.arguments.landmarks',json('[]')) WHERE step='survey.1' AND job=?",
                (donor,),
            )
        if condition == "not_validated":
            con.execute(
                "DELETE FROM events WHERE kind='tool_valid' AND json_extract(data,'$.step')='survey.1' AND job=?",
                (donor,),
            )
    target = job(s, scan, "second")
    status = run_one(s, target, gateway_factory=meter.gateway)
    if condition == "wrong_digest":
        assert status == "failed" and s.amounts(target)["requests"] == 0
    else:
        assert status == "review"
        if condition in ("accepted", "prior_release"):
            assert s.amounts(target)["requests"] == 1
            assert meter.generated[2] == meter.generated[3]
            e = next(e["data"] for e in s.events(target) if e["kind"] == "survey_reused")
            assert e["validated_step"] == "survey.1"
        else:
            assert s.amounts(target)["requests"] == 2
    assert s.amounts(donor) == amount


def test_live_followup_binds_each_pair_to_the_same_survey_and_accounts_for_all_costs():
    from pathlib import Path

    from streetops.masks import digest
    from streetops.store import A07_SURVEY_WORKFLOW

    root = Path(__file__).resolve().parents[1] / "evaluation"
    trial = root / "trials/sol-a07.json"
    key = json.loads(trial.read_bytes())
    data = json.loads((root / "reports/sol-a07-live.json").read_bytes())
    assert data["parent_trial_sha256"] == digest(trial)
    for k in ("reference_sha256", "workflow"):
        assert data[k] == key[k]
    rows, summary = data["rows"], data["summary"]
    assert len(rows) == summary["n"] == len({r["case"] for r in rows})
    versions = {entry["name"]: entry for entry in json.loads((root / "versions.json").read_bytes())}
    assert A07_SURVEY_WORKFLOW == data["workflow"]
    assert data["repaired_lookup_workflow"] == versions["A07.1"]["source_only"]["workflow"]
    assert [z["lookup_revision"] for z in rows] == ["A07", "A07", "A07.1"]
    assert [z["survey_validated_step"] for z in rows] == ["survey.0", "survey.0", "survey.1"]
    for arm, totals in data["unpatched_pairs"].items():
        for metric, value in totals.items():
            assert value == pytest.approx(
                sum(r[arm][metric] for r in rows if r["lookup_revision"] == "A07")
            )
    for row in rows:
        a, b = row["full"], row["reuse_trim"]
        assert row["identical_survey"] and row["identical_header"]
        assert not a["reused"] and b["reused"]
        assert a["calls"] == 2 + a["repairs"] and b["calls"] == 1 + b["repairs"]
        assert a["usd"] == pytest.approx(row["survey_usd"] + a["trace_usd"])
        assert b["usd"] == pytest.approx(b["trace_usd"])
        assert a["tokens_in"] == row["survey_in"] + a["trace_inputs"]
        assert b["tokens_in"] == b["trace_inputs"]
        assert a["tokens_out"] == row["survey_out"] + a["trace_outputs"]
        assert b["tokens_out"] == b["trace_outputs"]
        assert b["count_probes"] == b["source_views"] > 0 and not a["count_probes"]
        assert a["source_views"] == 2 * (b["source_views"] + 1 + a["repairs"])
        for entry in (a, b):
            assert entry["json_bytes"] == entry["count_bytes"] + entry["inference_bytes"]
            assert entry["cached_input"] == 0
            assert entry["count_errors_tokens"] == [0] * entry["calls"]
            expected = entry["tokens_in"] * 2e-6 + entry["tokens_out"] * 1e-5
            assert entry["usd"] == pytest.approx(expected)
            quality = entry["quality"]
            assert quality["miss_rate"] == pytest.approx(quality["missed"] / quality["reviewed"])
            assert quality["extra_rate"] == pytest.approx(quality["extra"] / quality["predicted"])
            assert sum(entry["largest_regions_px"]) == quality["missed"] + quality["extra"]
            precision, recall = 1 - quality["extra_rate"], 1 - quality["miss_rate"]
            assert quality["tolerant_f1"] == pytest.approx(
                2 * precision * recall / (precision + recall)
            )
    for arm, total in summary["total"].items():
        for k, v in total.items():
            if k == "macro":
                for metric, rate in v.items():
                    assert rate == pytest.approx(
                        sum(r[arm]["quality"][metric] for r in rows) / len(rows)
                    )
            elif k == "spots":
                for name, n in v.items():
                    assert n == sum(r[arm]["spots"][name] for r in rows)
            else:
                assert v == pytest.approx(sum(r[arm][k] for r in rows))
    a, b = summary["total"]["full"], summary["total"]["reuse_trim"]
    assert summary["experiment_usd"] == pytest.approx(a["usd"] + b["usd"])
    assert summary["experiment_usd"] <= key["study_cap_usd"]
    assert summary["shared_survey_usd"] == pytest.approx(sum(r["survey_usd"] for r in rows))
    assert summary["normalized_treatment_usd"] == pytest.approx(
        b["usd"] + summary["shared_survey_usd"]
    )
    for k, savings in summary["treatment_reduction_pct"].items():
        assert savings == pytest.approx(100 * (1 - b[k] / a[k]), abs=0.00006)
