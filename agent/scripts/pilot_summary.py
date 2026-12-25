"""Rebuild the public development scorecard using redacted evidence. No model calls.

Use --snapshot once in the original local workspace to capture job and receipt totals.
All other uses run entirely from the repository's JSON files.
"""

import argparse
import json
from pathlib import Path

from streetops.artifacts import verify
from streetops.config import USD, Settings, default_data, dollars
from streetops.experiments import release_evidence, trial_decision
from streetops.masks import digest
from streetops.metrics import public_job
from streetops.provider import cost
from streetops.store import Store

ROOT = Path(__file__).resolve().parents[1] / "evaluation"
REPORTS = ROOT / "reports"


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def snapshot(store):
    """Freeze only audited metadata. No prompts, request identifiers, or operator notes."""
    with store.connection() as db:
        rows = db.execute(
            "SELECT id,idem FROM jobs WHERE actor='pilot' ORDER BY created"
        ).fetchall()
        demo = db.execute(
            "SELECT id FROM jobs WHERE mode='replay' AND name=? AND ready IS NOT NULL ORDER BY created LIMIT 1",
            ("Camden · 1885 · 16",),
        ).fetchone()
    data = {"ledger_nano_usd": store.ledger(), "jobs": []}
    for item in rows:
        arm = item["idem"]
        job = public_job(store, item["id"])
        meta = store.revision(job["id"], 1) if job["revision"] else None
        if meta:
            verify(store, job["id"], meta)
        data["jobs"].append(
            {
                "id": arm,
                "job": "snapshot-" + arm,
                "workflow": job["workflow"],
                "diagnostics": job["metrics"]["diagnostics"],
                "version_one": meta["manifest"] if meta else None,
                "requests": job["requests"],
                "state": job["state"],
                "api_usd": job["spent_usd"],
                "pending_usd": job["pending_usd"],
                "report_sha256": digest(REPORTS / (arm + ".json")),
                "spec_sha256": digest(ROOT / "trials" / (arm + ".json")),
                "count_endpoint_s": round(
                    sum(
                        x["data"].get("seconds", 0.0)
                        for x in job["events"]
                        if x["kind"] == "counted"
                    ),
                    4,
                )
                if all("seconds" in x["data"] for x in job["events"] if x["kind"] == "counted")
                else None,
            }
        )
    if demo:
        r = public_job(store, demo["id"])
        data["replay"] = {
            "sheet": r["name"],
            "mode": r["mode"],
            "api_usd": r["spent_usd"],
            "requests": r["requests"],
            "source_sha256": r["source"],
            "mask_sha256": store.revision(r["id"], 1)["mask"],
            "to_draft_s": r["metrics"]["to_draft_s"],
            "render_s": r["metrics"]["render_s"],
        }
    return data


def price_check(call):
    if call["status"] == "refused" and call["spent"] == 0:
        return 0
    if call["spent"] is None:
        raise ValueError("Unresolved charge")
    u = call["usage"]
    nanos = cost(
        dict(
            input_tokens=u["input_tokens"],
            output_tokens=u["output_tokens"],
            input_tokens_details={
                "cached_tokens": u["cached_tokens"],
                "cache_write_tokens": u["cache_write_tokens"],
                "cache_write_tokens_details": {"ttl_30m_tokens": u["cache_write_30m_tokens"]},
            },
        )
    )
    if nanos != call["spent"]:
        raise ValueError("Receipt disagrees with tariff")
    return nanos


def verdict(old, new, rules):
    pair = {k: dict(old=old["scores"][k], new=new["scores"][k]) for k in ["iou", "boundary_f1_5"]}
    pair["api_usd"] = dict(old=old["api_usd"], new=new["api_usd"])
    if "metrics" in old:
        pair["paired_machine_s"] = dict(
            old=old["metrics"]["to_draft_s"], new=new["metrics"]["to_draft_s"]
        )
    return trial_decision(pair, rules)


def build(data):
    profile = read(ROOT / "profiles/pilot.json")
    ledger = data["ledger_nano_usd"]
    if (
        ledger["pending"]
        or ledger["budget"] > dollars(profile["budget_usd"])
        or ledger["available"] < 0
    ):
        raise ValueError("Budget breach or unsettled cost")
    if ledger["available"] + ledger["spent"] != ledger["budget"]:
        raise ValueError("Budget identity failed")
    paid, requests = 0, 0
    rows = []
    versions = {}
    comparisons = {}
    jobs = set()
    for item in data["jobs"]:
        name = item["id"]
        path = REPORTS / (name + ".json")
        spec_path = ROOT / "trials" / (name + ".json")
        if digest(path) != item["report_sha256"] or digest(spec_path) != item["spec_sha256"]:
            raise ValueError("Evidence digest mismatch")
        spec = read(spec_path)
        result = read(path)
        new = result["trial"]
        if new["job"] in jobs or name in versions:
            raise ValueError("Trial counted twice")
        jobs.add(new["job"])
        if (
            any(
                item[k] != new[k]
                for k in ("id", "job", "workflow", "api_usd", "pending_usd", "requests")
            )
            or new.get("manifest_sha256") != item["version_one"]
            or len(new["calls"]) != new["requests"]
            or new["workflow"] != spec["workflow"]
            or spec["cap_usd"] < new["api_usd"]
            or new["sheet"] != profile["primary"]
            or new["pending_usd"]
        ):
            raise ValueError("Unmatched trial")
        billed = sum(price_check(c) for c in new["calls"])
        if billed != round(new["api_usd"] * USD):
            raise ValueError("Receipt sum mismatch")
        paid += billed
        requests += new["requests"]
        old = result["baseline"]
        if not versions:
            versions["legacy"] = old
            s = old["scores"]
            rows.append(
                [
                    "NEW_YORK_2 · 旧版",
                    "历史",
                    "历史人工稿",
                    s["iou"],
                    s["boundary_f1_5"],
                    s["fp"],
                    old["requests"],
                    old["api_usd"],
                    old["run_s"],
                    "同图基线",
                    "原执行时长不含准备。按本次标准价重算，未计入新预算。",
                ]
            )
        if old != versions["legacy"]:
            raise ValueError("Inconsistent historical baseline")
        label = name.split("-")[-1].upper()
        s = new["scores"]
        if s:
            for k in ("scan_sha256", "reference_sha256", "policy", "split", "source", "size_wh"):
                if s[k] != old["scores"][k]:
                    raise ValueError("Not a matched pair")
            comparisons[name] = {
                k: verdict(v, new, profile["comparison"])
                for k, v in versions.items()
                if v["scores"]
            }
            ok = comparisons[name]["legacy"]["quality"]
            if ok != result["decision"]["pixel_non_regression"]:
                raise ValueError("Inconsistent decision")
            title = "像素达标" if ok else "像素未达标"
        else:
            comparisons[name] = {}
            title = "无有效首稿"
        note = {
            "ny2-a01": "分批观察再合并。入队至可审稿，未签收。",
            "ny2-a02": "联合读图。费用包含一次参数修复。与 A01 计时范围一致。",
            "ny2-a03": "共享图块前缀，按预注册内缘评分。未完成人工签收。",
        }.get(name, "入队至可审稿，未签收。")
        scores = s or {}
        rows.append(
            [
                f"NEW_YORK_2 · {label}",
                "在线",
                "历史人工稿",
                scores.get("iou"),
                scores.get("boundary_f1_5"),
                scores.get("fp"),
                new["requests"],
                new["api_usd"],
                new["metrics"]["to_draft_s"],
                title,
                note,
            ]
        )
        if "secondary" in new:
            sec = new["secondary"]["scores"]
            rows.append(
                [
                    f"NEW_YORK_2 · {label} 墨线",
                    "同次诊断",
                    "历史人工稿",
                    sec["iou"],
                    sec["boundary_f1_5"],
                    sec["fp"],
                    None,
                    None,
                    None,
                    "备用边界",
                    "共享同一组模型输出。此行不参与主判定，不重复计费。",
                ]
            )
        versions[name] = new
    if not jobs or paid != ledger["spent"] or requests != ledger["requests"]:
        raise ValueError("Snapshot missing a model trial or outstanding requests")
    if r := data.get("replay"):
        if r["api_usd"] or r["requests"]:
            raise ValueError("Unexpected paid replay")
        rows.append(
            [
                "CAMDEN · 1885 · 16",
                "回放",
                "存档几何",
                None,
                None,
                None,
                0,
                0,
                r["to_draft_s"],
                "待人工复核",
                "离线执行，仅测流程和像素重建。无独立人工分数。",
            ]
        )
    return {
        "profile": profile["name"],
        "frozen_development_sheets": 1,
        "inference_runs": len(jobs),
        "requests": requests,
        "estimated_usd": paid / USD,
        "budget_usd": ledger["budget"] / USD,
        "available_usd": ledger["available"] / USD,
        "pending_usd": ledger["pending"] / USD,
        "notes": [
            "No independent human holdout, topology audit or labor study.",
            "Historical time excludes setup. StreetOps pairs use enqueue to draft.",
            "Each version ran once. Do not estimate p95 or repeated reliability from these data.",
            "Rows labelled 同次诊断 share the parent calls and do not count as trials.",
        ],
        "pairs": comparisons,
        "rows": rows,
        "release_evidence": release_evidence(
            [], profile["release_requirements"], min_repeats=1, timing_count=1
        ),
        "release": "blocked",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", action="store_true")
    p.add_argument("--data", type=Path, default=default_data())
    p.add_argument("--out", type=Path, default=REPORTS / "pilot.json")
    args = p.parse_args()
    receipts = REPORTS / "pilot-receipts.json"
    evidence = snapshot(Store(Settings(args.data))) if args.snapshot else read(receipts)
    report = build(evidence)
    if args.snapshot:
        write(receipts, evidence)
    write(args.out, report)
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("inference_runs", "requests", "estimated_usd", "pending_usd", "release")
            }
        )
    )
