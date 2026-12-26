"""Check the ordered workflow snapshots, reading Git objects without running old code."""

import hashlib
import json
import re
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = "f74d710b92440fc638299cd73f0af5768e562015"
EXCLUDED = {"api", "cli", "evaluation", "metrics", "experiments"}
DEPS = {"pillow", "numpy", "opencv-python-headless", "pydantic", "rasterio", "websockets"}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT.parent)


def workflow_payload(commit, blob, spec):
    lock = tomllib.loads(blob("uv.lock").decode())
    deps = {p["name"]: p["version"] for p in lock["package"] if p["name"] in DEPS}
    code = {}
    tree = git("ls-tree", "-r", "--name-only", commit, "--", "agent/streetops").decode()
    for filename in tree.splitlines():
        path = Path(filename.removeprefix("agent/streetops/"))
        if (
            path.match("*.py") and len(path.parts) == 1 and path.stem not in EXCLUDED
        ) or path.match("policy/*.txt"):
            code[str(path)] = hashlib.sha256(blob("streetops/" + str(path))).hexdigest()
    return dict(code=code, deps=deps, model=spec["model"], effort=spec["effort"])


def fingerprint(values):
    return hashlib.sha256(
        json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def verify(snapshot, previous):
    commit = snapshot["commit"]
    trial = snapshot.get("trial")
    if not re.fullmatch("[0-9a-f]{40}", commit) or (
        trial is not None
        and not re.fullmatch(
            r"(?:sol-a0[457]|camden-a03(?:9|10)|ny2-a[0-9]{2}(?:-ws)?|boston-a03(?:2|3|31|4|5|51|6|61|7|71|72|73|8|81))",
            trial,
        )
    ):
        raise ValueError("Invalid snapshot reference")
    git("merge-base", "--is-ancestor", previous, commit)
    if previous == commit:
        raise ValueError("Repeated version")

    def blob(name):
        return git("show", f"{commit}:agent/{name}")

    if trial is None:
        # A source checkpoint need not introduce a new trial.
        checkpoint = snapshot["source_only"]
        if fingerprint(workflow_payload(commit, blob, checkpoint)) != checkpoint["workflow"]:
            raise ValueError("Source-only workflow mismatch")
        if snapshot["name"] == "A07.1":
            # The third pair used a repaired lookup. Reject a comparison if any
            # other runtime file, dependency, policy, model or effort changed.
            study = (ROOT / "evaluation/trials/sol-a07.json").read_bytes()
            live = json.loads((ROOT / "evaluation/reports/sol-a07-live.json").read_bytes())
            prior = json.loads(study)
            before = workflow_payload(
                previous, lambda f: git("show", f"{previous}:agent/{f}"), prior
            )
            after = workflow_payload(commit, blob, checkpoint)
            if (
                live["parent_trial_sha256"] != hashlib.sha256(study).hexdigest()
                or live["reference_sha256"] != prior["reference_sha256"]
                or live["workflow"] != fingerprint(before)
                or live["repaired_lookup_workflow"] != checkpoint["workflow"]
                or before["code"].pop("store.py") == after["code"].pop("store.py")
                or before != after
            ):
                raise ValueError("Incompatible survey receipt migration")
        print(snapshot["name"], commit[:10], "source", "OK")
        return commit

    def evidence(group):
        path = f"evaluation/{group}/{trial}.json"
        raw = blob(path)
        if raw != (ROOT / path).read_bytes():
            raise ValueError(f"Historical evidence changed: {path}")
        return json.loads(raw)

    spec = evidence("trials")
    report = evidence("reports")["trial"]
    # Recompute the actual text sections for each historical route without importing old code.
    if trial == "sol-a07":
        routes = {"survey": ("evidence", "survey"), "trace": ("evidence", "trace_evidence")}
        expected = spec["prompts"]
        if (
            report != spec
            or spec["previous_commit"] != previous
            or any(
                hashlib.sha256(blob(name)).hexdigest() != sha
                for name, sha in spec["audit_sha256"].items()
            )
        ):
            raise ValueError("Efficiency study or grader mismatch")
    elif trial == "sol-a05":
        routes = {name: (name,) for name in ("select", "trace", "review_checks")}
        expected = spec["prompts"]
        if (
            report != spec
            or hashlib.sha256(blob("scripts/learn_review.py")).hexdigest()
            != spec["development"]["fitter_sha256"]
            or hashlib.sha256(blob("scripts/review_interior.py")).hexdigest()
            != spec["evaluator_sha256"]
        ):
            raise ValueError("Rule memory study, fit or evaluator mismatch")
    elif trial == "sol-a04":
        control_path = "evaluation/reports/sol-a04-control.json"
        control = blob(control_path)
        additional = json.loads(control)["trial"]
        if (
            control != (ROOT / control_path).read_bytes()
            or additional["parent"]
            != hashlib.sha256(blob("evaluation/trials/sol-a04.json")).hexdigest()
            or additional["workflow"] != spec["workflow"]
        ):
            raise ValueError("Additional Sol control does not match the frozen experiment")
        routes = {name: (name,) for name in ("survey", "trace")}
        expected = spec["prompts"]
        if (
            report != spec
            or hashlib.sha256(blob("scripts/check_interiors.py")).hexdigest()
            != spec["evaluator_sha256"]
        ):
            raise ValueError("Interior trial or evaluator mismatch")
    elif trial == "camden-a0310":
        routes = {
            "grouped": ("streets", "grouped", "access", "sketch"),
            "compact": ("streets", "compact", "access", "geometry"),
            "concise": ("concise",),
            **{
                name: ("streets", name)
                for name in ("inspect_coverage", "propose_repairs", "check_repairs")
            },
        }
        expected = spec["prompts"]
        if report != spec or len({row["arm"] for row in spec["arms"]}) != len(spec["arms"]):
            raise ValueError("Model comparison protocol mismatch")
    elif trial == "camden-a039":
        stages = ("inspect_coverage", "propose_repairs", "check_repairs")
        routes = {name: ("streets", name) for name in stages}
        expected = spec["prompts"]
        if report != spec or set(expected) != set(stages):
            raise ValueError("Self-review protocol mismatch")
    elif trial in {
        "boston-a033",
        "boston-a0331",
        "boston-a034",
        "boston-a035",
        "boston-a0351",
        "boston-a036",
        "boston-a0361",
        "boston-a037",
        "boston-a0371",
        "boston-a0372",
        "boston-a0373",
        "boston-a038",
        "boston-a0381",
    }:
        routes = {
            "compact": ("streets", "compact", "geometry"),
            "grouped": ("streets", "grouped", "geometry"),
        }
        if trial in {
            "boston-a034",
            "boston-a035",
            "boston-a0351",
            "boston-a036",
            "boston-a0361",
            "boston-a037",
            "boston-a0371",
            "boston-a0372",
            "boston-a0373",
            "boston-a038",
            "boston-a0381",
        }:
            routes = {
                "compact": ("streets", "compact", "access", "geometry"),
                "grouped": ("streets", "grouped", "access", "sketch"),
            }
        fields = {"compact": "small_sheet_prompt_sha256", "grouped": "prompt_sha256"}
        expected = {route: spec[key] for route, key in fields.items()}
        if expected != {route: report[key] for route, key in fields.items()}:
            raise ValueError("Source and planning prompts do not match the replay")
    else:
        audit = json.loads((ROOT / "evaluation/reports/observation-audit.json").read_bytes())
        expected = audit["policy_sha256"][snapshot["name"]]
        if trial == "ny2-a01":
            routes = {"read": ("streets", "read"), "plan": ("streets", "plan")}
        else:
            last = "geometry" if trial == "boston-a032" else "plan"
            routes = {"compact": ("streets", "compact", last)}
    actual = {}
    for route, sections in routes.items():
        prompt = b"\n\n".join(blob(f"streetops/policy/{name}.txt").strip() for name in sections)
        actual[route] = hashlib.sha256(prompt).hexdigest()
    if expected != actual:
        raise ValueError(f"{trial} policy mismatch")
    if trial == "boston-a032" and not (
        actual["compact"] == spec["prompt_sha256"] == report["prompt_sha256"]
    ):
        raise ValueError("Compact prompt mismatch")
    body = workflow_payload(commit, blob, spec)
    result = fingerprint(body)
    if trial == "camden-a0310":
        for arm in spec["arms"]:
            values = dict(body, model=arm["model"], effort=arm["effort"])
            if arm["strategy"] != "standard":
                values["strategy"] = arm["strategy"]
            if fingerprint(values) != arm["workflow"]:
                raise ValueError(f"Model or strategy mismatch in {arm['arm']}")
    if (
        not spec["workflow"] == report["workflow"] == result
        or not spec["id"] == report["id"] == trial
    ):
        raise ValueError(f"{trial} did not reproduce its workflow")
    print(snapshot["name"], commit[:10], result, "OK")
    return commit


if __name__ == "__main__":
    previous = BASE
    versions = json.loads((ROOT / "evaluation/versions.json").read_bytes())
    if not versions or len({row["name"] for row in versions}) != len(versions):
        raise ValueError("Expected a nonempty list of uniquely named versions")
    for row in versions:
        previous = verify(row, previous)
    git("merge-base", "--is-ancestor", previous, "HEAD")
