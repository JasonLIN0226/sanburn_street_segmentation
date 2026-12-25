from __future__ import annotations

import hashlib
import io
import json
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from streetops.api import create_app
from streetops.artifacts import verify_bundle
from streetops.config import Settings
from streetops.worker import run_one

H = {"X-StreetOps": "1", "Idempotency-Key": "fixed"}


@contextmanager
def web(settings, origin="http://localhost"):
    app = create_app(settings, embedded=False)
    with TestClient(app, base_url=origin) as c:
        yield c, app.state.store


def post(c, scan, envelope, headers=H):
    return c.post(
        "/api/jobs",
        headers=headers,
        files={"scan": ("map.png", scan), "replay": ("plan.json", envelope)},
        data={"name": "Local", "mode": "replay"},
    )


def test_no_unprotected_network(tmp_path):
    with pytest.raises(RuntimeError):
        create_app(Settings(tmp_path, host="0.0.0.0"))
    with web(Settings(tmp_path), "http://unsafe.test") as (c, _):
        assert c.get("/api/jobs").status_code == 400


def test_authentication_and_roles(tmp_path, scan, envelope):
    users = tmp_path / "accounts.json"

    def auth(name):
        return {**H, "Authorization": "Bearer " + name + "abc" * 11}

    users.write_text(
        json.dumps(
            {
                name: dict(
                    role=name, token_sha256=hashlib.sha256((name + "abc" * 11).encode()).hexdigest()
                )
                for name in ["operator", "reviewer", "viewer"]
            }
        )
    )
    with web(Settings(tmp_path, users_file=users, host="0.0.0.0")) as (c, store):
        assert c.get("/api/session").status_code == 401
        assert c.get("/api/pilot").status_code == 401
        data = c.get("/api/pilot", headers=auth("viewer")).json()
        assert len(data["metrics"]) == 45 and data["release"] == "blocked"
        assert data["arms"][0]["name"] == "Archive"
        assert c.get("/metrics", headers=auth("bad")).status_code == 401
        assert c.get("/healthz").status_code == 200
        assert c.get("/api/session", headers=auth("reviewer")).json()["role"] == "reviewer"
        assert post(c, scan, envelope, auth("reviewer")).status_code == 403
        job = post(c, scan, envelope, auth("operator")).json()["id"]
        assert run_one(store) == "review"
        url = "/api/jobs/" + job
        data = c.get(url, headers=auth("viewer")).json()
        assert "lease" not in data and "config" not in data and "idem" not in data
        assert data["candidate"]["size_wh"] == [180, 120]
        approval = {
            "revision": 1,
            "mask_sha256": data["candidate"]["mask_sha256"],
            "action": "approve",
            "note": "Reviewed in test",
            "acknowledged": [a["id"] for a in data["candidate"]["alerts"]],
        }
        assert (
            c.post(url + "/decisions", headers=auth("operator"), json=approval).status_code == 403
        )
        assert c.post(url + "/decisions", headers=auth("viewer"), json=approval).status_code == 403
        assert c.get(url + "/release", headers=auth("reviewer")).status_code == 409
        assert (
            c.post(url + "/decisions", headers=auth("reviewer"), json=approval).json()["state"]
            == "approved"
        )
        data = c.get(url + "/release", headers=auth("viewer"))
        assert data.headers["content-type"] == "application/zip"
        assert verify_bundle(io.BytesIO(data.content))["job"] == job


def test_block_cross_origin_and_live_by_default(tmp_path, scan, envelope):
    with web(Settings(tmp_path)) as (c, s):
        assert post(c, scan, envelope, {}).status_code == 403
        assert post(c, scan, envelope, H | {"sec-fetch-site": "cross-site"}).status_code == 403
        assert post(c, scan, envelope, {"X-StreetOps": "1"}).status_code == 422
        assert (
            c.post(
                "/api/jobs",
                headers=H,
                files={"scan": ("map.png", scan)},
                data={"mode": "initial", "name": "Live", "confirm": "true"},
            ).status_code
            == 409
        )
        assert c.post("/api/demo", headers=H | {"content-length": "9999999999"}).status_code == 413
        assert not s.jobs()
        assert c.get("/api/jobs/invalid").status_code == 404
        assert c.get("/api/jobs?limit=-4").status_code == 422


def test_contract_controls_and_file_allowlist(tmp_path, scan, envelope):
    with web(Settings(tmp_path)) as (c, s):
        resp = post(c, scan, envelope)
        assert resp.status_code == 202
        job = resp.json()["id"]
        url = "/api/jobs/" + job
        assert post(c, scan, envelope).json()["id"] == job
        assert c.get("/api/jobs").json()["jobs"][0]["id"] == job
        assert c.post(url + "/control/cancel", headers=H).json()["state"] == "cancelled"
        assert c.post(url + "/control/retry", headers=H).json()["state"] == "queued"
        run_one(s)
        assert c.get(url + "/revisions/1/files/manifest.json").status_code == 404
        resp = c.get(url + "/revisions/1/files/preview.jpg")
        assert (
            resp.headers["content-type"] == "image/jpeg"
            and "frame-ancestors 'none'" in resp.headers["content-security-policy"]
        )
        r = c.get(url).json()
        assert r["metrics"]["trajectory_pass"] and r["requests"] == 0
        data = {
            "revision": 1,
            "mask_sha256": r["candidate"]["mask_sha256"],
            "reason": "Map edge",
            "strokes": [{"mode": "erase", "radius": 2, "points": [[50, 50]]}],
        }
        assert c.post(url + "/corrections", headers=H, json=data).json() == {"revision": 2}
        assert c.post(url + "/corrections", headers=H, json=data).status_code == 409
        assert (
            c.post(url + "/decisions", headers=H, json={"api_key": "test-private-term"}).status_code
            == 422
        )
        assert 'streetops_jobs{mode="replay",state="review"} 1' in c.get("/metrics").text
        assert c.get("/api/summary").json()["ledger"]["available_usd"] == 50


def test_cli_port_config_and_launcher_agree(monkeypatch):
    from streetops.cli import WEB_PORT, parser

    monkeypatch.delenv("STREETOPS_PORT", raising=False)
    assert parser().parse_args(["serve"]).port == WEB_PORT == 18977
    monkeypatch.setenv("STREETOPS_PORT", "8797")
    assert parser().parse_args(["serve"]).port == 8797
    assert parser().parse_args(["serve", "--port", "18811"]).port == 18811
