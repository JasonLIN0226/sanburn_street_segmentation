from __future__ import annotations

import hashlib
from io import BytesIO

import pytest
from PIL import Image, ImageDraw

from streetops.artifacts import submit
from streetops.config import Settings
from streetops.masks import json_bytes
from streetops.store import Store


@pytest.fixture
def store(tmp_path):
    return Store(Settings(tmp_path / "workspace"))


@pytest.fixture
def live(tmp_path, monkeypatch):
    # Even a developer with real credentials can run these tests without a network call.
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-credential")
    return Store(Settings(tmp_path / "live", live=True, compact=False))


@pytest.fixture(autouse=True)
def no_external_calls(monkeypatch):
    import socket

    original = socket.socket.connect

    def local_only(sock, address):
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1", "localhost"):
            raise AssertionError("External network disabled in tests")
        return original(sock, address)

    monkeypatch.setattr(socket.socket, "connect", local_only)


@pytest.fixture
def scan():
    img = Image.new("RGB", (180, 120), "white")
    d = ImageDraw.Draw(img)
    d.line((0, 40, 179, 40), fill="black", width=1)
    d.line((0, 80, 179, 80), fill="black", width=1)
    buf = BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def inventory():
    return dict(
        tiles={
            "x0_y0": dict(
                roads=["oak"], observation="A street", nonroad="No others.", edge="Two open ends."
            )
        },
        roads=[
            dict(
                id="oak",
                name="Oak St.",
                polygon=[[0, 40], [179, 40], [179, 80], [0, 80]],
                radius=3,
                fixed_edges=[1, 3],
                evidence="Parallel banks",
                continuation="east / west",
                obstacles=[],
                exits=[
                    dict(
                        id="w", evidence="Open to west", side="west", endpoints=[[0, 40], [0, 80]]
                    ),
                    dict(
                        id="e", evidence="Open east", side="east", endpoints=[[179, 40], [179, 80]]
                    ),
                ],
            )
        ],
        exclusions=[],
        unresolved=[dict(id="weak", evidence="Inspect western edge", box=[0, 40, 14, 81])],
    )


@pytest.fixture
def envelope(scan, inventory):
    return json_bytes({"source_sha256": hashlib.sha256(scan).hexdigest(), "inventory": inventory})


@pytest.fixture
def queued(store, scan, envelope):
    return submit(
        store, BytesIO(scan), "synthetic", "replay", "tester", "example-1", replay=envelope
    )


def as_sketch(inventory):
    roads = []
    for item in inventory["roads"]:
        r = dict(item)
        fixed = r.pop("fixed_edges")
        r["polygon"] = [dict(fixed_from=v) if i in fixed else v for i, v in enumerate(r["polygon"])]
        roads.append(r)
    return dict(roads=roads, aliases=[], exclusions=[], dismissed=[], unresolved=[])


class SyntheticPlanner:
    def __init__(self, inventory):
        self.inv = inventory

    def __call__(self, *args):
        return self

    def call(self, step, *args, **kwargs):
        if step == "survey.0":
            return dict(name="remember_map", arguments=dict(landmarks=[], regions=[]))
        assert step == "sheet.0.0"
        return dict(name="trace_map", arguments=as_sketch(self.inv))

    def close(self):
        pass


def prepare_alternative(store, scan, inventory):
    from streetops.worker import run_one

    job = submit(store, BytesIO(scan), "Test boundary", "initial", "test", "alt", confirm=True)
    assert run_one(store, job, gateway_factory=SyntheticPlanner(inventory)) == "review"
    assert store.revision(job)["meta"]["has_ink_center"]
    return job


@pytest.fixture
def make_alternative():
    return prepare_alternative
