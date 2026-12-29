"""Deployment settings. Credentials never enter job payloads or workflow fingerprints."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from .masks import digest, fingerprint

ROOT = Path(__file__).resolve().parent
MODEL = "gpt-6.2-sol"
EFFORT = "medium"
LEAN_MODES = ("lean", "evidence", "facts", "atlas", "concise")
NETWORK_GUARDS = ("network", "pockets", "tangents", "arbiter", "reconstruct")
DISCOVERY_GUARDS = ("corridors", "pockets", "footprints", "tangents", "arbiter", "reconstruct")
REVIEW_GUARDS = ("adjudicate", "local_review", "bank_review")
POLYGON_GUARDS = ("stencil", *REVIEW_GUARDS)
MATERIAL_GUARDS = ("material", "trace_integrity", "bank_alignment")
GUARDS = (
    "off",
    "geometry",
    "focused",
    "frontage",
    "passages",
    "revisit",
    "network",
    "hybrid",
    *POLYGON_GUARDS,
    *DISCOVERY_GUARDS,
    *MATERIAL_GUARDS,
)
BOUNDED_MODES = (
    "bounded_geometry",
    "strip_geometry",
    "region_geometry",
    "corridor_geometry",
    "local_corridors",
    "barrier_corridors",
    "confirmed_corridors",
)
BANK_MODES = ("bank_geometry", *BOUNDED_MODES)
TAGGED_MODES = ("anchored_geometry", "efficient_geometry", *BANK_MODES)
GEOMETRY_MODES = ("geometry", "ranked_geometry", "network_index", *TAGGED_MODES)
MEMORY_MODES = ("sheet", *GEOMETRY_MODES, *LEAN_MODES, "off", "rules", "review")
STREET_POLICIES = ("solid", "evidence")
USD = 1_000_000_000  # integer nanodollars, including sub-cent cache reads
MAX_UPLOAD = 192 * 1024 * 1024
MAX_INVENTORY = 2 * 1024 * 1024
MAX_CALLS = 32


def dollars(value):
    amount = Decimal(str(value))
    if not amount.is_finite() or not Decimal(0) < amount <= Decimal("100000"):
        raise ValueError("Budget must be positive and at most 100,000 USD")
    result = int(amount * USD)
    if result <= 0:
        raise ValueError("Invalid budget precision")
    return result


def workflow_version():
    from importlib.metadata import version

    files = [
        p
        for p in ROOT.glob("*.py")
        if p.stem not in {"api", "cli", "evaluation", "metrics", "experiments"}
    ]
    files.extend(ROOT.glob("policy/*.txt"))
    return fingerprint(
        {
            "code": {str(p.relative_to(ROOT)): digest(p) for p in files},
            "deps": {
                k: version(k)
                for k in (
                    "pillow",
                    "numpy",
                    "opencv-python-headless",
                    "pydantic",
                    "rasterio",
                    "websockets",
                )
            },
            "model": MODEL,
            "effort": EFFORT,
        }
    )


def default_data():
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/Sanborn StreetOps"
    return Path(os.getenv("XDG_DATA_HOME", Path.home() / ".local/share")) / "sanborn-streetops"


@dataclass(frozen=True)
class Settings:
    data: Path
    live: bool = False
    budget: int = 50 * USD
    job_cap: int = 3 * USD
    lease_seconds: int = 90
    users_file: Path | None = None
    api_key_file: Path | None = field(default=None, repr=False)
    host: str = "127.0.0.1"
    port: int = 8797
    otlp: bool = False
    compact: bool = True
    surface: bool = True
    transport: str = "http"
    memory: str = "sheet"
    street_policy: str = "solid"
    trim_overlap: bool = False
    guard: str = "off"
    live_slots: int = 2
    lane_limit: int = 256
    attempt_seconds: int = 7200
    source_first: bool = False
    survey_geometry: bool = False

    def __post_init__(self):
        if type(self.live_slots) is not int or not 1 <= self.live_slots <= 64:
            raise ValueError("STREETOPS_LIVE_SLOTS must be between 1 and 64")
        if type(self.lane_limit) is not int or not 1 <= self.lane_limit <= 100000:
            raise ValueError("STREETOPS_LANE_LIMIT must be between 1 and 100000")
        if type(self.attempt_seconds) is not int or self.attempt_seconds < self.lease_seconds:
            raise ValueError("STREETOPS_ATTEMPT_SECONDS must allow at least one lease")
        if self.guard not in GUARDS:
            raise ValueError("STREETOPS_GUARD must be one of " + ", ".join(GUARDS))
        if self.guard != "off" and self.street_policy != "evidence":
            raise ValueError("STREETOPS_GUARD requires the evidence street policy")
        if self.memory in ("atlas", "concise") and self.street_policy != "evidence":
            raise ValueError(f"{self.memory} requires the evidence street policy")
        if self.memory in GEOMETRY_MODES and self.guard != "bank_alignment":
            raise ValueError("Geometry memory requires STREETOPS_GUARD=bank_alignment")
        if self.memory in TAGGED_MODES and (self.trim_overlap or not self.compact):
            if self.memory in BANK_MODES:
                raise ValueError("Bank geometry needs complete, untrimmed compact reads")
            if self.memory == "anchored_geometry":
                raise ValueError("Anchored geometry requires compact mode with untrimmed windows")
            raise ValueError("Efficient geometry manages overlap in compact mode")
        if self.memory not in MEMORY_MODES:
            raise ValueError("STREETOPS_MEMORY must be one of " + ", ".join(MEMORY_MODES))
        if self.street_policy not in STREET_POLICIES:
            raise ValueError("STREETOPS_STREET_POLICY must be solid or evidence")
        if self.transport not in ("http", "websocket"):
            raise ValueError("STREETOPS_TRANSPORT must be http or websocket")

    @classmethod
    def load(cls, **changes):
        def path(k):
            return Path(os.environ[k]).expanduser().resolve() if os.getenv(k) else None

        values = dict(
            data=path("STREETOPS_DATA") or default_data(),
            live=os.getenv("STREETOPS_LIVE") == "1",
            source_first=os.getenv("STREETOPS_SOURCE_FIRST") == "1",
            survey_geometry=os.getenv("STREETOPS_SURVEY_GEOMETRY") == "1",
            lane_limit=int(os.getenv("STREETOPS_LANE_LIMIT", "256")),
            attempt_seconds=int(os.getenv("STREETOPS_ATTEMPT_SECONDS", "7200")),
            live_slots=int(os.getenv("STREETOPS_LIVE_SLOTS", "2")),
            compact=os.getenv("STREETOPS_COMPACT", "1") == "1",
            transport=os.getenv("STREETOPS_TRANSPORT", "http"),
            guard=os.getenv("STREETOPS_GUARD", "off"),
            memory=os.getenv("STREETOPS_MEMORY", "sheet"),
            street_policy=os.getenv("STREETOPS_STREET_POLICY", "solid"),
            trim_overlap=os.getenv("STREETOPS_TRIM_OVERLAP", "0") == "1",
            surface=os.getenv("STREETOPS_SURFACE", "1") == "1",
            budget=dollars(os.getenv("STREETOPS_BUDGET_USD", "50")),
            job_cap=dollars(os.getenv("STREETOPS_JOB_CAP_USD", "3")),
            users_file=path("STREETOPS_USERS_FILE"),
            api_key_file=path("STREETOPS_KEY_FILE"),
            host=os.getenv("STREETOPS_HOST", "127.0.0.1"),
            port=int(os.getenv("STREETOPS_PORT", "8797")),
            otlp=os.getenv("STREETOPS_OTLP") == "1",
        )
        return cls(**(values | changes))

    def credentials(self):
        if not self.live:
            raise RuntimeError("Live inference disabled")
        if self.api_key_file:
            key = self.api_key_file.read_text().strip()
        else:
            key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key or not key.isascii() or any(c.isspace() for c in key):
            raise RuntimeError("Missing or invalid worker credential")
        return key

    def users(self):
        if not self.users_file:
            if self.host not in ("127.0.0.1", "localhost", "::1"):
                raise RuntimeError("Network binding requires STREETOPS_USERS_FILE")
            return {}
        accounts = json.loads(self.users_file.read_bytes())
        if not isinstance(accounts, dict) or not accounts:
            raise RuntimeError("Expected at least one named user")
        hashes = set()
        for name, user in accounts.items():
            token = user.get("token_sha256", "")
            if (
                not name.strip()
                or len(name) > 96
                or user.get("role") not in ("operator", "reviewer", "viewer", "admin")
                or len(token) != 64
                or token in hashes
                or any(ch not in "0123456789abcdef" for ch in token)
            ):
                raise RuntimeError("Invalid user, role or duplicate token hash")
            hashes.add(token)
        return accounts
