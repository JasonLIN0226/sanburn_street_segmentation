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
# Standard short and long context tariffs have the same ratio in all five token buckets.
MODEL_MULTIPLIERS = {MODEL: 1, "gpt-6.3-astra": 4}
EFFORTS = ("low", "medium", "high", "xhigh", "max")
STRATEGIES = ("standard", "joint", "concise", "preview")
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


def validate_profile(model, effort, strategy="standard"):
    if model not in MODEL_MULTIPLIERS or effort not in EFFORTS or strategy not in STRATEGIES:
        raise ValueError("Unsupported model, reasoning effort or initial strategy")


def workflow_version(*, model=MODEL, effort=EFFORT, strategy="standard"):
    from importlib.metadata import version

    validate_profile(model, effort, strategy)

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
            "model": model,
            "effort": effort,
            **({"strategy": strategy} if strategy != "standard" else {}),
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

    def __post_init__(self):
        if self.transport not in ("http", "websocket"):
            raise ValueError("STREETOPS_TRANSPORT must be http or websocket")

    @classmethod
    def load(cls, **changes):
        def path(k):
            return Path(os.environ[k]).expanduser().resolve() if os.getenv(k) else None

        values = dict(
            data=path("STREETOPS_DATA") or default_data(),
            live=os.getenv("STREETOPS_LIVE") == "1",
            compact=os.getenv("STREETOPS_COMPACT", "1") == "1",
            transport=os.getenv("STREETOPS_TRANSPORT", "http"),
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
