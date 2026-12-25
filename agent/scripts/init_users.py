"""Create a local user registry. No raw tokens are stored or echoed."""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
from pathlib import Path

from streetops.config import Settings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("accounts", nargs="+", metavar="NAME=ROLE")
    p.add_argument("--out", type=Path, default=Path(".secrets/users.json"))
    a = p.parse_args()
    users = {}
    os.umask(0o077)
    for value in a.accounts:
        name, role = value.split("=", 1)
        if (
            role not in ("operator", "viewer", "reviewer", "admin")
            or name in users
            or not name.strip()
            or len(name) > 96
        ):
            raise ValueError("Invalid account name or role")
        secret = getpass.getpass(
            f"Enter an independent, randomly generated workspace token for {name}: "
        )
        if (
            len(secret) < 32
            or len(secret) > 400
            or not secret.isascii()
            or any(s.isspace() for s in secret)
        ):
            raise ValueError("Expected 32–400 ASCII characters, without spaces")
        if secret != getpass.getpass("Repeat token: "):
            raise ValueError("Values did not match")
        hashed = hashlib.sha256(secret.encode()).hexdigest()
        if any(user["token_sha256"] == hashed for user in users.values()):
            raise ValueError("Each account needs a distinct token")
        users[name] = dict(role=role, token_sha256=hashed)
    a.out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with a.out.open("x") as f:
        json.dump(users, f, indent=2)
    Settings(data=a.out.parent, users_file=a.out).users()
    print(f"Created {len(users)} accounts. Keep the registry private.")


if __name__ == "__main__":
    main()
