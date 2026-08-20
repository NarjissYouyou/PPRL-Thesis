"""Configuration and identifier helpers for the PPRL prototype.

Secrets are loaded from process environment variables or an untracked local
``.env`` file.  This module deliberately never logs secret values.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path


PLACEHOLDER_MARKERS = ("replace-", "change-me", "example", "placeholder")


def load_env_file(path: Path) -> None:
    """Load simple KEY=VALUE entries without overriding the environment."""
    if not path.exists():
        return

    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"Invalid environment entry at {path}:{line_number}")
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not key:
            raise ValueError(f"Empty environment key at {path}:{line_number}")
        os.environ.setdefault(key, value)


def require_secret(name: str, *, minimum_length: int = 32) -> str:
    """Return a non-placeholder secret or raise a configuration error."""
    value = os.environ.get(name, "")
    lowered = value.lower()
    if not value:
        raise RuntimeError(
            f"Missing {name}. Run generate_local_secrets.py or set it in the environment."
        )
    if len(value.encode("utf-8")) < minimum_length:
        raise RuntimeError(f"{name} must contain at least {minimum_length} UTF-8 bytes.")
    if any(marker in lowered for marker in PLACEHOLDER_MARKERS):
        raise RuntimeError(f"{name} still contains an example placeholder value.")
    return value


def secret_fingerprint(secret: str) -> str:
    """Return a non-secret identifier suitable for a run manifest."""
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()[:16]


def pseudonymize_record_id(source: str, internal_id: object, output_key: str) -> str:
    """Create a source-scoped opaque identifier for private candidate output."""
    message = f"pprl-output-v1\x1f{source}\x1f{internal_id}".encode("utf-8")
    digest = hmac.new(output_key.encode("utf-8"), message, hashlib.sha256).hexdigest()
    return digest[:24]
