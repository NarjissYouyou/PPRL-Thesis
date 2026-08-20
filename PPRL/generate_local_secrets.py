#!/usr/bin/env python3
"""Create an untracked local .env file without printing any generated secret."""

from __future__ import annotations

import argparse
import secrets
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ENV_PATH = ROOT / ".env"


def random_value() -> str:
    return secrets.token_urlsafe(48)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate local PPRL development secrets")
    parser.add_argument("--force", action="store_true", help="Replace an existing .env file")
    args = parser.parse_args()

    if ENV_PATH.exists() and not args.force:
        raise SystemExit(".env already exists; refusing to overwrite it (use --force intentionally).")

    values = {
        "PPRL_CLK_SECRET": random_value(),
        "PPRL_OUTPUT_KEY": random_value(),
        "ICARE_MAINZELLISTE_API_KEY": random_value(),
        "MINDD_MAINZELLISTE_API_KEY": random_value(),
        "ICARE_DB_PASSWORD": random_value(),
        "MINDD_DB_PASSWORD": random_value(),
        "MAINZELLISTE_ADMIN_PASSWORD": random_value(),
    }
    lines = [
        "# Generated local development secrets. Never commit this file.",
        *(f"{key}={value}" for key, value in values.items()),
        "# Immutable manifests inspected on 2026-07-15; re-review before deployment.",
        "MAINZELLISTE_IMAGE=medicalinformatics/mainzelliste@sha256:f8549be0f712497e27ea9bd0570cc1c282f7050bbc3e3715a4419aacc6b6a63c",
        "POSTGRES_IMAGE=postgres@sha256:c29ef248e25f5282af03e4b2b61ab7fb076d83d6c8625e75eca1c4b7a8c731a4",
        "",
    ]
    ENV_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("Created untracked .env with local secrets; values were not displayed.")


if __name__ == "__main__":
    main()
