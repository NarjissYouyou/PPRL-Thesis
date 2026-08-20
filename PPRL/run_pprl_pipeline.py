#!/usr/bin/env python3
"""Run the trusted-CSP linkage and, optionally, auxiliary Mainzelliste stacks.

Mainzelliste is not an input to the current cross-source linkage algorithm.  The
``--with-mainzelliste`` option starts and populates the two identity-management
demonstrators, but the linkage still reads the source CSV files directly.  This
separation is intentional and is reported explicitly to avoid claiming an
integration that the prototype does not implement.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

from pprl_config import load_env_file, require_secret


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = SCRIPT_DIR / "artifacts" / "private" / "keyed_bloom_candidates.csv"

STACKS = {
    "iCARE": {
        "compose_dir": SCRIPT_DIR / "iCARE" / "mainzelliste",
        "port": 8081,
        "db_secret": "ICARE_DB_PASSWORD",
        "api_secret": "ICARE_MAINZELLISTE_API_KEY",
        "importer": SCRIPT_DIR / "iCARE" / "mainzelliste" / "data" / "importer.py",
        "template": SCRIPT_DIR / "iCARE" / "mainzelliste" / "data" / "config" / "mainzelliste.conf",
    },
    "MINDD": {
        "compose_dir": SCRIPT_DIR / "MINDD" / "mainzelliste",
        "port": 8082,
        "db_secret": "MINDD_DB_PASSWORD",
        "api_secret": "MINDD_MAINZELLISTE_API_KEY",
        "importer": SCRIPT_DIR / "MINDD" / "mainzelliste" / "data" / "importer.py",
        "template": SCRIPT_DIR / "MINDD" / "mainzelliste" / "data" / "config" / "mainzelliste.conf",
    },
}


def run(command: list[str], *, cwd: Path | None = None) -> None:
    """Run a command without embedding credentials in its arguments."""
    print(f"  $ {' '.join(command)}")
    subprocess.run(command, cwd=cwd, env=os.environ.copy(), check=True)


def prepare_runtime_configs() -> None:
    """Inject database passwords into ignored runtime configuration files."""
    for name, config in STACKS.items():
        password = require_secret(config["db_secret"])
        api_key = require_secret(config["api_secret"], minimum_length=16)
        template_text = config["template"].read_text(encoding="utf-8")
        if template_text.count("__DB_PASSWORD__") != 1:
            raise RuntimeError(f"{name} template must contain exactly one __DB_PASSWORD__ marker")
        if template_text.count("__API_KEY__") != 1:
            raise RuntimeError(f"{name} template must contain exactly one __API_KEY__ marker")
        runtime_dir = config["compose_dir"] / ".runtime"
        runtime_dir.mkdir(parents=True, exist_ok=True)
        runtime_path = runtime_dir / "mainzelliste.conf"
        runtime_path.write_text(
            template_text.replace("__DB_PASSWORD__", password).replace("__API_KEY__", api_key),
            encoding="utf-8",
        )


def start_mainzelliste() -> None:
    prepare_runtime_configs()
    for name, config in STACKS.items():
        print(f"Starting auxiliary {name} Mainzelliste demonstrator ...")
        run(["docker", "compose", "up", "-d"], cwd=config["compose_dir"])

    for name, config in STACKS.items():
        url = f"http://localhost:{config['port']}"
        for _ in range(60):
            try:
                response = requests.get(url, timeout=3)
                if response.status_code < 500:
                    print(f"  {name} demonstrator ready on port {config['port']}")
                    break
            except requests.ConnectionError:
                pass
            time.sleep(2)
        else:
            raise RuntimeError(f"{name} Mainzelliste did not become ready within 120 seconds")


def import_mainzelliste_data() -> None:
    for name, config in STACKS.items():
        print(f"Importing {name} records into the auxiliary demonstrator ...")
        run([sys.executable, str(config["importer"])], cwd=config["importer"].parent)


def run_linkage(threshold: float, output: str, env_file: str) -> None:
    run(
        [
            sys.executable,
            str(SCRIPT_DIR / "pprl_mpc.py"),
            "--threshold",
            str(threshold),
            "--output",
            output,
            "--env-file",
            env_file,
        ],
        cwd=SCRIPT_DIR,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Trusted-CSP keyed Bloom-filter linkage pipeline")
    parser.add_argument("--with-mainzelliste", action="store_true", help="Start the disconnected auxiliary Mainzelliste demonstrators")
    parser.add_argument("--skip-import", action="store_true", help="Do not repopulate auxiliary Mainzelliste instances")
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--env-file", default=str(SCRIPT_DIR / ".env"))
    args = parser.parse_args()

    load_env_file(Path(args.env_file))
    require_secret("PPRL_CLK_SECRET")
    require_secret("PPRL_OUTPUT_KEY")

    if args.with_mainzelliste:
        print("NOTE: Mainzelliste is an auxiliary demonstration and does not feed the linkage.")
        require_secret("ICARE_MAINZELLISTE_API_KEY", minimum_length=16)
        require_secret("MINDD_MAINZELLISTE_API_KEY", minimum_length=16)
        require_secret("MAINZELLISTE_ADMIN_PASSWORD", minimum_length=16)
        start_mainzelliste()
        if not args.skip_import:
            import_mainzelliste_data()
    else:
        print("Skipping auxiliary Mainzelliste demonstrators (use --with-mainzelliste to run them).")

    run_linkage(args.threshold, args.output, args.env_file)


if __name__ == "__main__":
    main()
