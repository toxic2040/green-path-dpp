#!/usr/bin/env python3
"""Run the complete source-tree verification and release-quality gates."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMPONENT_TIMEOUT_SECONDS = 300


def components(ruff: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    python = sys.executable
    return (
        (
            "release manifest",
            (
                python,
                "-I",
                "-B",
                str(ROOT / "scripts" / "build_release_manifest.py"),
                "--check",
            ),
        ),
        (
            "unit tests",
            (python, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"),
        ),
        (
            "fixed-cardinality replay",
            (python, "-B", str(ROOT / "verification" / "verify_fixed_cardinality.py")),
        ),
        (
            "bridge replay",
            (python, "-B", str(ROOT / "verification" / "verify_bridge.py")),
        ),
        (
            "BART benchmark replay",
            (python, "-B", str(ROOT / "verification" / "verify_bart_benchmark.py")),
        ),
        (
            "cone replay",
            (python, "-B", str(ROOT / "verification" / "verify_cone.py")),
        ),
        ("lint", (ruff, "check", "--no-cache", ".")),
        ("format", (ruff, "format", "--check", "--no-cache", ".")),
    )


def main() -> int:
    if len(sys.argv) != 1:
        print("verify_all.py accepts no quick or skip mode", file=sys.stderr)
        return 2
    if sys.version_info < (3, 10):
        print("Python 3.10 or newer is required", file=sys.stderr)
        return 2
    ruff = shutil.which("ruff")
    if ruff is None:
        print("ruff is required; install the verification extra", file=sys.stderr)
        return 2

    environment = os.environ.copy()
    environment.update(
        {
            "LC_ALL": "C",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "PYTHONPATH": str(ROOT / "src"),
        }
    )

    checks = components(ruff)
    for label, command in checks:
        print(f"\n=== {label} ===", flush=True)
        print(shlex.join(command), flush=True)
        try:
            completed = subprocess.run(
                command,
                cwd=ROOT,
                env=environment,
                check=False,
                timeout=COMPONENT_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            print(
                f"VERIFY_ALL: {label} exceeded {COMPONENT_TIMEOUT_SECONDS} seconds",
                file=sys.stderr,
            )
            return 1
        except OSError as error:
            print(f"VERIFY_ALL: could not run {label}: {error}", file=sys.stderr)
            return 1
        if completed.returncode != 0:
            print(
                f"VERIFY_ALL: {label} exited {completed.returncode}",
                file=sys.stderr,
            )
            return 1

    print(f"\nVERIFY_ALL: PASS ({len(checks)} components)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
