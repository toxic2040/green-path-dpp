#!/usr/bin/env python3
"""Build or check the repository's deterministic release manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "RELEASE_MANIFEST.json"

EXCLUDED_DIR_NAMES = {
    ".git",
    ".mypy_cache",
    ".nox",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".worktrees",
    ".eggs",
    "__pycache__",
    "build",
    "dist",
    "htmlcov",
    "venv",
}
EXCLUDED_FILE_NAMES = {
    ".coverage",
    ".DS_Store",
    ".git",
    "RELEASE_MANIFEST.json",
    "Thumbs.db",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}


def _excluded(relative: Path) -> bool:
    if relative.name in EXCLUDED_FILE_NAMES or relative.suffix in EXCLUDED_SUFFIXES:
        return True
    return any(
        part in EXCLUDED_DIR_NAMES or part.startswith(".venv") or part.endswith(".egg-info")
        for part in relative.parts[:-1]
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def release_files(root: Path = ROOT) -> list[Path]:
    files: list[Path] = []
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if _excluded(relative):
            continue
        if path.is_symlink():
            raise ValueError(f"release tree contains a symbolic link: {relative.as_posix()}")
        if path.is_file():
            files.append(path)
    return sorted(files, key=lambda path: path.relative_to(root).as_posix())


def manifest_bytes(root: Path = ROOT) -> bytes:
    records = []
    for path in release_files(root):
        records.append(
            {
                "path": path.relative_to(root).as_posix(),
                "sha256": _sha256(path),
                "size": path.stat().st_size,
            }
        )
    payload = {
        "format": "green-path-dpp-release-manifest-v1",
        "files": records,
    }
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_manifest(content: bytes, destination: Path = MANIFEST) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.chmod(0o644)
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare RELEASE_MANIFEST.json with the current release tree",
    )
    args = parser.parse_args()

    expected = manifest_bytes()
    if args.check:
        if not MANIFEST.exists():
            raise SystemExit("RELEASE_MANIFEST.json is missing")
        if MANIFEST.read_bytes() != expected:
            raise SystemExit("RELEASE_MANIFEST.json does not match the release tree")
        print(f"release manifest matches {len(release_files())} files")
        return

    write_manifest(expected)
    print(f"wrote RELEASE_MANIFEST.json for {len(release_files())} files")


if __name__ == "__main__":
    main()
