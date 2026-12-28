#!/usr/bin/env python3
"""Warn about newly added files larger than 5 MB without failing the build."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIMIT_BYTES = 5 * 1024 * 1024


def _base_ref() -> str:
    return (
        os.environ.get("LARGE_FILE_BASE")
        or os.environ.get("GITHUB_BASE_SHA")
        or "origin/julian-completed"
    )


def _added_files(base: str) -> list[str]:
    result = subprocess.run(
        ["git", "diff", "--diff-filter=A", "--name-only", f"{base}...HEAD"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print("Large-file warning skipped: could not diff against the base revision.")
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def main() -> int:
    base = _base_ref()
    warned = 0
    for relative in _added_files(base):
        path = ROOT / relative
        if not path.is_file():
            continue
        size = path.stat().st_size
        if size <= LIMIT_BYTES:
            continue
        warned += 1
        size_mb = size / (1024 * 1024)
        message = (
            f"{relative} is {size_mb:.1f} MB, which is over the 5 MB review threshold."
        )
        print(f"::warning file={relative}::{message}")
        print(f"WARNING: {message}")

    if warned == 0:
        print("No newly added files exceed 5 MB.")
    else:
        print(
            f"{warned} newly added file(s) exceed 5 MB. This warning does not fail the build."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
