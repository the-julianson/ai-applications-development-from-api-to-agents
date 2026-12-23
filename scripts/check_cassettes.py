#!/usr/bin/env python3
"""Fail if committed cassettes contain unredacted auth headers or live API keys.

The checker prints file paths and reason codes only. It never prints header
values, matched strings, or environment secrets.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASSETTE_GLOBS = (
    "**/tests/cassettes/**/*.yaml",
    "**/tests/cassettes/**/*.yml",
)
PLACEHOLDER_KEYS = {
    "",
    "cassette-replay",
    "cassette-replay-placeholder",
}
LIVE_KEY_PATTERNS = (
    re.compile(
        r"(?<![A-Za-z0-9_\-])sk-(?:ant-|proj-|svcacct-)?[A-Za-z0-9_\-]{20,200}(?![A-Za-z0-9_\-])"
    ),
    re.compile(r"(?<![A-Za-z0-9_\-])AIza[0-9A-Za-z_\-]{20,80}(?![A-Za-z0-9_\-])"),
)
HEADER_LINE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<name>Authorization|authorization|X-Api-Key|x-api-key|"
    r"X-Goog-Api-Key|x-goog-api-key)\s*:\s*(?P<inline>.*)$"
)
LIST_ITEM = re.compile(r"^[ \t]*-[ \t]+(?P<value>.*)$")


def _cassette_paths() -> list[Path]:
    paths: list[Path] = []
    for pattern in CASSETTE_GLOBS:
        paths.extend(ROOT.glob(pattern))
    return sorted({path for path in paths if path.is_file()})


def _strip_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        return value[1:-1]
    return value


def _header_values(lines: list[str], start: int, inline: str) -> list[str]:
    inline = inline.strip()
    if inline and inline not in {"|", ">"}:
        return [_strip_quotes(inline)]

    values: list[str] = []
    index = start + 1
    while index < len(lines):
        line = lines[index]
        if not line.strip():
            index += 1
            continue
        item = LIST_ITEM.match(line)
        if item:
            values.append(_strip_quotes(item.group("value")))
            index += 1
            continue
        break
    return values


def _auth_header_issues(text: str) -> list[str]:
    issues: list[str] = []
    lines = text.splitlines()
    for index, line in enumerate(lines):
        match = HEADER_LINE.match(line)
        if not match:
            continue
        values = _header_values(lines, index, match.group("inline"))
        if not values or any(value != "REDACTED" for value in values):
            issues.append("unredacted_auth_header")
            break
    return issues


def _live_key_issues(text: str) -> list[str]:
    for pattern in LIVE_KEY_PATTERNS:
        if pattern.search(text):
            return ["live_key_pattern"]
    return []


def _env_key_issues(text: str) -> list[str]:
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        value = os.environ.get(name, "")
        if value in PLACEHOLDER_KEYS or len(value) < 16:
            continue
        if value in text:
            return ["env_key_value"]
    return []


def main() -> int:
    failures: list[tuple[str, str]] = []
    cassette_paths = _cassette_paths()
    if not cassette_paths:
        print("No cassette files found under tests/cassettes.", file=sys.stderr)
        return 1

    for path in cassette_paths:
        text = path.read_text(encoding="utf-8", errors="replace")
        relative = path.relative_to(ROOT).as_posix()
        for reason in (
            _auth_header_issues(text) + _live_key_issues(text) + _env_key_issues(text)
        ):
            failures.append((relative, reason))

    if failures:
        print("Cassette secret check failed:")
        for relative, reason in failures:
            print(f"  {relative}: {reason}")
        return 1

    print(f"Cassette secret check passed for {len(cassette_paths)} files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
