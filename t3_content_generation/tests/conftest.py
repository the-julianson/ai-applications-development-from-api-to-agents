import os
import re

import pytest

CASSETTE_DIR = os.path.join(os.path.dirname(__file__), "cassettes")


def _multipart_fields(body, content_type: str) -> list[tuple[str, bytes]]:
    if body is None:
        return []
    if isinstance(body, str):
        body = body.encode("utf-8")
    match = re.search(r"boundary=([^;]+)", content_type or "", re.IGNORECASE)
    if not match:
        return [("raw", body)]
    boundary = match.group(1).strip().strip('"').encode("utf-8")
    fields = []
    for part in body.split(b"--" + boundary):
        if b"Content-Disposition" not in part:
            continue
        header, _, value = part.partition(b"\r\n\r\n")
        name_match = re.search(rb'name="([^"]+)"', header)
        filename_match = re.search(rb'filename="([^"]+)"', header)
        name = name_match.group(1).decode() if name_match else "field"
        filename = filename_match.group(1).decode() if filename_match else ""
        fields.append((f"{name}:{filename}", value.rstrip(b"\r\n-")))
    return fields


def _multipart_matcher(r1, r2):
    content_type = r1.headers.get("Content-Type", "")
    if "multipart/form-data" not in content_type.lower():
        return r1.body == r2.body
    return _multipart_fields(r1.body, content_type) == _multipart_fields(
        r2.body, r2.headers.get("Content-Type", "")
    )


@pytest.fixture(scope="module")
def vcr_config():
    return {
        "filter_headers": [
            ("authorization", "REDACTED"),
            ("Authorization", "REDACTED"),
        ],
        "match_on": ["method", "scheme", "host", "port", "path", "query", "body"],
        "decode_compressed_response": True,
        "before_record_response": _redact_response_headers,
    }


def _redact_response_headers(response):
    headers = response.get("headers", {})
    for key in list(headers):
        if key.lower() in {"authorization", "set-cookie"}:
            headers[key] = ["REDACTED"]
    return response


def pytest_recording_configure(config, vcr):
    vcr.register_matcher("body", _multipart_matcher)


def pytest_addoption(parser):
    # Task 2 registers the same flag when both suites are collected.
    try:
        parser.addoption(
            "--run-live",
            action="store_true",
            default=False,
            help="Run live LLM tests that spend tokens",
        )
    except ValueError:
        pass


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "live: live API tests that spend tokens; skipped unless --run-live or RUN_LIVE_LLM_TESTS=1",
    )


def pytest_collection_modifyitems(config, items):
    run_live = (
        config.getoption("--run-live") or os.environ.get("RUN_LIVE_LLM_TESTS") == "1"
    )
    if run_live:
        return
    skip_live = pytest.mark.skip(
        reason="Live LLM test skipped to avoid token cost. Re-run with --run-live or RUN_LIVE_LLM_TESTS=1."
    )
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)
