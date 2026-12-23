import json
import os
import re

import pytest

from commons.models.message import Message
from commons.models.role import Role

RESPONSE_JSON = re.compile(
    r"={50} RESPONSE ={50}\n(.*)\n={109}",
    re.DOTALL,
)


@pytest.fixture(scope="module")
def vcr_config():
    return {
        "filter_headers": [
            ("authorization", "REDACTED"),
            ("Authorization", "REDACTED"),
            ("x-api-key", "REDACTED"),
            ("X-Api-Key", "REDACTED"),
            ("x-goog-api-key", "REDACTED"),
        ],
        "match_on": ["method", "scheme", "host", "port", "path", "query", "body"],
        "decode_compressed_response": True,
    }


def pytest_addoption(parser):
    parser.addoption(
        "--run-live",
        action="store_true",
        default=False,
        help="Run live LLM tests that spend tokens",
    )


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


def user_message(content: str) -> Message:
    return Message(Role.USER, content)


def word_tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']+", text.lower())


def unique_word_ratio(text: str) -> float:
    words = word_tokens(text)
    if not words:
        return 0.0
    return len(set(words)) / len(words)


def count_term(text: str, term: str) -> int:
    return len(re.findall(re.escape(term.lower()), text.lower()))


def printed_response_json(capsys) -> dict:
    responses = printed_response_jsons(capsys)
    return responses[0]


def printed_response_jsons(capsys) -> list[dict]:
    output = capsys.readouterr().out
    matches = RESPONSE_JSON.findall(output)
    if not matches:
        raise AssertionError("Client did not print a JSON response body")
    return [json.loads(match) for match in matches]
