import json
from pathlib import Path

import pytest

from commons.constants import GEMINI_FLASH_MODEL
from t2_llms_output_tuning._clients.gemini_client import GeminiAIClient
from t2_llms_output_tuning.tests.conftest import printed_response_json, user_message

GEMINI_CASSETTE_DIR = Path(__file__).parent / "cassettes" / "test_gemini"
pytestmark = pytest.mark.skipif(
    not any(GEMINI_CASSETTE_DIR.glob("*.yaml")),
    reason=(
        "Gemini cassettes are not recorded yet. "
        "Record them with --record-mode=once after GEMINI_API_KEY is set and quota is available."
    ),
)

COFFEE_SHOP_PROMPT = "Give me a name for a coffee shop"
PAPERCLIP_PROMPT = "List 5 alternative uses for a paperclip"
ROBOT_PROMPT = "Write a one-sentence story about a robot"
QUANTUM_PROMPT = "Explain quantum computing"
LANGUAGES_PROMPT = "List 3 programming languages with their year of creation"
STRAWBERRY_PROMPT = "How many r's are in the word strawberry?"
LANGUAGES_RESPONSE_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "year": {"type": "integer"},
        },
    },
}


@pytest.fixture
def gemini_client():
    return GeminiAIClient(GEMINI_FLASH_MODEL)


def _respond(client, prompt, capsys, generation_config):
    message = client.response(
        messages=[user_message(prompt)],
        print_request=False,
        print_only_content=False,
        generationConfig=generation_config,
    )
    return message, printed_response_json(capsys)


def _candidate(data: dict) -> dict:
    return data["candidates"][0]


def _part_text(data: dict) -> str:
    parts = _candidate(data).get("content", {}).get("parts") or []
    return "".join(part.get("text", "") for part in parts)


@pytest.mark.vcr
@pytest.mark.parametrize("temperature", [0.0, 2.0], ids=["0", "2"])
def test_temperature_is_accepted(gemini_client, capsys, temperature):
    message, data = _respond(
        gemini_client,
        COFFEE_SHOP_PROMPT,
        capsys,
        {"temperature": temperature},
    )

    content = _part_text(data)
    assert content
    assert message.content == content
    assert _candidate(data)["finishReason"] == "STOP"


@pytest.mark.vcr
@pytest.mark.parametrize("top_p", [0.1, 0.95], ids=["0.1", "0.95"])
def test_top_p_is_accepted(gemini_client, capsys, top_p):
    message, data = _respond(
        gemini_client,
        PAPERCLIP_PROMPT,
        capsys,
        {"topP": top_p},
    )

    content = _part_text(data)
    assert content
    assert message.content == content
    assert _candidate(data)["finishReason"] == "STOP"


@pytest.mark.vcr
@pytest.mark.parametrize("top_k", [1, 64], ids=["1", "64"])
def test_top_k_is_accepted(gemini_client, capsys, top_k):
    message, data = _respond(
        gemini_client,
        ROBOT_PROMPT,
        capsys,
        {"topK": top_k},
    )

    content = _part_text(data)
    assert content
    assert message.content == content
    assert _candidate(data)["finishReason"] == "STOP"


@pytest.mark.vcr
def test_max_output_tokens_50_can_spend_budget_on_thoughts(gemini_client, capsys):
    message, data = _respond(
        gemini_client,
        QUANTUM_PROMPT,
        capsys,
        {"maxOutputTokens": 50},
    )

    candidate = _candidate(data)
    usage = data["usageMetadata"]
    assert candidate["finishReason"] == "MAX_TOKENS"
    assert usage["thoughtsTokenCount"] > 0
    assert message.content == _part_text(data)
    assert message.content == ""


@pytest.mark.vcr
def test_max_output_tokens_50_without_thinking_truncates_visible_text(
    gemini_client, capsys
):
    message, data = _respond(
        gemini_client,
        QUANTUM_PROMPT,
        capsys,
        {
            "maxOutputTokens": 50,
            "thinkingConfig": {"thinkingBudget": 0},
        },
    )

    content = _part_text(data)
    assert _candidate(data)["finishReason"] == "MAX_TOKENS"
    assert content
    assert message.content == content
    assert not content.endswith(".")


@pytest.mark.vcr
def test_max_output_tokens_2048_allows_complete_answer(gemini_client, capsys):
    message, data = _respond(
        gemini_client,
        QUANTUM_PROMPT,
        capsys,
        {"maxOutputTokens": 2048},
    )

    content = _part_text(data)
    usage = data["usageMetadata"]
    assert _candidate(data)["finishReason"] == "STOP"
    assert content
    assert message.content == content
    assert usage["candidatesTokenCount"] > 50
    assert usage["candidatesTokenCount"] <= 2048


@pytest.mark.vcr
def test_response_schema_returns_languages(gemini_client, capsys):
    message, data = _respond(
        gemini_client,
        LANGUAGES_PROMPT,
        capsys,
        {
            "responseMimeType": "application/json",
            "responseSchema": LANGUAGES_RESPONSE_SCHEMA,
        },
    )

    content = _part_text(data)
    payload = json.loads(content)
    assert isinstance(payload, list)
    assert len(payload) == 3
    for language in payload:
        assert "name" in language and "year" in language
        assert isinstance(language["name"], str) and language["name"]
        assert isinstance(language["year"], int)
    assert message.content == content


@pytest.mark.vcr
def test_task_thinking_field_names_are_rejected(gemini_client):
    with pytest.raises(Exception, match="thinkMode|thinkBudget"):
        gemini_client.response(
            messages=[user_message(STRAWBERRY_PROMPT)],
            print_request=False,
            print_only_content=False,
            generationConfig={
                "thinkingConfig": {
                    "thinkMode": "THINKING_MODE_ENABLED",
                    "thinkBudget": 5000,
                },
                "maxOutputTokens": 8000,
            },
        )


@pytest.mark.vcr
def test_thinking_budget_returns_answer_and_thought_tokens(gemini_client, capsys):
    message, data = _respond(
        gemini_client,
        STRAWBERRY_PROMPT,
        capsys,
        {
            "thinkingConfig": {"thinkingBudget": 5000},
            "maxOutputTokens": 8000,
        },
    )

    content = _part_text(data)
    assert "3" in content
    assert message.content == content
    assert data["usageMetadata"]["thoughtsTokenCount"] > 0
    assert _candidate(data)["finishReason"] == "STOP"
