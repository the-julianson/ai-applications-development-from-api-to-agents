import json

import pytest

from commons.constants import ANTHROPIC_HAIKU_MODEL
from t2_llms_output_tuning._clients.anthropic_client import AnthropicAIClient
from t2_llms_output_tuning.tests.conftest import printed_response_json, user_message

COFFEE_SHOP_PROMPT = "Give me a name for a coffee shop"
COFFEE_SHOP_ONLY_NAME_PROMPT = (
    "Give me a name for a coffee shop. Reply with only the name."
)
PAPERCLIP_PROMPT = "List 5 alternative uses for a paperclip"
ROBOT_PROMPT = "Write a one-sentence story about a robot"
COUNT_PROMPT = "Count from 1 to 20, comma separated"
LANGUAGES_PROMPT = "List 3 programming languages with their year of creation"
STRAWBERRY_PROMPT = "How many r's are in the word strawberry?"
LIVE_TEMPERATURE_SAMPLES = 4
LANGUAGES_OUTPUT_CONFIG = {
    "format": {
        "type": "json_schema",
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "languages": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "name": {"type": "string"},
                            "year": {"type": "integer"},
                        },
                        "required": ["name", "year"],
                    },
                }
            },
        },
    }
}


@pytest.fixture
def anthropic_client():
    return AnthropicAIClient(ANTHROPIC_HAIKU_MODEL)


def _respond(client, prompt, capsys, **kwargs):
    message = client.response(
        messages=[user_message(prompt)],
        print_request=False,
        print_only_content=False,
        **kwargs,
    )
    return message, printed_response_json(capsys)


def _text_blocks(data: dict) -> str:
    return "".join(
        block.get("text", "")
        for block in data.get("content", [])
        if block.get("type") == "text"
    )


@pytest.mark.vcr
@pytest.mark.parametrize("temperature", [0.0, 1.0], ids=["0", "1"])
def test_temperature_is_accepted(anthropic_client, capsys, temperature):
    message, data = _respond(
        anthropic_client,
        COFFEE_SHOP_PROMPT,
        capsys,
        temperature=temperature,
    )

    content = _text_blocks(data)
    assert content
    assert message.content == content
    assert data["stop_reason"] == "end_turn"


@pytest.mark.vcr
@pytest.mark.parametrize("top_p", [0.1, 0.9], ids=["0.1", "0.9"])
def test_top_p_is_accepted(anthropic_client, capsys, top_p):
    message, data = _respond(
        anthropic_client,
        PAPERCLIP_PROMPT,
        capsys,
        top_p=top_p,
    )

    content = _text_blocks(data)
    assert content
    assert message.content == content
    assert data["stop_reason"] == "end_turn"


@pytest.mark.vcr
def test_temperature_and_top_p_together_are_rejected(anthropic_client):
    with pytest.raises(Exception, match="temperature.*top_p|top_p.*temperature"):
        anthropic_client.response(
            messages=[user_message(COFFEE_SHOP_PROMPT)],
            print_request=False,
            print_only_content=False,
            temperature=0.0,
            top_p=0.9,
        )


@pytest.mark.vcr
@pytest.mark.parametrize("top_k", [1, 50], ids=["1", "50"])
def test_top_k_is_accepted(anthropic_client, capsys, top_k):
    message, data = _respond(
        anthropic_client,
        ROBOT_PROMPT,
        capsys,
        top_k=top_k,
    )

    content = _text_blocks(data)
    assert content
    assert message.content == content
    assert data["stop_reason"] == "end_turn"


@pytest.mark.vcr
def test_stop_sequence_halts_before_ten(anthropic_client, capsys):
    message, data = _respond(
        anthropic_client,
        COUNT_PROMPT,
        capsys,
        stop_sequences=["10"],
    )

    content = _text_blocks(data)
    assert data["stop_reason"] == "stop_sequence"
    assert data["stop_sequence"] == "10"
    assert "10" not in content
    assert content.startswith("1")
    assert message.content == content


@pytest.mark.vcr
def test_output_config_json_schema_returns_languages(anthropic_client, capsys):
    message, data = _respond(
        anthropic_client,
        LANGUAGES_PROMPT,
        capsys,
        output_config=LANGUAGES_OUTPUT_CONFIG,
    )

    content = _text_blocks(data)
    payload = json.loads(content)
    languages = payload["languages"]
    assert "languages" in payload
    assert len(languages) == 3
    for language in languages:
        assert set(language) == {"name", "year"}
        assert isinstance(language["name"], str) and language["name"]
        assert isinstance(language["year"], int)
    assert message.content == content


@pytest.mark.vcr
def test_thinking_returns_thinking_block_and_answer(anthropic_client, capsys):
    message, data = _respond(
        anthropic_client,
        STRAWBERRY_PROMPT,
        capsys,
        thinking={"type": "enabled", "budget_tokens": 5000},
        max_tokens=8000,
    )

    block_types = [block.get("type") for block in data.get("content", [])]
    content = _text_blocks(data)
    assert "thinking" in block_types
    assert "text" in block_types
    assert "3" in content
    assert message.content == content
    assert data["usage"]["output_tokens_details"]["thinking_tokens"] > 0
    assert data["stop_reason"] == "end_turn"


@pytest.mark.vcr
def test_thinking_requires_max_tokens_above_budget(anthropic_client):
    with pytest.raises(
        Exception, match="max_tokens` must be greater than `thinking.budget_tokens"
    ):
        anthropic_client.response(
            messages=[user_message(STRAWBERRY_PROMPT)],
            print_request=False,
            print_only_content=False,
            thinking={"type": "enabled", "budget_tokens": 1024},
            max_tokens=1024,
        )


@pytest.mark.live
def test_live_temperature_zero_is_more_stable_than_one(anthropic_client, capsys):
    unique_counts = {}
    for temperature in (0.0, 1.0):
        names = []
        for _ in range(LIVE_TEMPERATURE_SAMPLES):
            message, _ = _respond(
                anthropic_client,
                COFFEE_SHOP_ONLY_NAME_PROMPT,
                capsys,
                temperature=temperature,
            )
            names.append(message.content.strip())
        unique_counts[temperature] = len(set(names))

    assert unique_counts[0.0] < unique_counts[1.0]
