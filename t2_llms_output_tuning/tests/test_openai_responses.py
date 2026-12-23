import json

import pytest

from commons.constants import OPENAI_TERRA_MODEL
from t2_llms_output_tuning._clients.openai_responses_client import OpenAIResponsesClient
from t2_llms_output_tuning.tests.conftest import printed_response_json, user_message

COFFEE_SHOP_PROMPT = "Give me a name for a coffee shop"
COFFEE_SHOP_ONLY_NAME_PROMPT = (
    "Give me a name for a coffee shop. Reply with only the name."
)
PAPERCLIP_PROMPT = "List 5 alternative uses for a paperclip"
QUANTUM_PROMPT = "Explain quantum computing"
LANGUAGES_PROMPT = "List 3 programming languages with their year of creation"
STRAWBERRY_PROMPT = "How many r's are in the word strawberry?"
BAT_AND_BALL_PROMPT = (
    "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
    "How much does the ball cost? Reply with only the amount."
)
SECRET_PROMPT = "My secret word is cobalt. Reply with only OK."
SECRET_FOLLOW_UP_PROMPT = "What is my secret word? Reply with only the word."
INSTRUCTIONS = "Reply with only the shop name, no extra words."
LIVE_TEMPERATURE_SAMPLES = 5
REASONING_NONE = {"effort": "none"}
LANGUAGES_TEXT_FORMAT = {
    "format": {
        "type": "json_schema",
        "name": "languages",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "languages": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "year": {"type": "integer"},
                        },
                        "required": ["name", "year"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["languages"],
            "additionalProperties": False,
        },
    }
}


@pytest.fixture
def responses_client():
    return OpenAIResponsesClient(OPENAI_TERRA_MODEL)


def _respond(client, prompt, capsys, **kwargs):
    message = client.response(
        messages=[user_message(prompt)],
        print_request=False,
        print_only_content=False,
        **kwargs,
    )
    return message, printed_response_json(capsys)


def _output_text(data: dict) -> str:
    texts = []
    for item in data.get("output", []):
        if item.get("type") != "message":
            continue
        for part in item.get("content", []):
            if part.get("type") == "output_text":
                texts.append(part.get("text") or "")
    return "".join(texts)


@pytest.mark.vcr
@pytest.mark.parametrize("temperature", [0.0, 2.0], ids=["0", "2"])
def test_temperature_is_accepted_with_reasoning_none(
    responses_client, capsys, temperature
):
    message, data = _respond(
        responses_client,
        COFFEE_SHOP_PROMPT,
        capsys,
        temperature=temperature,
        reasoning=REASONING_NONE,
    )

    content = _output_text(data)
    assert content
    assert message.content == content
    assert data["temperature"] == temperature
    assert data["reasoning"]["effort"] == "none"
    assert data["usage"]["output_tokens_details"]["reasoning_tokens"] == 0


@pytest.mark.vcr
def test_temperature_is_rejected_with_default_reasoning(responses_client):
    with pytest.raises(Exception, match="Unsupported parameter: 'temperature'"):
        responses_client.response(
            messages=[user_message(COFFEE_SHOP_PROMPT)],
            print_request=False,
            print_only_content=False,
            temperature=0.0,
        )


@pytest.mark.vcr
@pytest.mark.parametrize("top_p", [0.1, 0.9], ids=["0.1", "0.9"])
def test_top_p_is_accepted_with_reasoning_none(responses_client, capsys, top_p):
    message, data = _respond(
        responses_client,
        PAPERCLIP_PROMPT,
        capsys,
        top_p=top_p,
        reasoning=REASONING_NONE,
    )

    content = _output_text(data)
    assert content
    assert message.content == content
    assert data["top_p"] == top_p
    assert data["reasoning"]["effort"] == "none"
    assert data["usage"]["output_tokens_details"]["reasoning_tokens"] == 0


@pytest.mark.vcr
def test_top_p_is_rejected_with_default_reasoning(responses_client):
    with pytest.raises(Exception, match="Unsupported parameter: 'top_p'"):
        responses_client.response(
            messages=[user_message(PAPERCLIP_PROMPT)],
            print_request=False,
            print_only_content=False,
            top_p=0.1,
        )


@pytest.mark.vcr
def test_max_output_tokens_50_stops_incomplete(responses_client, capsys):
    message, data = _respond(
        responses_client,
        QUANTUM_PROMPT,
        capsys,
        max_output_tokens=50,
    )

    assert data["status"] == "incomplete"
    assert data["incomplete_details"]["reason"] == "max_output_tokens"
    assert data["max_output_tokens"] == 50
    assert data["usage"]["output_tokens"] == 50
    assert data["usage"]["output_tokens_details"]["reasoning_tokens"] > 0
    assert message.content == _output_text(data)
    assert message.content


@pytest.mark.vcr
def test_max_output_tokens_2048_allows_complete_answer(responses_client, capsys):
    message, data = _respond(
        responses_client,
        QUANTUM_PROMPT,
        capsys,
        max_output_tokens=2048,
    )

    content = _output_text(data)
    assert data["status"] == "completed"
    assert data["incomplete_details"] is None
    assert data["max_output_tokens"] == 2048
    assert 50 < data["usage"]["output_tokens"] <= 2048
    assert content
    assert message.content == content
    assert len(content.split()) > 20


@pytest.mark.vcr
def test_max_output_tokens_50_without_reasoning_truncates_visible_text(
    responses_client, capsys
):
    message, data = _respond(
        responses_client,
        QUANTUM_PROMPT,
        capsys,
        max_output_tokens=50,
        reasoning=REASONING_NONE,
    )

    content = _output_text(data)
    assert data["status"] == "incomplete"
    assert data["incomplete_details"]["reason"] == "max_output_tokens"
    assert data["usage"]["output_tokens"] == 50
    assert data["usage"]["output_tokens_details"]["reasoning_tokens"] == 0
    assert content
    assert message.content == content
    assert not content.endswith(".")


@pytest.mark.vcr
def test_text_json_schema_returns_languages(responses_client, capsys):
    message, data = _respond(
        responses_client,
        LANGUAGES_PROMPT,
        capsys,
        text=LANGUAGES_TEXT_FORMAT,
    )

    content = _output_text(data)
    payload = json.loads(content)
    languages = payload["languages"]
    assert data["text"]["format"]["type"] == "json_schema"
    assert set(payload) == {"languages"}
    assert len(languages) == 3
    for language in languages:
        assert set(language) == {"name", "year"}
        assert isinstance(language["name"], str) and language["name"]
        assert isinstance(language["year"], int)
    assert message.content == content


@pytest.mark.vcr
def test_truncation_auto_is_echoed(responses_client, capsys):
    message, data = _respond(
        responses_client,
        COFFEE_SHOP_PROMPT,
        capsys,
        truncation="auto",
    )

    content = _output_text(data)
    assert data["truncation"] == "auto"
    assert data["status"] == "completed"
    assert content
    assert message.content == content


@pytest.mark.vcr
def test_metadata_is_echoed(responses_client, capsys):
    metadata = {"project": "demo", "user": "student-1"}
    message, data = _respond(
        responses_client,
        COFFEE_SHOP_PROMPT,
        capsys,
        metadata=metadata,
    )

    content = _output_text(data)
    assert data["metadata"] == metadata
    assert content
    assert message.content == content


@pytest.mark.vcr
def test_reasoning_low_answers_strawberry_without_hidden_reasoning(
    responses_client, capsys
):
    message, data = _respond(
        responses_client,
        STRAWBERRY_PROMPT,
        capsys,
        reasoning={"effort": "low"},
    )

    content = _output_text(data)
    assert data["reasoning"]["effort"] == "low"
    assert "3" in content
    assert message.content == content
    assert data["usage"]["output_tokens_details"]["reasoning_tokens"] == 0


@pytest.mark.vcr
def test_reasoning_high_is_accepted_on_bat_and_ball(responses_client, capsys):
    message, data = _respond(
        responses_client,
        BAT_AND_BALL_PROMPT,
        capsys,
        reasoning={"effort": "high"},
        max_output_tokens=800,
    )

    content = _output_text(data)
    assert data["reasoning"]["effort"] == "high"
    assert "0.05" in content
    assert message.content == content
    assert data["status"] == "completed"


@pytest.mark.vcr
def test_instructions_are_echoed_and_shorten_the_reply(responses_client, capsys):
    message, data = _respond(
        responses_client,
        COFFEE_SHOP_PROMPT,
        capsys,
        instructions=INSTRUCTIONS,
    )

    content = _output_text(data)
    assert data["instructions"] == INSTRUCTIONS
    assert content
    assert message.content == content
    assert len(content.split()) <= 6


@pytest.mark.vcr
def test_previous_response_id_recalls_stored_secret(responses_client, capsys):
    first, first_data = _respond(
        responses_client,
        SECRET_PROMPT,
        capsys,
        store=True,
    )
    assert first_data["store"] is True
    assert first.content

    remembered, remembered_data = _respond(
        responses_client,
        SECRET_FOLLOW_UP_PROMPT,
        capsys,
        store=True,
        previous_response_id=first_data["id"],
    )
    assert remembered_data["previous_response_id"] == first_data["id"]
    assert "cobalt" in remembered.content.lower()

    forgotten, forgotten_data = _respond(
        responses_client,
        SECRET_FOLLOW_UP_PROMPT,
        capsys,
        store=True,
    )
    assert forgotten_data["previous_response_id"] is None
    assert "cobalt" not in forgotten.content.lower()


@pytest.mark.live
def test_live_temperature_zero_is_more_stable_than_two(responses_client, capsys):
    unique_counts = {}
    for temperature in (0.0, 2.0):
        names = []
        for _ in range(LIVE_TEMPERATURE_SAMPLES):
            message, _ = _respond(
                responses_client,
                COFFEE_SHOP_ONLY_NAME_PROMPT,
                capsys,
                temperature=temperature,
                reasoning=REASONING_NONE,
            )
            names.append(message.content.strip())
        unique_counts[temperature] = len(set(names))

    assert unique_counts[0.0] < unique_counts[2.0]


@pytest.mark.live
def test_live_previous_response_id_recalls_stored_secret(responses_client, capsys):
    _, first_data = _respond(
        responses_client,
        SECRET_PROMPT,
        capsys,
        store=True,
    )
    remembered, _ = _respond(
        responses_client,
        SECRET_FOLLOW_UP_PROMPT,
        capsys,
        store=True,
        previous_response_id=first_data["id"],
    )
    forgotten, _ = _respond(
        responses_client,
        SECRET_FOLLOW_UP_PROMPT,
        capsys,
        store=True,
    )

    assert "cobalt" in remembered.content.lower()
    assert "cobalt" not in forgotten.content.lower()
