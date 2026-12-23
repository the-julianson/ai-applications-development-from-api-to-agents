import json

import pytest

from commons.constants import OPENAI_TERRA_MODEL
from t2_llms_output_tuning._clients.openai_chat_completions_client import (
    OpenAIChatCompletionsClient,
)
from t2_llms_output_tuning.tests.conftest import (
    count_term,
    printed_response_json,
    unique_word_ratio,
    user_message,
)

COFFEE_SHOP_PROMPT = "Give me a name for a coffee shop"
WHITE_PROMPT = "Why white is white?"
PAPERCLIP_PROMPT = "List 5 alternative uses for a paperclip"
QUANTUM_PROMPT = "Explain quantum computing"
COFFEE_ESSAY_PROMPT = (
    "Write a 1000-word essay about the history of coffee, from its origins "
    "to modern cafe culture. Do not stop early."
)
COUNT_PROMPT = "Count from 1 to 20, comma separated"
LANGUAGES_PROMPT = "List 3 programming languages with their year of creation"
OCEAN_PROMPT = "Write a paragraph about the ocean"
OCEAN_REPEAT_PROMPT = (
    "Write a paragraph about the ocean. Use the word ocean as often as you can."
)
LIVE_FREQUENCY_PENALTY_SAMPLES = 5
STRAWBERRY_PROMPT = "How many r's are in the word strawberry?"
LANGUAGES_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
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
    },
}


@pytest.fixture
def chat_client():
    return OpenAIChatCompletionsClient(model_name=OPENAI_TERRA_MODEL)


def _complete(client, prompt, capsys, **kwargs):
    message = client.response(
        messages=[user_message(prompt)],
        print_request=False,
        print_only_content=False,
        **kwargs,
    )
    return message, printed_response_json(capsys)


@pytest.mark.vcr
def test_n_returns_three_choices(chat_client, capsys):
    message, data = _complete(chat_client, COFFEE_SHOP_PROMPT, capsys, n=3)

    choices = data["choices"]
    assert len(choices) == 3
    assert [choice["index"] for choice in choices] == [0, 1, 2]
    assert all(choice["message"]["content"] for choice in choices)
    assert message.content == choices[0]["message"]["content"]


@pytest.mark.vcr
@pytest.mark.parametrize("temperature", [0.0, 2.0], ids=["0", "2"])
def test_temperature_is_accepted_with_reasoning_none(chat_client, capsys, temperature):
    message, data = _complete(
        chat_client,
        WHITE_PROMPT,
        capsys,
        temperature=temperature,
        reasoning_effort="none",
    )

    content = data["choices"][0]["message"]["content"]
    assert content
    assert message.content == content
    assert data["usage"]["completion_tokens_details"]["reasoning_tokens"] == 0


@pytest.mark.vcr
@pytest.mark.parametrize("top_p", [0.1, 0.9], ids=["0.1", "0.9"])
def test_top_p_is_accepted_with_reasoning_none(chat_client, capsys, top_p):
    message, data = _complete(
        chat_client,
        PAPERCLIP_PROMPT,
        capsys,
        top_p=top_p,
        reasoning_effort="none",
    )

    content = data["choices"][0]["message"]["content"]
    assert content
    assert message.content == content
    assert data["usage"]["completion_tokens_details"]["reasoning_tokens"] == 0


@pytest.mark.vcr
def test_max_completion_tokens_50_hits_length_limit(chat_client, capsys):
    message, data = _complete(
        chat_client,
        QUANTUM_PROMPT,
        capsys,
        max_completion_tokens=50,
    )

    choice = data["choices"][0]
    usage = data["usage"]
    assert usage["completion_tokens"] == 50
    assert choice["finish_reason"] == "length"
    assert message.content == choice["message"]["content"]


@pytest.mark.vcr
def test_max_completion_tokens_2048_allows_complete_answer(chat_client, capsys):
    message, data = _complete(
        chat_client,
        QUANTUM_PROMPT,
        capsys,
        max_completion_tokens=2048,
    )

    choice = data["choices"][0]
    content = choice["message"]["content"]
    assert content
    assert message.content == content
    assert data["usage"]["completion_tokens"] <= 2048
    assert data["usage"]["completion_tokens"] > 50
    assert choice["finish_reason"] == "stop"


@pytest.mark.vcr
def test_max_completion_tokens_500_long_essay_can_spend_budget_on_reasoning(
    chat_client, capsys
):
    message, data = _complete(
        chat_client,
        COFFEE_ESSAY_PROMPT,
        capsys,
        max_completion_tokens=500,
    )

    choice = data["choices"][0]
    usage = data["usage"]
    assert usage["completion_tokens"] == 500
    assert choice["finish_reason"] == "length"
    assert usage["completion_tokens_details"]["reasoning_tokens"] == 500
    assert choice["message"]["content"] == ""
    assert message.content == ""


@pytest.mark.vcr
def test_max_completion_tokens_500_without_reasoning_returns_truncated_essay(
    chat_client, capsys
):
    message, data = _complete(
        chat_client,
        COFFEE_ESSAY_PROMPT,
        capsys,
        max_completion_tokens=500,
        reasoning_effort="none",
    )

    choice = data["choices"][0]
    content = choice["message"]["content"]
    assert data["usage"]["completion_tokens"] == 500
    assert data["usage"]["completion_tokens_details"]["reasoning_tokens"] == 0
    assert choice["finish_reason"] == "length"
    assert content
    assert not content.endswith(".")
    assert message.content == content
    assert len(content.split()) < 1000


@pytest.mark.vcr
def test_stop_is_rejected_by_gpt_5_6_terra(chat_client):
    with pytest.raises(Exception, match="Unsupported parameter: 'stop'"):
        chat_client.response(
            messages=[user_message(COUNT_PROMPT)],
            print_request=False,
            print_only_content=False,
            stop=["5"],
        )


@pytest.mark.vcr
def test_stop_sequence_halts_gpt_4o_before_five(capsys):
    client = OpenAIChatCompletionsClient(model_name="gpt-4o")
    message, data = _complete(client, COUNT_PROMPT, capsys, stop=["5"])

    content = data["choices"][0]["message"]["content"]
    assert data["choices"][0]["finish_reason"] == "stop"
    assert "5" not in content
    assert content.startswith("1")
    assert message.content == content


@pytest.mark.vcr
def test_response_format_json_schema_returns_languages(chat_client, capsys):
    message, data = _complete(
        chat_client,
        LANGUAGES_PROMPT,
        capsys,
        response_format=LANGUAGES_RESPONSE_FORMAT,
    )

    content = data["choices"][0]["message"]["content"]
    payload = json.loads(content)
    languages = payload["languages"]
    assert set(payload) == {"languages"}
    assert len(languages) == 3
    for language in languages:
        assert set(language) == {"name", "year"}
        assert isinstance(language["name"], str) and language["name"]
        assert isinstance(language["year"], int)
    assert message.content == content


@pytest.mark.vcr
def test_frequency_penalty_1_5_rejected_by_terra_default_reasoning(chat_client):
    with pytest.raises(Exception, match="frequency_penalty"):
        chat_client.response(
            messages=[user_message(OCEAN_PROMPT)],
            print_request=False,
            print_only_content=False,
            frequency_penalty=1.5,
        )


@pytest.mark.vcr
@pytest.mark.parametrize("frequency_penalty", [0.0, 1.5], ids=["0", "1.5"])
def test_frequency_penalty_is_accepted_with_reasoning_none(
    chat_client, capsys, frequency_penalty
):
    message, data = _complete(
        chat_client,
        OCEAN_PROMPT,
        capsys,
        frequency_penalty=frequency_penalty,
        reasoning_effort="none",
    )

    content = data["choices"][0]["message"]["content"]
    assert content
    assert message.content == content
    assert data["usage"]["completion_tokens_details"]["reasoning_tokens"] == 0


@pytest.mark.vcr
def test_presence_penalty_1_5_rejected_by_terra_default_reasoning(chat_client):
    with pytest.raises(Exception, match="presence_penalty"):
        chat_client.response(
            messages=[user_message(OCEAN_PROMPT)],
            print_request=False,
            print_only_content=False,
            presence_penalty=1.5,
        )


@pytest.mark.vcr
@pytest.mark.parametrize("presence_penalty", [0.0, 1.5], ids=["0", "1.5"])
def test_presence_penalty_is_accepted_with_reasoning_none(
    chat_client, capsys, presence_penalty
):
    message, data = _complete(
        chat_client,
        OCEAN_PROMPT,
        capsys,
        presence_penalty=presence_penalty,
        reasoning_effort="none",
    )

    content = data["choices"][0]["message"]["content"]
    assert content
    assert message.content == content
    assert data["usage"]["completion_tokens_details"]["reasoning_tokens"] == 0


@pytest.mark.vcr
@pytest.mark.parametrize("presence_penalty", [0.0, 1.5], ids=["0", "1.5"])
def test_presence_penalty_is_accepted_by_gpt_4o(capsys, presence_penalty):
    client = OpenAIChatCompletionsClient(model_name="gpt-4o")
    message, data = _complete(
        client,
        OCEAN_PROMPT,
        capsys,
        presence_penalty=presence_penalty,
    )

    content = data["choices"][0]["message"]["content"]
    assert content
    assert message.content == content


@pytest.mark.vcr
def test_seed_is_accepted_by_terra(chat_client, capsys):
    message, data = _complete(
        chat_client,
        COFFEE_SHOP_PROMPT,
        capsys,
        seed=42,
    )

    content = data["choices"][0]["message"]["content"]
    assert content
    assert message.content == content


@pytest.mark.vcr
def test_seed_is_accepted_by_gpt_4o_and_returns_fingerprint(capsys):
    client = OpenAIChatCompletionsClient(model_name="gpt-4o")
    message, data = _complete(
        client,
        COFFEE_SHOP_PROMPT,
        capsys,
        seed=42,
    )

    content = data["choices"][0]["message"]["content"]
    assert content
    assert message.content == content
    assert data.get("system_fingerprint")


@pytest.mark.vcr
def test_reasoning_effort_low_uses_no_hidden_reasoning(chat_client, capsys):
    message, data = _complete(
        chat_client,
        STRAWBERRY_PROMPT,
        capsys,
        reasoning_effort="low",
    )

    content = data["choices"][0]["message"]["content"]
    assert content
    assert "3" in content
    assert message.content == content
    assert data["usage"]["completion_tokens_details"]["reasoning_tokens"] == 0


@pytest.mark.vcr
def test_reasoning_effort_high_spends_reasoning_tokens(chat_client, capsys):
    message, data = _complete(
        chat_client,
        STRAWBERRY_PROMPT,
        capsys,
        reasoning_effort="high",
    )

    content = data["choices"][0]["message"]["content"]
    assert content
    assert "3" in content
    assert message.content == content
    assert data["usage"]["completion_tokens_details"]["reasoning_tokens"] > 0


@pytest.mark.live
def test_live_higher_frequency_penalty_reduces_repetition(chat_client, capsys):
    averages = {}
    for penalty in (0.0, 1.5):
        ocean_counts = []
        unique_ratios = []
        for _ in range(LIVE_FREQUENCY_PENALTY_SAMPLES):
            _, data = _complete(
                chat_client,
                OCEAN_REPEAT_PROMPT,
                capsys,
                frequency_penalty=penalty,
                reasoning_effort="none",
            )
            content = data["choices"][0]["message"]["content"]
            ocean_counts.append(count_term(content, "ocean"))
            unique_ratios.append(unique_word_ratio(content))
        averages[penalty] = {
            "ocean": sum(ocean_counts) / len(ocean_counts),
            "unique_ratio": sum(unique_ratios) / len(unique_ratios),
        }

    assert averages[1.5]["ocean"] < averages[0.0]["ocean"]
    assert averages[1.5]["unique_ratio"] > averages[0.0]["unique_ratio"]
