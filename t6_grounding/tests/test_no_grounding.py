import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from commons.constants import OPENAI_LUNA_MODEL
from t6_grounding.t1 import no_grounding


SAMPLE_USERS = [
    {
        "id": 1,
        "name": "John",
        "about_me": "I love traveling and exploring new cultures.",
    },
    {
        "id": 2,
        "name": "Maria",
        "about_me": "I enjoy hiking in the mountains.",
    },
]


def _users(count: int) -> list[dict]:
    return [{"id": index, "name": f"User{index}"} for index in range(count)]


def test_join_context_formats_users_as_readable_blocks():
    formatted = no_grounding.join_context(SAMPLE_USERS)

    assert formatted == (
        "User:\n"
        "  id: 1\n"
        "  name: John\n"
        "  about_me: I love traveling and exploring new cultures.\n"
        "\n"
        "User:\n"
        "  id: 2\n"
        "  name: Maria\n"
        "  about_me: I enjoy hiking in the mountains.\n"
        "\n"
    )


def test_join_context_returns_empty_string_for_empty_batch():
    assert no_grounding.join_context([]) == ""


def test_token_tracker_starts_at_zero_and_records_each_call():
    tracker = no_grounding.TokenTracker()

    assert tracker.get_summary() == {
        "total_tokens": 0,
        "batch_count": 0,
        "batch_tokens": [],
    }

    tracker.add_tokens(20618)
    tracker.add_tokens(3065)

    assert tracker.get_summary() == {
        "total_tokens": 23683,
        "batch_count": 2,
        "batch_tokens": [20618, 3065],
    }


def test_prompts_keep_the_batch_filter_and_query_contract():
    assert "NO_MATCHES_FOUND" in no_grounding.BATCH_SYSTEM_PROMPT
    prompt = no_grounding.USER_PROMPT.format(
        context="User:\n  name: John\n",
        query="Do we have someone with name John that loves traveling?",
    )

    assert "## USER DATA:" in prompt
    assert "User:\n  name: John" in prompt
    assert "## SEARCH QUERY:" in prompt
    assert "Do we have someone with name John that loves traveling?" in prompt


def test_generate_response_sends_messages_and_records_tokens(monkeypatch):
    response = SimpleNamespace(
        usage=SimpleNamespace(total_tokens=42),
        choices=[SimpleNamespace(message=SimpleNamespace(content="NO_MATCHES_FOUND"))],
    )
    create = AsyncMock(return_value=response)
    monkeypatch.setattr(no_grounding.llm_client.chat.completions, "create", create)

    content = asyncio.run(no_grounding.generate_response("sys", "user"))

    assert content == "NO_MATCHES_FOUND"
    assert no_grounding.token_tracker.get_summary() == {
        "total_tokens": 42,
        "batch_count": 1,
        "batch_tokens": [42],
    }
    kwargs = create.await_args.kwargs
    assert kwargs["model"] == OPENAI_LUNA_MODEL
    assert kwargs["temperature"] == 0.0
    assert kwargs["reasoning_effort"] == "none"
    assert kwargs["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "user"},
    ]


def test_generate_response_defaults_missing_usage_and_content(monkeypatch):
    response = SimpleNamespace(
        usage=None,
        choices=[SimpleNamespace(message=SimpleNamespace(content=None))],
    )
    monkeypatch.setattr(
        no_grounding.llm_client.chat.completions,
        "create",
        AsyncMock(return_value=response),
    )

    content = asyncio.run(no_grounding.generate_response("sys", "user"))

    assert content == ""
    assert no_grounding.token_tracker.get_summary() == {
        "total_tokens": 0,
        "batch_count": 1,
        "batch_tokens": [0],
    }


def test_main_skips_search_when_question_is_empty(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "   ")
    get_all_users = Mock()
    monkeypatch.setattr(
        no_grounding.UserServiceClient,
        "get_all_users",
        get_all_users,
    )
    generate = AsyncMock()
    monkeypatch.setattr(no_grounding, "generate_response", generate)

    asyncio.run(no_grounding.main())

    get_all_users.assert_not_called()
    generate.assert_not_called()


def test_main_batches_users_and_compiles_matching_results(monkeypatch):
    users = _users(250)
    calls = []

    async def fake_generate(system_prompt, user_message):
        calls.append({"system_prompt": system_prompt, "user_message": user_message})
        no_grounding.token_tracker.add_tokens(10)
        if system_prompt == no_grounding.BATCH_SYSTEM_PROMPT:
            if "  id: 0\n" in user_message:
                return "User:\n  id: 0\n  name: User0"
            return "NO_MATCHES_FOUND"
        return "Final compiled answer"

    monkeypatch.setattr("builtins.input", lambda _: "Who is User0?")
    monkeypatch.setattr(
        no_grounding.UserServiceClient,
        "get_all_users",
        lambda self: users,
    )
    monkeypatch.setattr(no_grounding, "generate_response", fake_generate)

    asyncio.run(no_grounding.main())

    batch_calls = [
        call
        for call in calls
        if call["system_prompt"] == no_grounding.BATCH_SYSTEM_PROMPT
    ]
    final_calls = [
        call
        for call in calls
        if call["system_prompt"] == no_grounding.FINAL_SYSTEM_PROMPT
    ]

    assert len(batch_calls) == 3
    assert "  id: 0\n" in batch_calls[0]["user_message"]
    assert "  id: 99\n" in batch_calls[0]["user_message"]
    assert "  id: 100\n" not in batch_calls[0]["user_message"]
    assert "  id: 100\n" in batch_calls[1]["user_message"]
    assert "  id: 249\n" in batch_calls[2]["user_message"]
    assert all("Who is User0?" in call["user_message"] for call in batch_calls)
    assert len(final_calls) == 1
    assert "User:\n  id: 0\n  name: User0" in final_calls[0]["user_message"]
    assert "ORIGINAL QUERY: Who is User0?" in final_calls[0]["user_message"]
    assert no_grounding.token_tracker.get_summary()["batch_count"] == 4
    assert no_grounding.token_tracker.get_summary()["total_tokens"] == 40


def test_main_skips_final_compile_when_every_batch_misses(monkeypatch):
    calls = []

    async def fake_generate(system_prompt, user_message):
        calls.append(system_prompt)
        no_grounding.token_tracker.add_tokens(7)
        return "NO_MATCHES_FOUND"

    monkeypatch.setattr("builtins.input", lambda _: "Nobody")
    monkeypatch.setattr(
        no_grounding.UserServiceClient,
        "get_all_users",
        lambda self: _users(100),
    )
    monkeypatch.setattr(no_grounding, "generate_response", fake_generate)

    asyncio.run(no_grounding.main())

    assert calls == [no_grounding.BATCH_SYSTEM_PROMPT]
    assert no_grounding.token_tracker.get_summary() == {
        "total_tokens": 7,
        "batch_count": 1,
        "batch_tokens": [7],
    }


@pytest.mark.live
def test_live_generate_response_returns_text_and_records_tokens():
    content = asyncio.run(
        no_grounding.generate_response(
            "Reply with exactly the word pong.",
            "ping",
        )
    )

    assert content.strip()
    summary = no_grounding.token_tracker.get_summary()
    assert summary["batch_count"] == 1
    assert summary["total_tokens"] > 0
