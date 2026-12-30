from types import SimpleNamespace
from unittest.mock import Mock

from commons.constants import OPENAI_LUNA_MODEL
from t6_grounding.t2 import input_api_based as api


SAMPLE_USERS = [
    {"id": 1, "name": "John", "surname": "Smith"},
    {"id": 2, "name": "John", "surname": "Adams"},
]


def test_query_analysis_prompt_limits_search_to_explicit_api_fields():
    prompt = api.QUERY_ANALYSIS_PROMPT.lower()

    assert "name" in prompt
    assert "surname" in prompt
    assert "email" in prompt
    assert "only extract explicit values" in prompt
    assert "hiking" in prompt


def test_user_prompt_places_retrieved_users_before_the_question():
    prompt = api.USER_PROMPT.format(
        context="User:\n  name: John\n",
        query="Who is John?",
    )

    assert prompt.index("## RAG CONTEXT:") < prompt.index("## USER QUESTION:")
    assert "User:\n  name: John" in prompt
    assert "Who is John?" in prompt


def test_retrieve_context_searches_live_api_with_extracted_fields(monkeypatch):
    parsed = api.SearchRequests(
        search_request_parameters=[
            api.SearchRequest(search_field=api.SearchField.NAME, search_value="John"),
            api.SearchRequest(
                search_field=api.SearchField.SURNAME, search_value="Smith"
            ),
        ]
    )
    parse = Mock(
        return_value=SimpleNamespace(
            usage=SimpleNamespace(total_tokens=18),
            choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))],
        )
    )
    search_users = Mock(return_value=SAMPLE_USERS[:1])
    monkeypatch.setattr(api.llm_client.beta.chat.completions, "parse", parse)
    monkeypatch.setattr(api.user_client, "search_users", search_users)

    users = api.retrieve_context("Find John Smith")

    assert users == SAMPLE_USERS[:1]
    search_users.assert_called_once_with(name="John", surname="Smith")
    assert api.token_tracker.get_summary() == {
        "total_tokens": 18,
        "call_count": 1,
        "call_tokens": [18],
    }
    kwargs = parse.call_args.kwargs
    assert kwargs["model"] == OPENAI_LUNA_MODEL
    assert kwargs["temperature"] == 0.0
    assert kwargs["reasoning_effort"] == "none"
    assert kwargs["response_format"] is api.SearchRequests
    assert kwargs["messages"][0]["content"] == api.QUERY_ANALYSIS_PROMPT
    assert kwargs["messages"][1]["content"] == "Find John Smith"


def test_retrieve_context_returns_empty_when_no_search_fields_are_found(monkeypatch):
    parsed = api.SearchRequests(search_request_parameters=[])
    monkeypatch.setattr(
        api.llm_client.beta.chat.completions,
        "parse",
        Mock(
            return_value=SimpleNamespace(
                usage=SimpleNamespace(total_tokens=11),
                choices=[SimpleNamespace(message=SimpleNamespace(parsed=parsed))],
            )
        ),
    )
    search_users = Mock()
    monkeypatch.setattr(api.user_client, "search_users", search_users)

    users = api.retrieve_context("I need user emails that filled with hiking")

    assert users == []
    search_users.assert_not_called()
    assert api.token_tracker.get_summary()["total_tokens"] == 11


def test_augment_prompt_formats_retrieved_users_into_rag_sections():
    prompt = api.augment_prompt("Who is John?", SAMPLE_USERS)

    assert "## RAG CONTEXT:" in prompt
    assert "User:\n  id: 1\n  name: John\n  surname: Smith\n" in prompt
    assert "User:\n  id: 2\n  name: John\n  surname: Adams\n" in prompt
    assert "## USER QUESTION:" in prompt
    assert "Who is John?" in prompt


def test_generate_answer_sends_system_and_augmented_messages(monkeypatch):
    create = Mock(
        return_value=SimpleNamespace(
            usage=SimpleNamespace(total_tokens=27),
            choices=[SimpleNamespace(message=SimpleNamespace(content="John Smith"))],
        )
    )
    monkeypatch.setattr(api.llm_client.chat.completions, "create", create)

    answer = api.generate_answer("augmented prompt")

    assert answer == "John Smith"
    assert api.token_tracker.get_summary() == {
        "total_tokens": 27,
        "call_count": 1,
        "call_tokens": [27],
    }
    kwargs = create.call_args.kwargs
    assert kwargs["model"] == OPENAI_LUNA_MODEL
    assert kwargs["temperature"] == 0.0
    assert kwargs["reasoning_effort"] == "none"
    assert kwargs["messages"] == [
        {"role": "system", "content": api.SYSTEM_PROMPT},
        {"role": "user", "content": "augmented prompt"},
    ]


def test_generate_answer_defaults_missing_content_to_empty_string(monkeypatch):
    monkeypatch.setattr(
        api.llm_client.chat.completions,
        "create",
        Mock(
            return_value=SimpleNamespace(
                usage=None,
                choices=[SimpleNamespace(message=SimpleNamespace(content=None))],
            )
        ),
    )

    assert api.generate_answer("augmented prompt") == ""
    assert api.token_tracker.get_summary() == {
        "total_tokens": 0,
        "call_count": 1,
        "call_tokens": [0],
    }


def test_token_tracker_starts_at_zero_and_records_each_call():
    tracker = api.TokenTracker()

    assert tracker.get_summary() == {
        "total_tokens": 0,
        "call_count": 0,
        "call_tokens": [],
    }

    tracker.add_tokens(18)
    tracker.add_tokens(27)

    assert tracker.get_summary() == {
        "total_tokens": 45,
        "call_count": 2,
        "call_tokens": [18, 27],
    }


def test_main_retrieves_augments_and_generates_when_users_are_found(
    monkeypatch, capsys
):
    answers = iter(["Who is John?", "quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    monkeypatch.setattr(api, "retrieve_context", Mock(return_value=SAMPLE_USERS[:1]))
    monkeypatch.setattr(api, "augment_prompt", Mock(return_value="augmented"))
    monkeypatch.setattr(api, "generate_answer", Mock(return_value="John Smith"))

    api.main()

    output = capsys.readouterr().out
    api.retrieve_context.assert_called_once_with("Who is John?")
    api.augment_prompt.assert_called_once_with("Who is John?", SAMPLE_USERS[:1])
    api.generate_answer.assert_called_once_with("augmented")
    assert "--- Retrieving context ---" in output
    assert "--- Augmenting prompt ---" in output
    assert "--- Generating answer ---" in output
    assert "Answer: John Smith" in output
    assert "=== Performance ===" in output


def test_main_skips_generation_when_no_context_is_found(monkeypatch, capsys):
    answers = iter(["I need user emails that filled with hiking", "exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    monkeypatch.setattr(api, "retrieve_context", Mock(return_value=[]))
    augment = Mock()
    generate = Mock()
    monkeypatch.setattr(api, "augment_prompt", augment)
    monkeypatch.setattr(api, "generate_answer", generate)

    api.main()

    output = capsys.readouterr().out
    augment.assert_not_called()
    generate.assert_not_called()
    assert "--- No relevant information found ---" in output
    assert "=== Performance ===" in output
