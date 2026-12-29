import pytest

from commons.models.message import Message
from commons.models.role import Role
from t5_rag_advanced.app import (
    USER_PROMPT,
    parse_int,
    parse_search_mode,
    run_console_chat,
    validate_chunk_size,
    validate_overlap,
)
from t5_rag_advanced.embeddings.text_processor import SearchMode


class FakeTextProcessor:
    def __init__(self):
        self.process_calls = []
        self.search_calls = []

    def process_text_file(self, **kwargs):
        self.process_calls.append(kwargs)

    def search(self, **kwargs):
        self.search_calls.append(kwargs)
        return ["Press POWER/CLOCK to set the clock."]


class FakeChatClient:
    def __init__(self):
        self.calls = []

    def get_completion(self, messages):
        self.calls.append(messages)
        return Message(Role.ASSISTANT, "Hold POWER/CLOCK for 3 seconds.")


def _run_chat(monkeypatch, answers):
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    text_processor = FakeTextProcessor()
    chat_client = FakeChatClient()
    run_console_chat(text_processor, chat_client)
    return text_processor, chat_client


def test_console_chat_loads_context_then_retrieves_augments_and_generates(monkeypatch):
    answers = iter(["y", "300", "40", "", "How do I set the clock?", "quit"])
    text_processor, chat_client = _run_chat(monkeypatch, answers)

    assert len(text_processor.process_calls) == 1
    assert text_processor.process_calls[0]["chunk_size"] == 300
    assert text_processor.process_calls[0]["overlap"] == 40
    assert text_processor.process_calls[0]["dimensions"] == 384
    assert text_processor.process_calls[0]["truncate_table"] is True
    assert text_processor.search_calls == [
        {
            "search_mode": SearchMode.COSINE_DISTANCE,
            "user_request": "How do I set the clock?",
            "top_k": 5,
            "score_threshold": 0.5,
            "dimensions": 384,
        }
    ]

    messages = chat_client.calls[0]
    assert messages[0].role == Role.SYSTEM
    assert messages[1].role == Role.USER
    assert messages[1].content == USER_PROMPT.format(
        context="Press POWER/CLOCK to set the clock.",
        query="How do I set the clock?",
    )


def test_console_chat_uses_default_chunk_params_when_input_is_blank(monkeypatch):
    answers = iter(["y", "", "", "", "quit"])
    text_processor, _ = _run_chat(monkeypatch, answers)

    assert text_processor.process_calls[0]["chunk_size"] == 300
    assert text_processor.process_calls[0]["overlap"] == 40


def test_console_chat_can_skip_loading_context(monkeypatch):
    answers = iter(["n", "", "quit"])
    text_processor, chat_client = _run_chat(monkeypatch, answers)

    assert text_processor.process_calls == []
    assert text_processor.search_calls == []
    assert chat_client.calls == []


def test_console_chat_reloads_when_chunk_params_change(monkeypatch):
    answers = iter(["y", "300", "40", "", "reload", "150", "20", "quit"])
    text_processor, _ = _run_chat(monkeypatch, answers)

    assert [call["chunk_size"] for call in text_processor.process_calls] == [300, 150]
    assert [call["overlap"] for call in text_processor.process_calls] == [40, 20]
    assert all(call["truncate_table"] is True for call in text_processor.process_calls)


def test_console_chat_skips_reload_when_chunk_params_are_unchanged(monkeypatch):
    answers = iter(["y", "300", "40", "", "reload", "300", "40", "quit"])
    text_processor, _ = _run_chat(monkeypatch, answers)

    assert len(text_processor.process_calls) == 1


def test_console_chat_can_reload_after_skipping_the_initial_load(monkeypatch):
    answers = iter(["n", "", "reload", "180", "30", "quit"])
    text_processor, _ = _run_chat(monkeypatch, answers)

    assert len(text_processor.process_calls) == 1
    assert text_processor.process_calls[0]["chunk_size"] == 180
    assert text_processor.process_calls[0]["overlap"] == 30
    assert text_processor.process_calls[0]["truncate_table"] is True


def test_console_chat_reprompts_invalid_chunk_params(monkeypatch, capsys):
    answers = iter(
        [
            "y",
            "abc",
            "8",
            "150",
            "-1",
            "150",
            "150",
            "20",
            "",
            "quit",
        ]
    )
    text_processor, _ = _run_chat(monkeypatch, answers)
    output = capsys.readouterr().out

    assert "Please enter a whole number." in output
    assert "Chunk size must be at least 10." in output
    assert "Overlap must be at least 0." in output
    assert "Chunk size must be greater than overlap." in output
    assert len(text_processor.process_calls) == 1
    assert text_processor.process_calls[0]["chunk_size"] == 150
    assert text_processor.process_calls[0]["overlap"] == 20


def test_console_chat_can_search_with_euclidean_distance(monkeypatch):
    answers = iter(["n", "euclidean", "How do I set the clock?", "quit"])
    text_processor, _ = _run_chat(monkeypatch, answers)

    assert text_processor.search_calls[0]["search_mode"] == SearchMode.EUCLIDIAN_DISTANCE


def test_console_chat_can_switch_search_mode_without_reloading(monkeypatch):
    answers = iter(
        [
            "y",
            "300",
            "40",
            "cosine",
            "mode",
            "euclidean",
            "How do I set the clock?",
            "quit",
        ]
    )
    text_processor, _ = _run_chat(monkeypatch, answers)

    assert len(text_processor.process_calls) == 1
    assert text_processor.search_calls[0]["search_mode"] == SearchMode.EUCLIDIAN_DISTANCE


def test_console_chat_reprompts_invalid_search_mode(monkeypatch, capsys):
    answers = iter(["n", "manhattan", "e", "How do I set the clock?", "quit"])
    text_processor, _ = _run_chat(monkeypatch, answers)
    output = capsys.readouterr().out

    assert "Please enter cosine or euclidean." in output
    assert text_processor.search_calls[0]["search_mode"] == SearchMode.EUCLIDIAN_DISTANCE


def test_parse_int_rejects_non_integer_strings():
    with pytest.raises(ValueError, match="whole number"):
        parse_int("12.5")


def test_validate_chunk_size_requires_minimum_length():
    with pytest.raises(ValueError, match="at least 10"):
        validate_chunk_size(9)


def test_validate_overlap_requires_chunk_size_greater_than_overlap():
    with pytest.raises(ValueError, match="greater than overlap"):
        validate_overlap(40, 40)


def test_parse_search_mode_accepts_cosine_and_euclidean_aliases():
    assert parse_search_mode("cosine") == SearchMode.COSINE_DISTANCE
    assert parse_search_mode("Euclidean") == SearchMode.EUCLIDIAN_DISTANCE
    assert parse_search_mode("euclidian") == SearchMode.EUCLIDIAN_DISTANCE


def test_parse_search_mode_rejects_unknown_values():
    with pytest.raises(ValueError, match="cosine or euclidean"):
        parse_search_mode("manhattan")
