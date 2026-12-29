from commons.models.message import Message
from commons.models.role import Role
from t5_rag_advanced.app import USER_PROMPT, run_console_chat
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


def test_console_chat_loads_context_then_retrieves_augments_and_generates(monkeypatch):
    answers = iter(["y", "How do I set the clock?", "quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))

    text_processor = FakeTextProcessor()
    chat_client = FakeChatClient()
    run_console_chat(text_processor, chat_client)

    assert len(text_processor.process_calls) == 1
    assert text_processor.process_calls[0]["chunk_size"] == 300
    assert text_processor.process_calls[0]["overlap"] == 40
    assert text_processor.process_calls[0]["dimensions"] == 384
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


def test_console_chat_can_skip_loading_context(monkeypatch):
    answers = iter(["n", "quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))

    text_processor = FakeTextProcessor()
    chat_client = FakeChatClient()
    run_console_chat(text_processor, chat_client)

    assert text_processor.process_calls == []
    assert text_processor.search_calls == []
    assert chat_client.calls == []
