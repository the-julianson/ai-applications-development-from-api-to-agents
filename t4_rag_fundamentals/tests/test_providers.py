from types import SimpleNamespace

import pytest

from t4_rag_fundamentals import app as rag_app
from t4_rag_fundamentals import providers


def test_default_selection_keeps_openai_for_embeddings_and_chat():
    selection = providers.ProviderSelection()

    assert selection.embeddings_provider == "openai"
    assert selection.chat_provider == "openai"
    assert selection.resolved_embeddings_model() == "text-embedding-3-small"
    assert selection.resolved_chat_model() == "gpt-5.6-terra"
    assert selection.embeddings_index_id() == "openai__text-embedding-3-small"


def test_index_id_changes_with_embeddings_provider_and_ignores_chat_provider():
    openai_index = providers.ProviderSelection().embeddings_index_id()
    voyage_index = providers.ProviderSelection(
        embeddings_provider="voyage",
        chat_provider="anthropic",
    ).embeddings_index_id()

    assert openai_index != voyage_index
    assert voyage_index == "voyage__voyage-4"
    assert (
        providers.ProviderSelection(chat_provider="anthropic").embeddings_index_id()
        == openai_index
    )


def test_parse_args_accepts_provider_overrides():
    selection = rag_app.parse_args(
        [
            "--embeddings-provider",
            "voyage",
            "--chat-provider",
            "anthropic",
            "--chat-model",
            "claude-haiku-4-5",
        ]
    )

    assert selection.embeddings_provider == "voyage"
    assert selection.chat_provider == "anthropic"
    assert selection.resolved_chat_model() == "claude-haiku-4-5"


def test_unsupported_providers_raise_a_clear_error():
    with pytest.raises(ValueError, match="Unsupported embeddings provider"):
        providers.create_embeddings("gemini")
    with pytest.raises(ValueError, match="Unsupported chat provider"):
        providers.create_chat_model("gemini")


def test_missing_provider_key_raises_without_building_a_client(monkeypatch):
    monkeypatch.setattr(providers, "OPENAI_API_KEY", "")
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        providers.create_embeddings("openai")


def test_create_embeddings_uses_the_openai_factory(monkeypatch):
    captured = {}

    class FakeOpenAIEmbeddings:
        def __init__(self, model, api_key):
            captured["model"] = model
            captured["api_key"] = api_key

    monkeypatch.setattr(providers, "OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setattr(
        "langchain_openai.OpenAIEmbeddings",
        FakeOpenAIEmbeddings,
    )

    embeddings = providers.create_embeddings("openai")

    assert isinstance(embeddings, FakeOpenAIEmbeddings)
    assert captured["model"] == "text-embedding-3-small"


def test_create_chat_model_uses_the_anthropic_factory(monkeypatch):
    captured = {}

    class FakeChatAnthropic:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(providers, "ANTHROPIC_API_KEY", "test-anthropic-key")
    monkeypatch.setattr(
        "langchain_anthropic.ChatAnthropic",
        FakeChatAnthropic,
    )

    chat_model = providers.create_chat_model("anthropic")

    assert isinstance(chat_model, FakeChatAnthropic)
    assert captured["model"] == "claude-haiku-4-5"
    assert captured["temperature"] == 0.0
    assert "anthropic_api_key" in captured


def test_message_text_reads_plain_strings_and_anthropic_text_blocks():
    assert rag_app.message_text("hello") == "hello"
    assert (
        rag_app.message_text(
            [
                {"type": "text", "text": "Grounded "},
                SimpleNamespace(text="answer"),
            ]
        )
        == "Grounded answer"
    )
