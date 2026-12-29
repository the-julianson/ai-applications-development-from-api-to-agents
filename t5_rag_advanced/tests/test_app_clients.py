from commons.constants import (
    OPENAI_CHAT_COMPLETIONS_ENDPOINT,
    OPENAI_EMBEDDINGS_ENDPOINT,
    OPENAI_EMBEDDINGS_MODEL,
    OPENAI_TERRA_MODEL,
)
from t5_rag_advanced.app import (
    DB_CONFIG,
    create_chat_client,
    create_embeddings_client,
    create_text_processor,
)
from t5_rag_advanced.chat.chat_completion_client import ChatCompletionClient
from t5_rag_advanced.embeddings.embeddings_client import EmbeddingsClient
from t5_rag_advanced.embeddings.text_processor import TextProcessor


def test_create_embeddings_client_uses_openai_embeddings_settings(monkeypatch):
    monkeypatch.setattr("t5_rag_advanced.app.OPENAI_API_KEY", "test-key")

    client = create_embeddings_client()

    assert isinstance(client, EmbeddingsClient)
    assert client._endpoint == OPENAI_EMBEDDINGS_ENDPOINT
    assert client._model_name == OPENAI_EMBEDDINGS_MODEL
    assert client._api_key == "Bearer test-key"


def test_create_chat_client_uses_openai_chat_settings(monkeypatch):
    monkeypatch.setattr("t5_rag_advanced.app.OPENAI_API_KEY", "test-key")

    client = create_chat_client()

    assert isinstance(client, ChatCompletionClient)
    assert client._endpoint == OPENAI_CHAT_COMPLETIONS_ENDPOINT
    assert client._model_name == OPENAI_TERRA_MODEL
    assert client._api_key == "Bearer test-key"


def test_create_text_processor_uses_pgvector_config_and_shared_embeddings_client(
    monkeypatch,
):
    monkeypatch.setattr("t5_rag_advanced.app.OPENAI_API_KEY", "test-key")
    embeddings_client = create_embeddings_client()

    processor = create_text_processor(embeddings_client)

    assert isinstance(processor, TextProcessor)
    assert processor.embeddings_client is embeddings_client
    assert processor.db_config == DB_CONFIG
    assert processor.db_config["port"] == 5433
    assert processor.db_config["database"] == "vectordb"
