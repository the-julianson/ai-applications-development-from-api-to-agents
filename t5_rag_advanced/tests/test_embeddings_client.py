from types import SimpleNamespace

import pytest

from t5_rag_advanced.embeddings.embeddings_client import EmbeddingsClient


def test_get_embeddings_posts_model_dimensions_and_returns_indexed_vectors(monkeypatch):
    captured = {}

    def fake_post(url, headers, json, timeout):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        return SimpleNamespace(
            status_code=200,
            json=lambda: {
                "data": [
                    {"index": 0, "embedding": [0.1, 0.2]},
                    {"index": 1, "embedding": [0.3, 0.4]},
                ]
            },
            text="",
        )

    monkeypatch.setattr(
        "t5_rag_advanced.embeddings.embeddings_client.requests.post",
        fake_post,
    )

    client = EmbeddingsClient(
        endpoint="https://api.openai.com/v1/embeddings",
        model_name="text-embedding-3-small",
        api_key="test-key",
    )
    result = client.get_embeddings(
        ["clock setup", "eco mode"],
        dimensions=384,
    )

    assert captured["url"] == "https://api.openai.com/v1/embeddings"
    assert captured["json"] == {
        "input": ["clock setup", "eco mode"],
        "model": "text-embedding-3-small",
        "dimensions": 384,
    }
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert result == {
        0: [0.1, 0.2],
        1: [0.3, 0.4],
    }


def test_get_embeddings_accepts_a_single_string(monkeypatch):
    def fake_post(url, headers, json, timeout):
        assert json["input"] == ["only one chunk"]
        return SimpleNamespace(
            status_code=200,
            json=lambda: {"data": [{"index": 0, "embedding": [0.5, 0.6]}]},
            text="",
        )

    monkeypatch.setattr(
        "t5_rag_advanced.embeddings.embeddings_client.requests.post",
        fake_post,
    )

    client = EmbeddingsClient(
        endpoint="https://api.openai.com/v1/embeddings",
        model_name="text-embedding-3-small",
        api_key="test-key",
    )

    assert client.get_embeddings("only one chunk", dimensions=384) == {0: [0.5, 0.6]}


def test_get_embeddings_raises_on_http_error(monkeypatch):
    def fake_post(url, headers, json, timeout):
        return SimpleNamespace(status_code=401, json=lambda: {}, text="unauthorized")

    monkeypatch.setattr(
        "t5_rag_advanced.embeddings.embeddings_client.requests.post",
        fake_post,
    )

    client = EmbeddingsClient(
        endpoint="https://api.openai.com/v1/embeddings",
        model_name="text-embedding-3-small",
        api_key="test-key",
    )

    with pytest.raises(Exception, match="HTTP 401"):
        client.get_embeddings("clock setup", dimensions=384)
