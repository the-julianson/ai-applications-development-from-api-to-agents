import math
import re
from types import SimpleNamespace

import pytest
from langchain_core.embeddings import Embeddings

from t4_rag_fundamentals import app as rag_app


class KeywordEmbeddings(Embeddings):
    """Tiny deterministic embeddings so retrieval tests do not call OpenAI."""

    VOCAB = (
        "clock",
        "eco",
        "odor",
        "odour",
        "smoke",
        "smoking",
        "cooking",
        "minutes",
        "dinosaur",
        "dinosaurs",
        "dialx",
    )

    def _embed(self, text: str) -> list[float]:
        tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
        vector = [1.0 if term in tokens else 0.0 for term in self.VOCAB]
        # Keep unmatched text away from every manual chunk so out-of-domain
        # questions can fail the similarity threshold.
        vector.append(0.0 if any(vector) else 1.0)
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeLLM:
    def __init__(self, answer: str = "Grounded answer from the manual."):
        self.answer = answer
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content=self.answer)


@pytest.fixture
def rag(tmp_path, monkeypatch):
    index_dir = tmp_path / "microwave_faiss_index"
    monkeypatch.setattr(rag_app, "_INDEX_DIR", str(index_dir))
    return rag_app.MicrowaveRAG(
        KeywordEmbeddings(),
        FakeLLM(),
        index_dir=str(index_dir),
    )
