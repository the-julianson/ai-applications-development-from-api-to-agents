import asyncio
import math
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from commons.constants import OPENAI_EMBEDDINGS_MODEL, OPENAI_LUNA_MODEL
from t6_grounding.t2 import input_vector_based as vector


SAMPLE_USERS = [
    {
        "id": 1,
        "name": "John",
        "surname": "Morrison",
        "email": "john.morrison@example.com",
        "about_me": "My interests include painting, skiing, and hiking.",
    },
    {
        "id": 2,
        "name": "John",
        "surname": "Davis",
        "email": "john.davis@example.com",
        "about_me": "I enjoy photography and movies.",
    },
    {
        "id": 3,
        "name": "David",
        "surname": "Howard",
        "email": "david.howard@example.com",
        "about_me": "I cherish hiking and technology.",
    },
    {
        "id": 4,
        "name": "David",
        "surname": "Perry",
        "email": "david.perry@example.com",
        "about_me": "I have an interest in psychology and camping.",
    },
    {
        "id": 5,
        "name": "Alyssa",
        "surname": "Spencer",
        "email": "alyssa.spencer@example.com",
        "about_me": "I enjoy skiing, literature, and cycling.",
    },
]


class KeywordEmbeddings(Embeddings):
    """Deterministic embeddings so retrieval tests do not call OpenAI."""

    VOCAB = (
        "john",
        "hiking",
        "psychology",
        "painting",
        "photography",
        "skiing",
    )

    def _embed(self, text: str) -> list[float]:
        tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
        values = [1.0 if term in tokens else 0.0 for term in self.VOCAB]
        # Keep unmatched questions away from every user document.
        values.append(0.0 if any(values) else 1.0)
        norm = math.sqrt(sum(value * value for value in values)) or 1.0
        return [value / norm for value in values]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def _documents(users: list[dict] | None = None) -> list[Document]:
    return [
        Document(page_content=vector.format_user_document(user))
        for user in (users or SAMPLE_USERS)
    ]


def _rag_with_users(users: list[dict] | None = None) -> vector.UserRAG:
    rag = vector.UserRAG(KeywordEmbeddings())
    rag.vectorstore = asyncio.run(
        rag._create_vectorstore_with_batching(_documents(users), batch_size=2)
    )
    return rag


def test_format_user_document_keeps_searchable_profile_fields():
    formatted = vector.format_user_document(SAMPLE_USERS[0])

    assert formatted.startswith("User:\n")
    assert "  name: John\n" in formatted
    assert "  email: john.morrison@example.com\n" in formatted
    assert (
        "  about_me: My interests include painting, skiing, and hiking.\n" in formatted
    )
    assert formatted.endswith("\n\n")


def test_system_prompt_requires_answers_from_retrieved_context_only():
    prompt = vector.SYSTEM_PROMPT.lower()

    assert "rag context" in prompt
    assert "user question" in prompt
    assert "only" in prompt
    assert "cannot be answered" in prompt


def test_retrieve_context_returns_john_records_for_a_name_query():
    rag = _rag_with_users()

    context = asyncio.run(rag.retrieve_context("Who is John?", k=5, score=0.1))

    assert "name: John" in context
    assert "Morrison" in context
    assert "Davis" in context
    assert "Alyssa" not in context


def test_retrieve_context_returns_hobby_matches_for_free_text_search():
    rag = _rag_with_users()

    context = asyncio.run(
        rag.retrieve_context(
            "I need user emails that filled with hiking and psychology",
            k=5,
            score=0.1,
        )
    )

    assert "david.howard@example.com" in context
    assert "david.perry@example.com" in context
    assert "hiking" in context.lower()
    assert "psychology" in context.lower()
    assert "alyssa.spencer@example.com" not in context


def test_retrieve_context_returns_empty_when_nothing_passes_the_threshold():
    rag = _rag_with_users()

    context = asyncio.run(
        rag.retrieve_context(
            "Who likes underwater basket weaving on Mars?",
            k=5,
            score=0.1,
        )
    )

    assert context == ""


def test_retrieve_context_honors_top_k_limit():
    rag = _rag_with_users()

    context = asyncio.run(rag.retrieve_context("Who is John?", k=1, score=0.1))

    assert context.count("User:") == 1


def test_retrieve_context_finds_john_who_mentions_painting():
    rag = _rag_with_users()

    context = asyncio.run(
        rag.retrieve_context(
            "Do we have someone with name John that loves painting?",
            k=5,
            score=0.1,
        )
    )

    assert "john.morrison@example.com" in context
    assert "painting" in context.lower()
    assert "alyssa.spencer@example.com" not in context


def test_augment_prompt_places_retrieved_users_before_the_question():
    rag = vector.UserRAG(KeywordEmbeddings())
    context = vector.format_user_document(SAMPLE_USERS[0])

    prompt = rag.augment_prompt("Who is John?", context)

    assert prompt.index("## RAG CONTEXT:") < prompt.index("## USER QUESTION:")
    assert "john.morrison@example.com" in prompt
    assert "Who is John?" in prompt


def test_generate_answer_records_tokens_and_sends_grounded_messages():
    rag = vector.UserRAG(KeywordEmbeddings())
    create = Mock(
        return_value=SimpleNamespace(
            usage=SimpleNamespace(total_tokens=27),
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="John Morrison likes painting.")
                )
            ],
        )
    )
    rag._llm_client.chat.completions.create = create

    answer = rag.generate_answer("augmented prompt")

    assert answer == "John Morrison likes painting."
    assert vector.token_tracker.get_summary()["generation_tokens"] == 27
    assert vector.token_tracker.get_summary()["generation_calls"] == [27]
    kwargs = create.call_args.kwargs
    assert kwargs["model"] == OPENAI_LUNA_MODEL
    assert kwargs["temperature"] == 0.0
    assert kwargs["reasoning_effort"] == "none"
    assert kwargs["messages"] == [
        {"role": "system", "content": vector.SYSTEM_PROMPT},
        {"role": "user", "content": "augmented prompt"},
    ]


def test_generate_answer_defaults_missing_content_to_empty_string():
    rag = vector.UserRAG(KeywordEmbeddings())
    rag._llm_client.chat.completions.create = Mock(
        return_value=SimpleNamespace(
            usage=None,
            choices=[SimpleNamespace(message=SimpleNamespace(content=None))],
        )
    )

    assert rag.generate_answer("augmented prompt") == ""
    assert vector.token_tracker.get_summary()["generation_calls"] == [0]


def test_tracking_embeddings_record_usage_from_the_embeddings_response():
    embeddings = vector.TrackingEmbeddings(
        model=OPENAI_EMBEDDINGS_MODEL,
        api_key="test-key",
        dimensions=384,
    )
    embeddings.client.create = Mock(
        return_value=SimpleNamespace(
            usage=SimpleNamespace(total_tokens=42),
            data=[SimpleNamespace(embedding=[0.1, 0.2, 0.3])],
        )
    )

    vector_values = embeddings.embed_query("Who is John?")

    assert vector_values == [0.1, 0.2, 0.3]
    assert vector.token_tracker.get_summary()["embedding_tokens"] == 42
    assert vector.token_tracker.get_summary()["embedding_calls"] == [42]
    kwargs = embeddings.client.create.call_args.kwargs
    assert kwargs["model"] == OPENAI_EMBEDDINGS_MODEL
    assert kwargs["input"] == ["Who is John?"]
    assert kwargs["dimensions"] == 384


def test_token_tracker_separates_embedding_and_generation_usage():
    tracker = vector.TokenTracker()

    tracker.add_embedding_tokens(120)
    tracker.add_generation_tokens(27)
    tracker.add_embedding_tokens(8)

    assert tracker.get_summary() == {
        "embedding_tokens": 128,
        "generation_tokens": 27,
        "total_tokens": 155,
        "embedding_call_count": 2,
        "generation_call_count": 1,
        "embedding_calls": [120, 8],
        "generation_calls": [27],
    }

    tracker.reset_query()

    assert tracker.get_summary()["embedding_tokens"] == 128
    assert tracker.get_summary()["generation_tokens"] == 0
    assert tracker.get_summary()["generation_calls"] == []


def test_aexit_releases_the_in_memory_store():
    rag = _rag_with_users()

    asyncio.run(rag.__aexit__(None, None, None))

    assert rag.vectorstore is None


def test_main_retrieves_augments_generates_and_prints_token_usage(monkeypatch, capsys):
    answers = iter(["Who is John?", "quit"])
    rag = Mock()
    rag.retrieve_context = AsyncMock(return_value="User:\n  name: John\n")
    rag.augment_prompt = Mock(return_value="augmented")
    rag.generate_answer = Mock(return_value="John Morrison likes painting.")
    rag.__aenter__ = AsyncMock(return_value=rag)
    rag.__aexit__ = AsyncMock(return_value=None)

    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    monkeypatch.setattr(vector, "UserRAG", Mock(return_value=rag))
    monkeypatch.setattr(vector, "TrackingEmbeddings", Mock())

    asyncio.run(vector.main())

    output = capsys.readouterr().out
    rag.retrieve_context.assert_awaited_once_with("Who is John?")
    rag.augment_prompt.assert_called_once_with("Who is John?", "User:\n  name: John\n")
    rag.generate_answer.assert_called_once_with("augmented")
    assert "John Morrison likes painting." in output
    assert "=== Performance ===" in output
    assert "Generation tokens:" in output


@pytest.mark.live
def test_live_hobby_search_retrieves_matching_users_and_records_tokens():
    embeddings = vector.TrackingEmbeddings(
        model=OPENAI_EMBEDDINGS_MODEL,
        api_key=vector.OPENAI_API_KEY,
        dimensions=384,
    )
    rag = vector.UserRAG(embeddings)
    rag.vectorstore = asyncio.run(
        rag._create_vectorstore_with_batching(_documents(), batch_size=3)
    )

    context = asyncio.run(
        rag.retrieve_context(
            "I need user emails that filled with hiking and psychology",
            k=3,
            score=0.1,
        )
    )
    summary = vector.token_tracker.get_summary()

    assert "david.howard@example.com" in context
    assert "david.perry@example.com" in context
    assert summary["embedding_tokens"] > 0
    assert summary["embedding_call_count"] >= 2


@pytest.mark.live
def test_live_generate_answer_uses_retrieved_context_and_records_tokens():
    rag = vector.UserRAG(KeywordEmbeddings())
    context = vector.format_user_document(SAMPLE_USERS[0])
    prompt = rag.augment_prompt(
        "What is John Morrison's email? Answer with the email only.",
        context,
    )

    answer = rag.generate_answer(prompt)
    summary = vector.token_tracker.get_summary()

    assert "john.morrison@example.com" in answer.lower()
    assert summary["generation_call_count"] == 1
    assert summary["generation_tokens"] > 0


@pytest.mark.live
def test_live_unrelated_query_retrieves_nothing_above_the_threshold():
    embeddings = vector.TrackingEmbeddings(
        model=OPENAI_EMBEDDINGS_MODEL,
        api_key=vector.OPENAI_API_KEY,
        dimensions=384,
    )
    rag = vector.UserRAG(embeddings)
    rag.vectorstore = asyncio.run(
        rag._create_vectorstore_with_batching(_documents(), batch_size=5)
    )

    context = asyncio.run(
        rag.retrieve_context(
            "Who likes underwater basket weaving on Mars?",
            k=5,
            score=0.1,
        )
    )

    assert context == ""
    assert vector.token_tracker.get_summary()["embedding_tokens"] > 0
