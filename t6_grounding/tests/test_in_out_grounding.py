import asyncio
import math
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.embeddings import Embeddings

from commons.constants import OPENAI_LUNA_MODEL
from t6_grounding.t3 import in_out_grounding as wizard_mod


SAMPLE_USERS = [
    {
        "id": 1,
        "name": "John",
        "surname": "Morrison",
        "email": "john.morrison@example.com",
        "about_me": "My interests include painting, skiing, and hiking.",
        "phone": "555-0100",
    },
    {
        "id": 2,
        "name": "David",
        "surname": "Howard",
        "email": "david.howard@example.com",
        "about_me": "I cherish hiking and technology.",
        "phone": "555-0101",
    },
    {
        "id": 3,
        "name": "David",
        "surname": "Perry",
        "email": "david.perry@example.com",
        "about_me": "I have an interest in psychology and camping.",
        "phone": "555-0102",
    },
    {
        "id": 4,
        "name": "Alyssa",
        "surname": "Spencer",
        "email": "alyssa.spencer@example.com",
        "about_me": "I enjoy skiing, literature, and cycling.",
        "phone": "555-0103",
    },
]


class KeywordEmbeddings(Embeddings):
    VOCAB = ("hiking", "psychology", "painting", "skiing", "camping", "mountains")

    def _embed(self, text: str) -> list[float]:
        tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
        values = [1.0 if term in tokens else 0.0 for term in self.VOCAB]
        values.append(0.0 if any(values) else 1.0)
        norm = math.sqrt(sum(value * value for value in values)) or 1.0
        return [value / norm for value in values]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeUserClient:
    def __init__(self, users: list[dict]):
        self.users = {user["id"]: dict(user) for user in users}

    def get_all_users(self) -> list[dict]:
        return [dict(user) for user in self.users.values()]

    async def get_user(self, id: int) -> dict:
        if id not in self.users:
            raise Exception(f"HTTP 404: user {id} not found")
        return dict(self.users[id])


def _wizard(tmp_path, users: list[dict] | None = None) -> wizard_mod.HobbiesWizard:
    client = FakeUserClient(users or SAMPLE_USERS)
    app = wizard_mod.HobbiesWizard(
        KeywordEmbeddings(),
        persist_directory=tmp_path / "chroma",
        user_client=client,
    )
    asyncio.run(app.__aenter__())
    return app


def test_format_user_document_embeds_only_id_and_about_me():
    document = wizard_mod.format_user_document(SAMPLE_USERS[0])

    assert document.id == "1"
    assert document.page_content == (
        "User id: 1\nabout_me: My interests include painting, skiing, and hiking."
    )
    assert "email" not in document.page_content
    assert "phone" not in document.page_content
    assert document.metadata == {"user_id": 1}


def test_cold_start_indexes_current_users(tmp_path):
    app = _wizard(tmp_path)

    assert app._stored_ids() == {"1", "2", "3", "4"}


def test_sync_vectorstore_adds_new_users_and_deletes_removed_users(tmp_path):
    app = _wizard(tmp_path)
    app.user_client.users.pop(4)
    app.user_client.users[5] = {
        "id": 5,
        "name": "Maya",
        "about_me": "I love hiking in the mountains.",
    }

    asyncio.run(app.sync_vectorstore())

    assert app._stored_ids() == {"1", "2", "3", "5"}


def test_retrieve_context_returns_hobby_matches_without_full_profiles(tmp_path):
    app = _wizard(tmp_path)

    context = asyncio.run(
        app.retrieve_context("I need people who love hiking", k=4, score=0.1)
    )

    assert "about_me: My interests include painting, skiing, and hiking." in context
    assert "about_me: I cherish hiking and technology." in context
    assert "john.morrison@example.com" not in context
    assert "Alyssa" not in context


def test_retrieve_context_returns_empty_when_nothing_matches(tmp_path):
    app = _wizard(tmp_path)

    context = asyncio.run(
        app.retrieve_context(
            "Who likes underwater basket weaving on Mars?",
            k=4,
            score=0.1,
        )
    )

    assert context == ""


def test_extract_hobbies_records_tokens_and_groups_ids():
    app = wizard_mod.HobbiesWizard(KeywordEmbeddings(), persist_directory=None)
    parse = Mock(
        return_value=SimpleNamespace(
            usage=SimpleNamespace(total_tokens=31),
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        parsed=wizard_mod.HobbyExtraction(
                            groups=[
                                wizard_mod.HobbyGroup(hobby="hiking", user_ids=[1, 2]),
                                wizard_mod.HobbyGroup(hobby="psychology", user_ids=[3]),
                            ]
                        )
                    )
                )
            ],
        )
    )
    app._llm_client.beta.chat.completions.parse = parse

    grouped = app.extract_hobbies("augmented prompt")

    assert grouped == {"hiking": [1, 2], "psychology": [3]}
    assert wizard_mod.token_tracker.get_summary()["generation_tokens"] == 31
    kwargs = parse.call_args.kwargs
    assert kwargs["model"] == OPENAI_LUNA_MODEL
    assert kwargs["temperature"] == 0.0
    assert kwargs["reasoning_effort"] == "none"
    assert kwargs["response_format"] is wizard_mod.HobbyExtraction
    assert kwargs["messages"][0]["content"] == wizard_mod.SYSTEM_PROMPT
    assert kwargs["messages"][1]["content"] == "augmented prompt"


def test_ground_output_fetches_live_users_and_drops_missing_ids():
    client = FakeUserClient(SAMPLE_USERS)
    app = wizard_mod.HobbiesWizard(
        KeywordEmbeddings(), persist_directory=None, user_client=client
    )

    grounded = asyncio.run(app.ground_output({"hiking": [1, 99], "psychology": [3]}))

    assert [user["id"] for user in grounded["hiking"]] == [1]
    assert grounded["hiking"][0]["email"] == "john.morrison@example.com"
    assert [user["id"] for user in grounded["psychology"]] == [3]
    assert 99 not in [user["id"] for user in grounded["hiking"]]


def test_main_prints_grounded_json_and_token_usage(monkeypatch, capsys):
    answers = iter(["I need people who love hiking", "quit"])
    app = Mock()
    app.retrieve_context = AsyncMock(return_value="User id: 1\nabout_me: hiking")
    app.augment_prompt = Mock(return_value="augmented")
    app.extract_hobbies = Mock(return_value={"hiking": [1]})
    app.ground_output = AsyncMock(
        return_value={"hiking": [{"id": 1, "email": "john.morrison@example.com"}]}
    )
    app.__aenter__ = AsyncMock(return_value=app)
    app.__aexit__ = AsyncMock(return_value=None)

    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    monkeypatch.setattr(wizard_mod, "HobbiesWizard", Mock(return_value=app))
    monkeypatch.setattr(wizard_mod, "TrackingEmbeddings", Mock())

    asyncio.run(wizard_mod.main())

    output = capsys.readouterr().out
    app.retrieve_context.assert_awaited_once_with("I need people who love hiking")
    app.extract_hobbies.assert_called_once_with("augmented")
    app.ground_output.assert_awaited_once_with({"hiking": [1]})
    assert '"email": "john.morrison@example.com"' in output
    assert "=== Performance ===" in output


@pytest.mark.live
def test_live_hobby_search_syncs_retrieves_and_records_embedding_tokens(tmp_path):
    embeddings = wizard_mod.TrackingEmbeddings(
        model=wizard_mod.OPENAI_EMBEDDINGS_MODEL,
        api_key=wizard_mod.OPENAI_API_KEY,
        dimensions=384,
    )
    app = wizard_mod.HobbiesWizard(
        embeddings,
        persist_directory=tmp_path / "chroma",
        user_client=FakeUserClient(SAMPLE_USERS),
    )
    asyncio.run(app.__aenter__())

    context = asyncio.run(
        app.retrieve_context("I need people who love hiking", k=4, score=0.1)
    )

    assert "hiking" in context.lower()
    assert wizard_mod.token_tracker.get_summary()["embedding_tokens"] > 0


@pytest.mark.live
def test_live_extract_hobbies_returns_ids_from_retrieved_context():
    app = wizard_mod.HobbiesWizard(KeywordEmbeddings(), persist_directory=None)
    context = "\n\n".join(
        wizard_mod.format_user_document(user).page_content for user in SAMPLE_USERS[:2]
    )
    prompt = app.augment_prompt("Who loves hiking? Return only matching IDs.", context)

    grouped = app.extract_hobbies(prompt)

    hiking_ids = {user_id for ids in grouped.values() for user_id in ids}
    assert 1 in hiking_ids or 2 in hiking_ids
    assert wizard_mod.token_tracker.get_summary()["generation_tokens"] > 0
