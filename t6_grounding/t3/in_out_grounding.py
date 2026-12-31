import asyncio
import json
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from openai import OpenAI
from pydantic import BaseModel, Field

from commons.constants import (
    OPENAI_API_KEY,
    OPENAI_EMBEDDINGS_MODEL,
    OPENAI_LUNA_MODEL,
)
from t6_grounding.user_service_client import UserServiceClient

# HOBBIES SEARCHING WIZARD
# Search users by hobbies in about_me, then return live full profiles grouped by hobby.
# Embed only user id and about_me. Keep the Chroma store in sync with the User Service
# on each request: delete removed users and embed only newly added users.
# The LLM extracts hobby -> user IDs. Output grounding then fetches each live profile
# and drops IDs that no longer exist.

BATCH_SIZE = 100
RETRIEVAL_K = 20
SCORE_THRESHOLD = 0.1
COLLECTION_NAME = "users_about_me"
PERSIST_DIRECTORY = Path(__file__).resolve().parent / "chroma_users"

SYSTEM_PROMPT = """You extract hobbies and matching user IDs from retrieved user profiles.

## Structure of User message:
- `RAG CONTEXT`: retrieved users with only `id` and `about_me`
- `USER QUESTION`: the hobby search request

## Instructions:
- Use only `RAG CONTEXT`. Do not invent users or hobbies that are not supported by the retrieved profiles.
- Group matching user IDs by the hobby named in each profile.
- Include a user only when `about_me` supports that hobby.
- If nobody matches, return an empty `groups` list.
"""

USER_PROMPT = """## RAG CONTEXT:
{context}

## USER QUESTION:
{query}"""


class HobbyGroup(BaseModel):
    hobby: str = Field(description="Hobby name supported by the retrieved profiles")
    user_ids: list[int] = Field(
        description="IDs of retrieved users whose about_me supports this hobby"
    )


class HobbyExtraction(BaseModel):
    groups: list[HobbyGroup] = Field(
        description="Users grouped by hobby", default_factory=list
    )


class TokenTracker:
    def __init__(self):
        self.embedding_tokens = 0
        self.generation_tokens = 0
        self.embedding_calls = []
        self.generation_calls = []

    def add_embedding_tokens(self, tokens: int):
        self.embedding_tokens += tokens
        self.embedding_calls.append(tokens)

    def add_generation_tokens(self, tokens: int):
        self.generation_tokens += tokens
        self.generation_calls.append(tokens)

    def reset_query(self):
        self.generation_tokens = 0
        self.generation_calls = []

    def get_summary(self) -> dict:
        return {
            "embedding_tokens": self.embedding_tokens,
            "generation_tokens": self.generation_tokens,
            "total_tokens": self.embedding_tokens + self.generation_tokens,
            "embedding_call_count": len(self.embedding_calls),
            "generation_call_count": len(self.generation_calls),
            "embedding_calls": self.embedding_calls,
            "generation_calls": self.generation_calls,
        }


token_tracker = TokenTracker()


class TrackingEmbeddings(OpenAIEmbeddings):
    def _record_usage(self, response) -> None:
        tokens = response.usage.total_tokens if response.usage else 0
        token_tracker.add_embedding_tokens(tokens)
        print(f"Embedding tokens used: {tokens}")

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        kwargs = {"input": texts, "model": self.model}
        if self.dimensions is not None:
            kwargs["dimensions"] = self.dimensions
        response = self.client.create(**kwargs)
        self._record_usage(response)
        return [item.embedding for item in response.data]

    async def _aembed_texts(self, texts: list[str]) -> list[list[float]]:
        kwargs = {"input": texts, "model": self.model}
        if self.dimensions is not None:
            kwargs["dimensions"] = self.dimensions
        response = await self.async_client.create(**kwargs)
        self._record_usage(response)
        return [item.embedding for item in response.data]

    def embed_documents(
        self, texts: list[str], chunk_size: int | None = None, **kwargs: Any
    ) -> list[list[float]]:
        return self._embed_texts(texts)

    async def aembed_documents(
        self, texts: list[str], chunk_size: int | None = None, **kwargs: Any
    ) -> list[list[float]]:
        return await self._aembed_texts(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed_texts([text])[0]

    async def aembed_query(self, text: str) -> list[float]:
        return (await self._aembed_texts([text]))[0]


def format_user_document(user: dict[str, Any]) -> Document:
    user_id = user["id"]
    about_me = user.get("about_me") or ""
    return Document(
        id=str(user_id),
        page_content=f"User id: {user_id}\nabout_me: {about_me}",
        metadata={"user_id": user_id},
    )


class HobbiesWizard:
    def __init__(
        self,
        embeddings: OpenAIEmbeddings,
        persist_directory: str | Path | None = PERSIST_DIRECTORY,
        user_client: UserServiceClient | None = None,
    ):
        self.embeddings = embeddings
        self.persist_directory = (
            str(persist_directory) if persist_directory is not None else None
        )
        self.user_client = user_client or UserServiceClient()
        self._llm_client = OpenAI(api_key=OPENAI_API_KEY)
        self.vectorstore: Chroma | None = None

    async def __aenter__(self):
        print("Opening Chroma vector store...")
        self.vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory,
        )
        stored_ids = self._stored_ids()
        if not stored_ids:
            print("Cold start: loading all users...")
            users = self.user_client.get_all_users()
            await self._add_users(users)
        print("Vector store is ready.")
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self.vectorstore = None
        if exc_type is not None:
            print(f"HobbiesWizard stopped because of {exc_type.__name__}: {exc_val}")

    def _stored_ids(self) -> set[str]:
        if self.vectorstore is None:
            return set()
        return set(self.vectorstore.get().get("ids") or [])

    async def _add_users(self, users: list[dict[str, Any]]) -> None:
        if not users or self.vectorstore is None:
            return

        documents = [format_user_document(user) for user in users]
        for start in range(0, len(documents), BATCH_SIZE):
            batch = documents[start : start + BATCH_SIZE]
            await self.vectorstore.aadd_documents(
                batch, ids=[document.id for document in batch]
            )

    async def sync_vectorstore(self) -> None:
        print("Syncing vector store with User Service...")
        live_users = self.user_client.get_all_users()
        live_ids = {str(user["id"]) for user in live_users}
        stored_ids = self._stored_ids()

        deleted_ids = sorted(stored_ids - live_ids)
        new_users = [user for user in live_users if str(user["id"]) not in stored_ids]

        if deleted_ids and self.vectorstore is not None:
            self.vectorstore.delete(ids=deleted_ids)
            print(f"Deleted {len(deleted_ids)} users from the vector store.")
        if new_users:
            await self._add_users(new_users)
            print(f"Added {len(new_users)} new users to the vector store.")
        if not deleted_ids and not new_users:
            print("Vector store is already up to date.")

    async def retrieve_context(
        self, query: str, k: int = RETRIEVAL_K, score: float = SCORE_THRESHOLD
    ) -> str:
        await self.sync_vectorstore()
        print("Retrieving context...")
        relevant_docs = self.vectorstore.similarity_search_with_relevance_scores(
            query, k=k, score_threshold=score
        )

        context_parts = []
        for doc, relevance_score in relevant_docs:
            context_parts.append(doc.page_content)
            print(f"Retrieved (Score: {relevance_score:.3f}): {doc.page_content}")
        print(f"{'=' * 100}\n")
        return "\n\n".join(context_parts)

    def augment_prompt(self, query: str, context: str) -> str:
        return USER_PROMPT.format(context=context, query=query)

    def extract_hobbies(self, augmented_prompt: str) -> dict[str, list[int]]:
        response = self._llm_client.beta.chat.completions.parse(
            model=OPENAI_LUNA_MODEL,
            temperature=0.0,
            reasoning_effort="none",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": augmented_prompt},
            ],
            response_format=HobbyExtraction,
        )
        total_tokens = response.usage.total_tokens if response.usage else 0
        token_tracker.add_generation_tokens(total_tokens)
        print(f"Generation tokens used: {total_tokens}")

        parsed: HobbyExtraction | None = response.choices[0].message.parsed
        if parsed is None:
            return {}

        grouped: dict[str, list[int]] = {}
        for group in parsed.groups:
            hobby = group.hobby.strip()
            if not hobby:
                continue
            grouped.setdefault(hobby, [])
            for user_id in group.user_ids:
                if user_id not in grouped[hobby]:
                    grouped[hobby].append(user_id)
        return grouped

    async def ground_output(
        self, hobby_ids: dict[str, list[int]]
    ) -> dict[str, list[dict[str, Any]]]:
        grounded: dict[str, list[dict[str, Any]]] = {}
        for hobby, user_ids in hobby_ids.items():
            users = []
            for user_id in user_ids:
                try:
                    users.append(await self.user_client.get_user(user_id))
                except Exception as error:
                    print(f"Skipping user id {user_id}: {error}")
            if users:
                grounded[hobby] = users
        return grounded


async def main():
    embeddings = TrackingEmbeddings(
        model=OPENAI_EMBEDDINGS_MODEL,
        api_key=OPENAI_API_KEY,
        dimensions=384,
    )

    async with HobbiesWizard(embeddings) as wizard:
        print("Query samples:")
        print(" - I need people who love to go to mountains")
        print(" - I need user emails that filled with hiking and psychology")
        while True:
            user_question = input("> ").strip()
            if user_question.lower() in ["quit", "exit"]:
                break

            token_tracker.reset_query()
            query_embedding_before = token_tracker.embedding_tokens

            context = await wizard.retrieve_context(user_question)
            if not context:
                print("{}")
            else:
                augmented_prompt = wizard.augment_prompt(user_question, context)
                hobby_ids = wizard.extract_hobbies(augmented_prompt)
                grounded = await wizard.ground_output(hobby_ids)
                print(json.dumps(grounded, indent=2))

            summary = token_tracker.get_summary()
            query_embedding_tokens = (
                summary["embedding_tokens"] - query_embedding_before
            )
            print("\n=== Performance ===")
            print(f"Query embedding tokens: {query_embedding_tokens}")
            print(f"Generation tokens: {summary['generation_tokens']}")
            print(
                "Total tokens this query: "
                f"{query_embedding_tokens + summary['generation_tokens']}"
            )


if __name__ == "__main__":
    asyncio.run(main())
