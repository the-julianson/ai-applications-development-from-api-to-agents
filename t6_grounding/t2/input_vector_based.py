import asyncio
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from openai import OpenAI

from commons.constants import OPENAI_API_KEY, OPENAI_EMBEDDINGS_MODEL, OPENAI_LUNA_MODEL
from t6_grounding.user_service_client import UserServiceClient

# Answer only from the users retrieved by vector similarity search.
SYSTEM_PROMPT = """You are a RAG-powered assistant that answers questions about user information.

## Structure of User message:
- `RAG CONTEXT`: retrieved user records relevant to the query
- `USER QUESTION`: the user's actual question

## Instructions:
- Use `RAG CONTEXT` when answering the `USER QUESTION`.
- Answer ONLY based on conversation history and `RAG CONTEXT`.
- If no relevant information exists in `RAG CONTEXT`, state that the question cannot be answered.
"""

USER_PROMPT = """## RAG CONTEXT:
{context}

## USER QUESTION:
{query}"""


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


def format_user_document(user: dict[str, Any]) -> str:
    context_str = "User:\n"
    for key, value in user.items():
        context_str += f"  {key}: {value}\n"
    context_str += "\n"
    return context_str


class UserRAG:
    def __init__(self, embeddings: OpenAIEmbeddings):
        self.embeddings = embeddings
        self._llm_client = OpenAI(api_key=OPENAI_API_KEY)
        self.vectorstore = None

    async def __aenter__(self):
        print("🔎 Loading all users...")
        users = UserServiceClient().get_all_users()

        print(f"Formatting {len(users)} user documents...")
        documents = [
            Document(page_content=format_user_document(user)) for user in users
        ]

        print(
            f"↗️ Creating embeddings and vectorstore for {len(documents)} documents..."
        )
        self.vectorstore = await self._create_vectorstore_with_batching(
            documents, batch_size=100
        )
        print("✅ Vectorstore is ready.")
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        # Drop the in-memory FAISS index when the query loop ends.
        if self.vectorstore is not None:
            print("Closing vectorstore...")
            self.vectorstore = None
            print("✅ Vectorstore closed.")
        if exc_type is not None:
            print(f"UserRAG stopped because of {exc_type.__name__}: {exc_val}")

    async def _create_vectorstore_with_batching(
        self, documents: list[Document], batch_size: int = 100
    ):
        batches = [
            documents[i : i + batch_size] for i in range(0, len(documents), batch_size)
        ]
        batch_tasks = [
            FAISS.afrom_documents(batch, self.embeddings) for batch in batches
        ]
        batch_results = await asyncio.gather(*batch_tasks, return_exceptions=True)

        final_vectorstore = None
        for batch_vectorstore in batch_results:
            # gather(..., return_exceptions=True) can return Exception objects.
            if isinstance(batch_vectorstore, Exception):
                print(f"Batch failed to process: {batch_vectorstore}")
                continue
            if final_vectorstore is None:
                final_vectorstore = batch_vectorstore
            else:
                final_vectorstore.merge_from(batch_vectorstore)

        if final_vectorstore is None:
            raise Exception("All batches failed to process")

        return final_vectorstore

    async def retrieve_context(
        self, query: str, k: int = 10, score: float = 0.1
    ) -> str:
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

    def generate_answer(self, augmented_prompt: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": augmented_prompt},
        ]
        response = self._llm_client.chat.completions.create(
            model=OPENAI_LUNA_MODEL,
            temperature=0.0,
            reasoning_effort="none",
            messages=messages,
        )
        total_tokens = response.usage.total_tokens if response.usage else 0
        token_tracker.add_generation_tokens(total_tokens)
        print(f"Generation tokens used: {total_tokens}")
        return response.choices[0].message.content or ""


async def main():
    embeddings = TrackingEmbeddings(
        model=OPENAI_EMBEDDINGS_MODEL,
        api_key=OPENAI_API_KEY,
        dimensions=384,
    )

    async with UserRAG(embeddings) as rag:
        startup = token_tracker.get_summary()
        print(
            "Startup embedding tokens: "
            f"{startup['embedding_tokens']} "
            f"across {startup['embedding_call_count']} calls"
        )
        print("Query samples:")
        print(" - I need user emails that filled with hiking and psychology")
        print(" - Who is John?")
        while True:
            user_question = input("> ").strip()
            if user_question.lower() in ["quit", "exit"]:
                break

            token_tracker.reset_query()
            query_embedding_before = token_tracker.embedding_tokens

            context = await rag.retrieve_context(user_question)
            augmented_prompt = rag.augment_prompt(user_question, context)
            answer = rag.generate_answer(augmented_prompt)
            print(answer)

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

# The problems with Vector based Grounding approach are:
#   - In current solution we fetched all users once, prepared Vector store (Embed takes money) but we didn't play
#     around the point that new users added and deleted every 5 minutes. (Actually, it can be fixed, we can create once
#     Vector store and with new request we will fetch all the users, compare new and deleted with version in Vector
#     store and delete the data about deleted users and add new users).
#   - Limit with top_k (we can set up to 100, but what if the real number of similarity search 100+?)
#   - With some requests works not so perfectly. (Here we can play and add extra chain with LLM that will refactor the
#     user question in a way that will help for Vector search, but it is also not okay in the point that we have
#     changed original user question).
#   - Need to play with balance between top_k and score_threshold
# Benefits are:
#   - Similarity search by context
#   - Any input can be used for search
#   - Costs reduce
