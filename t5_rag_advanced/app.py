from commons.constants import (
    OPENAI_API_KEY,
    OPENAI_EMBEDDINGS_ENDPOINT,
    OPENAI_CHAT_COMPLETIONS_ENDPOINT,
    OPENAI_EMBEDDINGS_MODEL,
    OPENAI_TERRA_MODEL,
)
from commons.models.conversation import Conversation
from commons.models.message import Message
from commons.models.role import Role
from t5_rag_advanced.chat.chat_completion_client import ChatCompletionClient
from t5_rag_advanced.embeddings.embeddings_client import EmbeddingsClient
from t5_rag_advanced.embeddings.text_processor import TextProcessor, SearchMode

# The assistant answers microwave questions from retrieved manual excerpts.
# Each user turn is labeled so generation can stay tied to that retrieved text.
SYSTEM_PROMPT = """You are a RAG-powered assistant that answers questions about microwave usage.

## Structure of User message:
- `RAG CONTEXT`: retrieved manual excerpts related to the user request
- `USER QUESTION`: the user's actual question

## Instructions:
- Use `RAG CONTEXT` when answering the `USER QUESTION`.
- Answer only from conversation history and `RAG CONTEXT`.
- Do not answer questions that are unrelated to microwave usage, missing from `RAG CONTEXT`, or outside the conversation history.
- If `RAG CONTEXT` is empty or does not contain the answer, say that you cannot answer from the microwave manual.
"""

USER_PROMPT = """##RAG CONTEXT:
{context}


##USER QUESTION:
{query}"""

DB_CONFIG = {
    "host": "localhost",
    "port": 5433,
    "database": "vectordb",
    "user": "postgres",
    "password": "postgres",
}


def create_embeddings_client() -> EmbeddingsClient:
    return EmbeddingsClient(
        endpoint=OPENAI_EMBEDDINGS_ENDPOINT,
        model_name=OPENAI_EMBEDDINGS_MODEL,
        api_key=OPENAI_API_KEY,
    )


def create_chat_client() -> ChatCompletionClient:
    return ChatCompletionClient(
        endpoint=OPENAI_CHAT_COMPLETIONS_ENDPOINT,
        model_name=OPENAI_TERRA_MODEL,
        api_key=OPENAI_API_KEY,
    )


def create_text_processor(
    embeddings_client: EmbeddingsClient | None = None,
) -> TextProcessor:
    return TextProcessor(
        embeddings_client=embeddings_client or create_embeddings_client(),
        db_config=DB_CONFIG,
    )


# TODO:
# Create method that will run console chat with such steps:
# - get user input from console
# - retrieve context
# - perform augmentation
# - perform generation
# - it should run in `while` loop (since it is console chat)


# TODO:
#  PAY ATTENTION THAT YOU NEED TO RUN Postgres DB ON THE 5433 WITH PGVECTOR EXTENSION!
#  RUN docker-compose.yml
