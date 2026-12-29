import os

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
_TASK_DIR = os.path.dirname(os.path.abspath(__file__))
_MANUAL_PATH = os.path.join(_TASK_DIR, "embeddings", "microwave_manual.txt")
_DIMENSIONS = 384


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


def run_console_chat(
    text_processor: TextProcessor,
    completion_client: ChatCompletionClient,
) -> None:
    print("Microwave RAG Assistant")
    print("=" * 100)

    load_context = input("\nLoad context to VectorDB (y/n)? > ").strip()
    if load_context.lower() in {"y", "yes"}:
        text_processor.process_text_file(
            file_name=_MANUAL_PATH,
            chunk_size=300,
            overlap=40,
            dimensions=_DIMENSIONS,
            truncate_table=True,
        )
        print("=" * 100)

    conversation = Conversation()
    conversation.add_message(Message(Role.SYSTEM, SYSTEM_PROMPT))

    while True:
        user_request = input("\n> ").strip()
        if user_request.lower() in {"quit", "exit"}:
            print("Goodbye")
            break
        if not user_request:
            continue

        print(f"{'=' * 100}\nSTEP 1: RETRIEVAL\n{'-' * 100}")
        context_chunks = text_processor.search(
            search_mode=SearchMode.COSINE_DISTANCE,
            user_request=user_request,
            top_k=5,
            score_threshold=0.5,
            dimensions=_DIMENSIONS,
        )

        print(f"\n{'=' * 100}\nSTEP 2: AUGMENTATION\n{'-' * 100}")
        augmented_prompt = USER_PROMPT.format(
            context="\n\n".join(context_chunks),
            query=user_request,
        )
        conversation.add_message(Message(Role.USER, augmented_prompt))
        print(f"Prompt:\n{augmented_prompt}")

        print(f"\n{'=' * 100}\nSTEP 3: GENERATION\n{'-' * 100}")
        ai_message = completion_client.get_completion(conversation.get_messages())
        conversation.add_message(ai_message)
        print(f"RESPONSE:\n{ai_message.content}")
        print("=" * 100)


def main() -> None:
    embeddings_client = create_embeddings_client()
    completion_client = create_chat_client()
    text_processor = create_text_processor(embeddings_client)
    run_console_chat(text_processor, completion_client)


# Run Postgres with pgvector on port 5433 before starting the chat:
#   cd t5_rag_advanced && docker compose up -d
if __name__ == "__main__":
    main()
