"""Provider factories for Task 4 RAG.

The RAG pipeline depends on LangChain's shared interfaces:
- embeddings expose embed_documents() / embed_query()
- chat models expose invoke(messages)

A future UI can swap providers by calling these factories. Each embeddings
provider keeps its own FAISS index, because vectors from different models are
not comparable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import SecretStr

from commons.constants import (
    ANTHROPIC_API_KEY,
    ANTHROPIC_HAIKU_MODEL,
    OPENAI_API_KEY,
    OPENAI_EMBEDDINGS_MODEL,
    OPENAI_TERRA_MODEL,
    VOYAGE_API_KEY,
    VOYAGE_EMBEDDINGS_MODEL,
)

EMBEDDINGS_PROVIDERS = ("openai", "voyage")
CHAT_PROVIDERS = ("openai", "anthropic")

_DEFAULT_EMBEDDINGS_MODELS = {
    "openai": OPENAI_EMBEDDINGS_MODEL,
    "voyage": VOYAGE_EMBEDDINGS_MODEL,
}
_DEFAULT_CHAT_MODELS = {
    "openai": OPENAI_TERRA_MODEL,
    "anthropic": ANTHROPIC_HAIKU_MODEL,
}


@dataclass(frozen=True)
class ProviderSelection:
    embeddings_provider: str = "openai"
    embeddings_model: str | None = None
    chat_provider: str = "openai"
    chat_model: str | None = None

    def resolved_embeddings_model(self) -> str:
        return (
            self.embeddings_model
            or _DEFAULT_EMBEDDINGS_MODELS[self.embeddings_provider]
        )

    def resolved_chat_model(self) -> str:
        return self.chat_model or _DEFAULT_CHAT_MODELS[self.chat_provider]

    def embeddings_index_id(self) -> str:
        model = self.resolved_embeddings_model().replace("/", "_")
        return f"{self.embeddings_provider}__{model}"


def _require_key(name: str, value: str) -> str:
    if not value:
        raise ValueError(f"{name} is required for the selected provider")
    return value


def create_embeddings(
    provider: str = "openai",
    model: str | None = None,
) -> Embeddings:
    provider = provider.lower()
    if provider not in EMBEDDINGS_PROVIDERS:
        supported = ", ".join(EMBEDDINGS_PROVIDERS)
        raise ValueError(
            f"Unsupported embeddings provider {provider!r}. Use one of: {supported}"
        )

    resolved_model = model or _DEFAULT_EMBEDDINGS_MODELS[provider]
    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=resolved_model,
            api_key=SecretStr(_require_key("OPENAI_API_KEY", OPENAI_API_KEY)),
        )

    from langchain_voyageai import VoyageAIEmbeddings

    return VoyageAIEmbeddings(
        model=resolved_model,
        voyage_api_key=_require_key("VOYAGE_API_KEY", VOYAGE_API_KEY),
    )


def create_chat_model(
    provider: str = "openai",
    model: str | None = None,
) -> BaseChatModel:
    provider = provider.lower()
    if provider not in CHAT_PROVIDERS:
        supported = ", ".join(CHAT_PROVIDERS)
        raise ValueError(
            f"Unsupported chat provider {provider!r}. Use one of: {supported}"
        )

    resolved_model = model or _DEFAULT_CHAT_MODELS[provider]
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            temperature=0.0,
            reasoning_effort="none",
            model=resolved_model,
            api_key=SecretStr(_require_key("OPENAI_API_KEY", OPENAI_API_KEY)),
        )

    from langchain_anthropic import ChatAnthropic

    kwargs = {
        "model": resolved_model,
        "anthropic_api_key": SecretStr(
            _require_key("ANTHROPIC_API_KEY", ANTHROPIC_API_KEY)
        ),
    }
    # Newer Claude models reject a non-default temperature. Haiku 4.5 still accepts it.
    if "haiku" in resolved_model:
        kwargs["temperature"] = 0.0
    return ChatAnthropic(**kwargs)


def create_rag_clients(
    selection: ProviderSelection,
) -> tuple[Embeddings, BaseChatModel]:
    embeddings = create_embeddings(
        selection.embeddings_provider,
        selection.resolved_embeddings_model(),
    )
    chat_model = create_chat_model(
        selection.chat_provider,
        selection.resolved_chat_model(),
    )
    return embeddings, chat_model


def index_dir_for(base_dir: str, selection: ProviderSelection) -> str:
    return os.path.join(base_dir, selection.embeddings_index_id())
