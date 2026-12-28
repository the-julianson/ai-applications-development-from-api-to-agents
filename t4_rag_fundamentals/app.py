import argparse
import os
from typing import Protocol

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.vectorstores import VectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from t4_rag_fundamentals.providers import (
    CHAT_PROVIDERS,
    EMBEDDINGS_PROVIDERS,
    ProviderSelection,
    create_rag_clients,
    index_dir_for,
)

_TASK_DIR = os.path.dirname(os.path.abspath(__file__))
_MANUAL_PATH = os.path.join(_TASK_DIR, "microwave_manual.txt")
_INDEX_DIR = os.path.join(_TASK_DIR, "microwave_faiss_index")

# The model is a microwave-manual assistant. Each user turn has two labeled
# blocks so generation can stay tied to retrieved text instead of model memory.
_SYSTEM_PROMPT = """You are a microwave-manual assistant. Answer questions about this microwave using only the retrieved manual excerpts.

## Structure of User message:
- `RAG CONTEXT`: information retrieved on the Retrieval step based on the user request
- `USER QUESTION`: the user's actual question

## Instructions:
- Use only information from the conversation and from `RAG CONTEXT`.
- Do not answer questions that are not in the conversation or not present in `RAG CONTEXT`.
- If `RAG CONTEXT` is empty or does not contain the answer, say that you cannot answer from the microwave manual.
"""

_USER_PROMPT = """##RAG CONTEXT:
{context}


##USER QUESTION:
{query}"""


class ChatClient(Protocol):
    def invoke(self, messages: list) -> object: ...


def message_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif hasattr(block, "text"):
                parts.append(str(block.text))
        return "".join(parts)
    return str(content)


class MicrowaveRAG:
    def __init__(
        self,
        embeddings: Embeddings,
        llm_client: ChatClient,
        index_dir: str | None = None,
    ):
        self.llm_client = llm_client
        self.embeddings = embeddings
        self.index_dir = index_dir or _INDEX_DIR
        self.vectorstore = self._setup_vectorstore()

    def _setup_vectorstore(self) -> VectorStore:
        """
        Load existing FAISS index from disk or create a new one.
        Returns:
              VectorStore: Initialized FAISS vectorstore.
        """
        print("Initializing Microwave Manual RAG System...")

        if os.path.exists(self.index_dir):
            print(f"Loading existing FAISS index from {self.index_dir}")
            return FAISS.load_local(
                folder_path=self.index_dir,
                embeddings=self.embeddings,
                allow_dangerous_deserialization=True,
            )

        print("No local FAISS index found. Building a new one...")
        return self._create_new_index()

    def _create_new_index(self) -> VectorStore:
        """
        Load the manual, split into chunks, embed, and save a new FAISS index.
        Returns:
              VectorStore: Newly created and saved FAISS vectorstore.
        """
        print("Loading microwave_manual.txt...")
        loader = TextLoader(_MANUAL_PATH, encoding="utf-8")
        documents = loader.load()

        print("Splitting the manual into chunks...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=300,
            chunk_overlap=50,
            separators=["\n\n", "\n", "."],
        )
        chunks = text_splitter.split_documents(documents)
        print(f"Created {len(chunks)} chunks")

        print("Creating embeddings and FAISS index...")
        vectorstore = FAISS.from_documents(chunks, self.embeddings)
        vectorstore.save_local(self.index_dir)
        print(f"Saved FAISS index to {self.index_dir}")
        return vectorstore

    def retrieve_context(self, query: str, k: int = 4, score=0.3):
        """
        Retrieve the context for a given query.
        Args:
              query (str): The query to retrieve the context for.
              k (int): The number of relevant documents(chunks) to retrieve.
              score (float): The similarity score between documents and query. Range 0.0 to 1.0.
        """
        print(f"{'=' * 100}\nSTEP 1: RETRIEVAL\n{'-' * 100}")
        print(f"Query: {query!r}")
        print(f"Searching for top {k} chunks with similarity score >= {score}")

        relevant_docs = self.vectorstore.similarity_search_with_relevance_scores(
            query,
            k=k,
            score_threshold=score,
        )

        context_parts = []
        for doc, relevance_score in relevant_docs:
            context_parts.append(doc.page_content)
            print(f"\n--- Relevance Score: {relevance_score:.3f} ---")
            print(doc.page_content)

        if not context_parts:
            print("\nNo chunks passed the similarity threshold.")

        print("=" * 100)
        return "\n\n".join(context_parts)

    def augment_prompt(self, query: str, context: str):
        """
        Inject retrieved context and user query into the prompt template.
        Args:
              query (str): The user's question.
              context (str): Retrieved context from the vectorstore.
        Returns:
              str: Formatted prompt ready for the LLM.
        """
        print(f"\nSTEP 2: AUGMENTATION\n{'-' * 100}")
        augmented_prompt = _USER_PROMPT.format(context=context, query=query)
        print(f"{augmented_prompt}\n{'=' * 100}")
        return augmented_prompt

    def generate_answer(self, augmented_prompt: str):
        """
        Send the augmented prompt to the LLM and return its response.
        Args:
              augmented_prompt (str): The prompt with injected context and query.
        Returns:
              str: The LLM-generated answer.
        """
        print(f"\nSTEP 3: GENERATION\n{'-' * 100}")
        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=augmented_prompt),
        ]
        response = self.llm_client.invoke(messages)
        answer = message_text(getattr(response, "content", response))
        print(f"{answer}\n{'=' * 100}")
        return answer


def main(rag: MicrowaveRAG):
    print("Microwave RAG Assistant")
    print("Ask a question about the microwave manual. Type quit or exit to stop.")

    while True:
        try:
            user_question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_question:
            continue
        if user_question.lower() in {"quit", "exit"}:
            print("Goodbye.")
            break

        context = rag.retrieve_context(user_question)
        augmented_prompt = rag.augment_prompt(user_question, context)
        rag.generate_answer(augmented_prompt)


def parse_args(argv: list[str] | None = None) -> ProviderSelection:
    parser = argparse.ArgumentParser(
        description="Microwave manual RAG assistant with selectable providers.",
    )
    parser.add_argument(
        "--embeddings-provider",
        default="openai",
        choices=EMBEDDINGS_PROVIDERS,
        help="Embeddings provider used to build and search the FAISS index.",
    )
    parser.add_argument(
        "--embeddings-model",
        default=None,
        help="Optional embeddings model override for the selected provider.",
    )
    parser.add_argument(
        "--chat-provider",
        default="openai",
        choices=CHAT_PROVIDERS,
        help="Chat provider used to generate the grounded answer.",
    )
    parser.add_argument(
        "--chat-model",
        default=None,
        help="Optional chat model override for the selected provider.",
    )
    args = parser.parse_args(argv)
    return ProviderSelection(
        embeddings_provider=args.embeddings_provider,
        embeddings_model=args.embeddings_model,
        chat_provider=args.chat_provider,
        chat_model=args.chat_model,
    )


def build_rag(selection: ProviderSelection) -> MicrowaveRAG:
    embeddings, llm_client = create_rag_clients(selection)
    return MicrowaveRAG(
        embeddings=embeddings,
        llm_client=llm_client,
        index_dir=index_dir_for(_INDEX_DIR, selection),
    )


if __name__ == "__main__":
    selection = parse_args()
    print(
        "Providers: "
        f"embeddings={selection.embeddings_provider}/{selection.resolved_embeddings_model()}, "
        f"chat={selection.chat_provider}/{selection.resolved_chat_model()}"
    )
    main(build_rag(selection))
