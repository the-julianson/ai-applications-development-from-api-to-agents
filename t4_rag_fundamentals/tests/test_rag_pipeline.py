from langchain_core.messages import HumanMessage, SystemMessage

from t4_rag_fundamentals import app as rag_app
from t4_rag_fundamentals.tests.conftest import FakeLLM, KeywordEmbeddings


def test_augment_prompt_keeps_context_and_question_in_labeled_blocks(rag):
    prompt = rag.augment_prompt(
        "How do I set the clock?",
        "Press and hold POWER/CLOCK for 3 seconds.",
    )

    assert "##RAG CONTEXT:" in prompt
    assert "Press and hold POWER/CLOCK for 3 seconds." in prompt
    assert "##USER QUESTION:" in prompt
    assert "How do I set the clock?" in prompt


def test_retrieve_context_returns_manual_chunks_for_in_domain_questions(rag):
    context = rag.retrieve_context("How do I set the clock time?", k=4, score=0.3)

    assert context
    assert "power/clock" in context.lower()
    assert "clock" in context.lower()


def test_retrieve_context_returns_eco_instructions(rag):
    context = rag.retrieve_context("What is the ECO function?", k=4, score=0.3)

    assert "eco" in context.lower()
    assert "power saving" in context.lower()


def test_retrieve_context_can_return_empty_for_out_of_domain_questions(rag):
    context = rag.retrieve_context(
        "Why did the dinosaurs die?",
        k=4,
        score=0.3,
    )

    assert context == ""


def test_generate_answer_sends_system_and_augmented_user_messages(rag):
    augmented = rag.augment_prompt("What is ECO?", "ECO is power saving mode.")
    answer = rag.generate_answer(augmented)

    assert answer == "Grounded answer from the manual."
    messages = rag.llm_client.calls[0]
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)
    assert "RAG CONTEXT" in messages[0].content
    assert "USER QUESTION" in messages[0].content
    assert messages[1].content == augmented


def test_second_startup_loads_the_saved_faiss_index(tmp_path, monkeypatch):
    index_dir = tmp_path / "microwave_faiss_index"
    monkeypatch.setattr(rag_app, "_INDEX_DIR", str(index_dir))

    first = rag_app.MicrowaveRAG(
        KeywordEmbeddings(),
        FakeLLM(),
        index_dir=str(index_dir),
    )
    assert index_dir.exists()

    created = {"count": 0}
    original_create = rag_app.MicrowaveRAG._create_new_index

    def tracking_create(self):
        created["count"] += 1
        return original_create(self)

    monkeypatch.setattr(rag_app.MicrowaveRAG, "_create_new_index", tracking_create)
    second = rag_app.MicrowaveRAG(
        KeywordEmbeddings(),
        FakeLLM(),
        index_dir=str(index_dir),
    )

    assert created["count"] == 0
    assert second.vectorstore is not None
    assert first.retrieve_context("ECO function", k=2, score=0.1)


def test_system_prompt_requires_answers_from_retrieved_context():
    prompt = rag_app._SYSTEM_PROMPT.lower()
    assert "rag context" in prompt
    assert "user question" in prompt
    assert "only" in prompt
