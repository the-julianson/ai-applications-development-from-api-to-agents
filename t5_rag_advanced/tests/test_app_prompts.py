from t5_rag_advanced.app import SYSTEM_PROMPT, USER_PROMPT


def test_system_prompt_describes_rag_sections_and_grounding_rules():
    assert "RAG-powered assistant" in SYSTEM_PROMPT
    assert "RAG CONTEXT" in SYSTEM_PROMPT
    assert "USER QUESTION" in SYSTEM_PROMPT
    assert "microwave" in SYSTEM_PROMPT.lower()
    assert "conversation history" in SYSTEM_PROMPT


def test_user_prompt_places_retrieved_context_before_the_question():
    prompt = USER_PROMPT.format(
        context="Press POWER/CLOCK to set the clock.",
        query="How do I set the clock?",
    )

    assert prompt.index("##RAG CONTEXT:") < prompt.index("##USER QUESTION:")
    assert "Press POWER/CLOCK to set the clock." in prompt
    assert "How do I set the clock?" in prompt
