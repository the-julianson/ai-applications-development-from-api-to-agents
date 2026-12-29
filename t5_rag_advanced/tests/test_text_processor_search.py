import pytest

from t5_rag_advanced.embeddings.text_processor import SearchMode, TextProcessor


class FakeEmbeddingsClient:
    def __init__(self):
        self.calls = []

    def get_embeddings(self, inputs, dimensions, print_response=False):
        self.calls.append(
            {
                "inputs": inputs,
                "dimensions": dimensions,
                "print_response": print_response,
            }
        )
        return {0: [0.11, 0.22, 0.33]}


class FakeCursor:
    def __init__(self, log, rows):
        self.log = log
        self.rows = rows

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def execute(self, query, params=None):
        self.log.append((query, params))

    def fetchall(self):
        return self.rows


class FakeConnection:
    def __init__(self, log, rows):
        self.log = log
        self.rows = rows

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def cursor(self, cursor_factory=None):
        return FakeCursor(self.log, self.rows)

    def commit(self):
        self.log.append(("COMMIT", None))


def _processor_with_fake_db(rows):
    embeddings_client = FakeEmbeddingsClient()
    processor = TextProcessor(
        embeddings_client=embeddings_client,
        db_config={
            "host": "localhost",
            "port": 5433,
            "database": "vectordb",
            "user": "postgres",
            "password": "postgres",
        },
    )
    sql_log = []
    processor._get_connection = lambda: FakeConnection(sql_log, rows)
    return processor, embeddings_client, sql_log


def test_search_embeds_the_user_question_and_returns_matching_chunk_text():
    rows = [
        {"text": "Press POWER/CLOCK to set the clock.", "distance": 0.2},
        {"text": "ECO mode reduces standby power.", "distance": 0.4},
    ]
    processor, embeddings_client, sql_log = _processor_with_fake_db(rows)

    results = processor.search(
        search_mode=SearchMode.COSINE_DISTANCE,
        user_request="How do I set the clock?",
        top_k=5,
        score_threshold=0.5,
        dimensions=384,
    )

    assert embeddings_client.calls == [
        {
            "inputs": "How do I set the clock?",
            "dimensions": 384,
            "print_response": False,
        }
    ]
    query, params = sql_log[0]
    assert "<=>" in query
    assert "ORDER BY distance" in query
    assert "LIMIT %s" in query
    assert params == ("[0.11,0.22,0.33]", "[0.11,0.22,0.33]", 0.5, 5)
    assert results == [
        "Press POWER/CLOCK to set the clock.",
        "ECO mode reduces standby power.",
    ]


def test_search_uses_euclidean_operator_and_distance_threshold():
    rows = [{"text": "Maximum cooking time is 99 minutes.", "distance": 0.25}]
    processor, _, sql_log = _processor_with_fake_db(rows)

    results = processor.search(
        search_mode=SearchMode.EUCLIDIAN_DISTANCE,
        user_request="What is the maximum cooking time?",
        top_k=3,
        score_threshold=0.5,
        dimensions=384,
    )

    query, params = sql_log[0]
    assert "<->" in query
    assert params[2] == 1.0
    assert params[3] == 3
    assert results == ["Maximum cooking time is 99 minutes."]


def test_search_rejects_invalid_top_k_and_score_threshold():
    processor, embeddings_client, sql_log = _processor_with_fake_db([])

    with pytest.raises(ValueError, match="top_k"):
        processor.search(
            search_mode=SearchMode.COSINE_DISTANCE,
            user_request="clock",
            top_k=0,
            score_threshold=0.5,
            dimensions=384,
        )

    with pytest.raises(ValueError, match="score_threshold"):
        processor.search(
            search_mode=SearchMode.COSINE_DISTANCE,
            user_request="clock",
            top_k=5,
            score_threshold=1.5,
            dimensions=384,
        )

    assert embeddings_client.calls == []
    assert sql_log == []
