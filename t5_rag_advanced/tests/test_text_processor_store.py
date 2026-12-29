import pytest

from t5_rag_advanced.embeddings.text_processor import TextProcessor
from t5_rag_advanced.utils.text import chunk_text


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
        if isinstance(inputs, str):
            inputs = [inputs]
        return {
            index: [float(index), float(dimensions)] for index, _ in enumerate(inputs)
        }


class FakeCursor:
    def __init__(self, log):
        self.log = log

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def execute(self, query, params=None):
        self.log.append((query, params))


class FakeConnection:
    def __init__(self, log):
        self.log = log

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def cursor(self, cursor_factory=None):
        return FakeCursor(self.log)

    def commit(self):
        self.log.append(("COMMIT", None))


def _processor_with_fake_db():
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
    processor._get_connection = lambda: FakeConnection(sql_log)
    return processor, embeddings_client, sql_log


def test_process_text_file_chunks_embeds_and_inserts_each_chunk(tmp_path):
    manual = tmp_path / "microwave_manual.txt"
    manual.write_text("Hello World Programming microwave clock", encoding="utf-8")
    processor, embeddings_client, sql_log = _processor_with_fake_db()

    processor.process_text_file(
        file_name=str(manual),
        chunk_size=10,
        overlap=3,
        dimensions=384,
        truncate_table=True,
    )

    expected_chunks = chunk_text(
        "Hello World Programming microwave clock",
        chunk_size=10,
        overlap=3,
    )
    assert embeddings_client.calls == [
        {
            "inputs": expected_chunks,
            "dimensions": 384,
            "print_response": False,
        }
    ]
    assert sql_log[0] == ("TRUNCATE TABLE vectors", None)

    inserts = [entry for entry in sql_log if entry[0].startswith("INSERT INTO vectors")]
    assert len(inserts) == len(expected_chunks)
    for index, chunk in enumerate(expected_chunks):
        query, params = inserts[index]
        assert "VALUES (%s, %s, %s::vector)" in query
        document_name, text, vector_string = params
        assert document_name == "microwave_manual.txt"
        assert text == chunk
        assert vector_string == f"[{float(index)},384.0]"


def test_process_text_file_can_skip_truncate(tmp_path):
    manual = tmp_path / "manual.txt"
    manual.write_text("short manual", encoding="utf-8")
    processor, _, sql_log = _processor_with_fake_db()

    processor.process_text_file(
        file_name=str(manual),
        chunk_size=20,
        overlap=0,
        dimensions=384,
        truncate_table=False,
    )

    assert all(query != "TRUNCATE TABLE vectors" for query, _ in sql_log)
    inserts = [entry for entry in sql_log if entry[0].startswith("INSERT INTO vectors")]
    assert len(inserts) == 1
    assert inserts[0][1][1] == "short manual"


def test_process_text_file_rejects_overlap_not_smaller_than_chunk_size(tmp_path):
    manual = tmp_path / "manual.txt"
    manual.write_text("short manual", encoding="utf-8")
    processor, embeddings_client, sql_log = _processor_with_fake_db()

    with pytest.raises(ValueError, match="overlap"):
        processor.process_text_file(
            file_name=str(manual),
            chunk_size=10,
            overlap=10,
            dimensions=384,
        )

    assert embeddings_client.calls == []
    assert sql_log == []
