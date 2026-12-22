from dataclasses import replace

import pytest

from src.embedding import EmbeddingConfig
from src.ingestion import ingest_document
from src.models import EmbeddingInfo
from src.retriever import retrieve
from src.vector_store import QdrantVectorStore, VectorStoreConfig, VectorStoreError


class Fake:
    def __init__(self):
        self.info = EmbeddingInfo("fake", "fake", "v1", "a" * 64, 2, True, "float32", 0)
        self.max_tokens = 1000
        self.calls = 0
        self.config = EmbeddingConfig(batch_size=2)

    def count_tokens(self, text, *, input_type):
        return len(text) + 2

    def embed_documents(self, texts):
        self.calls += 1
        return [[1.0, 0.0] if "leave" in text else [0.0, 1.0] for text in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


@pytest.fixture
def store(tmp_path):
    with QdrantVectorStore(VectorStoreConfig(tmp_path / "db", batch_size=1)) as db:
        yield db


def test_end_to_end_persistence_and_scoping(tmp_path):
    path = tmp_path / "policy.txt"
    path.write_text("leave policy is fifteen days", encoding="utf-8")
    fake = Fake()
    config = VectorStoreConfig(tmp_path / "db", batch_size=1)
    with QdrantVectorStore(config) as db:
        one = ingest_document(path, "one", fake, db)
        assert one.status == "complete"
        calls = fake.calls
        again = ingest_document(path, "one", fake, db)
        assert again.status == "already_complete" and fake.calls == calls
        two = ingest_document(path, "two", fake, db)
        assert one.document_instance_id != two.document_instance_id
        assert db.count("one") == db.count("two") == 1
        assert retrieve("leave?", "one", fake, db)[0].chunk.text == path.read_text()
        assert not retrieve("leave?", "one", fake, db, document_instance_id=two.document_instance_id)
        assert not retrieve("leave?", "one", fake, db, source_name="other")
    with QdrantVectorStore(config) as db:
        hit = retrieve("leave?", "one", fake, db)[0]
        assert hit.chunk.text == path.read_text()[hit.chunk.start_offset:hit.chunk.end_offset]
        assert not db.delete_document("two", one.document_instance_id)
        assert db.delete_document("one", one.document_instance_id)
        assert not db.delete_document("one", one.document_instance_id)
        assert not retrieve("leave?", "one", fake, db)
        assert len(retrieve("leave?", "two", fake, db)) == 1


def test_failed_batch_is_hidden_and_retry(tmp_path, monkeypatch):
    from src.chunker import ChunkConfig

    path = tmp_path / "long.txt"
    path.write_text("leave " * 30, encoding="utf-8")
    fake = Fake()
    config = VectorStoreConfig(tmp_path / "db", batch_size=1)
    with QdrantVectorStore(config) as db:
        original = db.client.upsert
        calls = 0

        def fail_second(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("injected")
            return original(*args, **kwargs)

        monkeypatch.setattr(db.client, "upsert", fail_second)
        with pytest.raises(VectorStoreError, match="未完成"):
            ingest_document(path, "kb", fake, db, ChunkConfig(20, 2, "fixed"))
        assert not retrieve("leave", "kb", fake, db)
    with QdrantVectorStore(config) as db:
        assert not retrieve("leave", "kb", fake, db)
        result = ingest_document(path, "kb", fake, db, ChunkConfig(20, 2, "fixed"))
        assert result.written_count > 1
        assert retrieve("leave", "kb", fake, db)


def test_space_isolation_and_invalid(tmp_path, store):
    fake = Fake()
    path = tmp_path / "a.txt"
    path.write_text("leave", encoding="utf8")
    ingest_document(path, "kb", fake, store)
    fake.info = replace(fake.info, embedding_space_id="b" * 64)
    assert retrieve("query", "kb", fake, store) == []
    for top in (0, -1, 101):
        with pytest.raises(VectorStoreError):
            retrieve("query", "kb", fake, store, top_k=top)
    with pytest.raises(VectorStoreError):
        retrieve(" ", "kb", fake, store)


def test_lock(tmp_path):
    config = VectorStoreConfig(tmp_path / "locked")
    with QdrantVectorStore(config):
        with pytest.raises(VectorStoreError, match="锁定"):
            QdrantVectorStore(config)


def test_deleting_status_hidden_and_retry(tmp_path, monkeypatch):
    path = tmp_path / "a.txt"
    path.write_text("leave", encoding="utf8")
    fake = Fake()
    config = VectorStoreConfig(tmp_path / "db")
    with QdrantVectorStore(config) as db:
        result = ingest_document(path, "kb", fake, db)
        def fail(*args, **kwargs):
            raise RuntimeError("interrupted")
        monkeypatch.setattr(db.client, "delete", fail)
        with pytest.raises(VectorStoreError, match="可重试"):
            db.delete_document("kb", result.document_instance_id)
        assert not retrieve("leave", "kb", fake, db)
    with QdrantVectorStore(config) as db:
        assert not retrieve("leave", "kb", fake, db)
        assert db.delete_document("kb", result.document_instance_id)
        assert db.count("kb") == 0
