from dataclasses import asdict, replace
import math

import pytest
from qdrant_client import models

from src.chunker import ChunkConfig, chunk_document
from src.document_parser import parse_document
from src.embedding import embed_chunks
from src.ingestion import ingest_document
from src.models import DocumentInstance
from src.vector_store import QdrantVectorStore, VectorStoreConfig, VectorStoreError, collection_name
from test_vector_store import Fake


def test_versions_and_source_identity(tmp_path):
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text("leave " * 20, encoding="utf8")
    b.write_bytes(a.read_bytes())
    original = a.read_bytes()
    with QdrantVectorStore(VectorStoreConfig(tmp_path / "db")) as db:
        provider = Fake()
        first = ingest_document(a, "kb", provider, db)
        other = ingest_document(b, "kb", provider, db)
        changed_config = ingest_document(a, "kb", provider, db, ChunkConfig(40, 3))
        a.write_text("a changed document", encoding="utf8")
        changed = ingest_document(a, "kb", provider, db)
        assert len({first.document_instance_id, other.document_instance_id,
                    changed_config.document_instance_id, changed.document_instance_id}) == 4
        assert b.read_bytes() == original
        assert len(db.list_documents("kb")) == 4


def test_write_preflight_vectors(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("leave", encoding="utf8")
    provider = Fake()
    doc = parse_document(path)
    chunk = chunk_document(doc)[0]
    embedded = embed_chunks([chunk], provider)[0]
    instance = DocumentInstance("instance", "kb", doc.document_id, doc.source_name,
                                doc.file_type, provider.info.embedding_space_id, "fp")
    with QdrantVectorStore(VectorStoreConfig(tmp_path / "db")) as db:
        for vector in ([1.], [float("nan"), 0], [float("inf"), 0], [0., 0.], [1., 1.]):
            with pytest.raises(VectorStoreError):
                db.write(instance, [replace(embedded, vector=vector)])
        with pytest.raises(VectorStoreError):
            db.write(instance, [replace(embedded, embedding_info=replace(embedded.embedding_info, embedding_space_id="b" * 64))])
        assert not db.list_documents("kb")


def test_collection_config_and_corrupt_payload(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("leave", encoding="utf8")
    provider = Fake()
    with QdrantVectorStore(VectorStoreConfig(tmp_path / "db")) as db:
        result = ingest_document(path, "kb", provider, db)
        name = result.collection_name
        assert db.ensure_collection(provider.info) == name
        with pytest.raises(VectorStoreError):
            db.ensure_collection(replace(provider.info, dimensions=3))
        hit = db.search([1., 0.], provider.info, "kb")[0]
        db.client.set_payload(name, payload={"char_count": 999}, points=[hit.point_id])
        with pytest.raises(VectorStoreError, match="Payload"):
            db.search([1., 0.], provider.info, "kb")


def test_wrong_distance(tmp_path):
    info = Fake().info
    with QdrantVectorStore(VectorStoreConfig(tmp_path / "db")) as db:
        db.registry.execute("INSERT INTO spaces VALUES (?, ?, 2)", (info.embedding_space_id, info.dimensions))
        import json
        contract = json.dumps([info.provider, info.model_name, info.model_revision, info.dimensions, info.normalized, info.precision], ensure_ascii=True)
        db.registry.execute("INSERT INTO space_contracts VALUES (?, ?)", (info.embedding_space_id, contract))
        db.registry.commit()
        db.client.create_collection(collection_name(info.embedding_space_id),
                                    vectors_config=models.VectorParams(size=2, distance=models.Distance.DOT))
        with pytest.raises(VectorStoreError):
            db.ensure_collection(info)


def test_repeated_upsert_updates_same_qdrant_point(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("leave", encoding="utf8")
    fake = Fake()
    with QdrantVectorStore(VectorStoreConfig(tmp_path / "db")) as db:
        result = ingest_document(path, "kb", fake, db)
        hit = db.search([1., 0.], fake.info, "kb")[0]
        record = db.client.retrieve(result.collection_name, [hit.point_id], with_payload=True, with_vectors=True)[0]
        db.client.upsert(result.collection_name, [models.PointStruct(id=record.id, vector=record.vector, payload=record.payload)])
        assert db.count("kb") == 1
        assert db.search([1., 0.], fake.info, "kb")[0].point_id == hit.point_id


def test_resource_limit_and_invalid_source(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("leave " * 20, encoding="utf8")
    fake = Fake()
    with QdrantVectorStore(VectorStoreConfig(tmp_path / "db", max_ingest_points=1)) as db:
        with pytest.raises(VectorStoreError, match="上限"):
            ingest_document(path, "kb", fake, db, ChunkConfig(10, 1, "fixed"))
        assert not db.list_documents("kb")


def test_same_size_distinct_spaces(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("leave", encoding="utf8")
    fake = Fake()
    with QdrantVectorStore(VectorStoreConfig(tmp_path / "db")) as db:
        first = ingest_document(path, "kb", fake, db)
        fake.info = replace(fake.info, embedding_space_id="b" * 64, model_name="other")
        second = ingest_document(path, "kb", fake, db)
        assert first.collection_name != second.collection_name
        assert db.count("kb") == 2
        assert len(db.search([1., 0.], fake.info, "kb")) == 1


def test_model_mismatch_same_space_id_rejected(tmp_path):
    provider = Fake()
    with QdrantVectorStore(VectorStoreConfig(tmp_path / "db")) as db:
        db.ensure_collection(provider.info)
        with pytest.raises(VectorStoreError):
            db.ensure_collection(replace(provider.info, model_name="different-model"))


@pytest.mark.parametrize("mutation", ["same_length", "different_length", "wrong_hash", "missing_hash"])
def test_rejects_corrupted_text_payload(tmp_path, mutation):
    from src.vector_store import DataIntegrityError

    path = tmp_path / "policy.txt"
    path.write_text("leave days: 10", encoding="utf-8")
    provider = Fake()
    with QdrantVectorStore(VectorStoreConfig(tmp_path / "db")) as db:
        result = ingest_document(path, "kb", provider, db)
        hit = db.search([1., 0.], provider.info, "kb")[0]
        if mutation == "same_length":
            db.client.set_payload(result.collection_name, {"text": "leave days: 99"}, [hit.point_id])
        elif mutation == "different_length":
            db.client.set_payload(result.collection_name, {"text": "leave days: 999"}, [hit.point_id])
        elif mutation == "wrong_hash":
            db.client.set_payload(result.collection_name, {"text_hash": "0" * 64}, [hit.point_id])
        else:
            db.client.delete_payload(result.collection_name, ["text_hash"], [hit.point_id])
        with pytest.raises(DataIntegrityError, match="正文完整性"):
            db.search([1., 0.], provider.info, "kb")


def test_content_hash_survives_reopen_and_idempotent_ingestion(tmp_path):
    import hashlib

    path = tmp_path / "policy.txt"
    text = "leave days: 10"
    path.write_text(text, encoding="utf-8")
    config = VectorStoreConfig(tmp_path / "db")
    provider = Fake()
    with QdrantVectorStore(config) as db:
        result = ingest_document(path, "kb", provider, db)
        hit = db.search([1., 0.], provider.info, "kb")[0]
        stored = db.client.retrieve(result.collection_name, [hit.point_id], with_payload=True)[0].payload
        assert stored["schema_version"] == 2
        assert stored["text_hash"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
        assert stored["source_name"] == path.name
        assert ingest_document(path, "kb", provider, db).status == "already_complete"
    with QdrantVectorStore(config) as db:
        assert db.search([1., 0.], provider.info, "kb")[0].chunk.text == text


def test_old_registry_schema_rejected(tmp_path):
    provider = Fake()
    config = VectorStoreConfig(tmp_path / "db")
    with QdrantVectorStore(config) as db:
        db.ensure_collection(provider.info)
        db.registry.execute("UPDATE spaces SET schema_version=1 WHERE space_id=?", (provider.info.embedding_space_id,))
        db.registry.commit()
        with pytest.raises(VectorStoreError, match="不兼容"):
            db.ensure_collection(provider.info)
        with pytest.raises(VectorStoreError, match="不兼容"):
            db.search([1., 0.], provider.info, "kb")


def test_old_point_schema_rejected(tmp_path):
    path = tmp_path / "policy.txt"
    path.write_text("leave days: 10", encoding="utf-8")
    provider = Fake()
    with QdrantVectorStore(VectorStoreConfig(tmp_path / "db")) as db:
        result = ingest_document(path, "kb", provider, db)
        hit = db.search([1., 0.], provider.info, "kb")[0]
        db.client.set_payload(result.collection_name, {"schema_version": 1}, [hit.point_id])
        with pytest.raises(VectorStoreError, match="Payload"):
            db.search([1., 0.], provider.info, "kb")
