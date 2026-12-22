import pytest

from src.chunker import chunk_document
from src.document_parser import parse_document
from src.embedding import SentenceTransformerProvider
from src.ingestion import ingest_document
from src.retriever import retrieve
from src.similarity import cosine_similarity
from src.vector_store import QdrantVectorStore, VectorStoreConfig
from test_document_parser import make_pdf


pytestmark = pytest.mark.real_model


def test_real_qdrant_persistence_and_pdf(tmp_path):
    pdf = tmp_path / "policy.pdf"
    make_pdf(pdf, [None, b"BT /F1 12 Tf 10 90 Td (Employees have 15 days paid leave.) Tj ET"])
    txt = tmp_path / "engine.txt"
    txt.write_text("汽车发动机功率由转矩和转速确定。", encoding="utf-8")
    provider = SentenceTransformerProvider()
    config = VectorStoreConfig(tmp_path / "db")
    with QdrantVectorStore(config) as db:
        first = ingest_document(pdf, "first", provider, db)
        ingest_document(txt, "first", provider, db)
        second = ingest_document(pdf, "second", provider, db)
        assert ingest_document(pdf, "first", provider, db).status == "already_complete"
        hits = retrieve("员工年假有多少天？", "first", provider, db, top_k=5)
        hit = next(h for h in hits if h.chunk.source_name == pdf.name)
        original = parse_document(pdf).blocks[0]
        assert hit.chunk.page_number == 2
        assert hit.chunk.text == original.text[hit.chunk.start_offset:hit.chunk.end_offset]
        assert len(hits) == 2
    with QdrantVectorStore(config) as db:
        assert len(retrieve("员工年假", "first", provider, db)) == 2
        assert db.delete_document("first", first.document_instance_id)
        assert len(retrieve("员工年假", "first", provider, db)) == 1
        assert retrieve("员工年假", "second", provider, db)[0].document_instance_id == second.document_instance_id
