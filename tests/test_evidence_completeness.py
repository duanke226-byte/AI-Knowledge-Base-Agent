from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
import pytest

from src.config import load_config
from src.evaluation.evidence_completeness_evaluator import _document
from src.evidence_completeness import adjacent_anchors, adjacent_evidence
from src.lifecycle import Lifecycle, active_pairs
from src.rag import prepare_answer
from src.sparse_retriever import SparseIndex
from src.vector_store import DataIntegrityError, QdrantVectorStore, collection_name
from test_vector_store import Fake


def test_adjacent_evidence_retains_active_version_offsets_and_budget(tmp_path: Path, monkeypatch):
    runtime = load_config("evaluation", environ={}, dense_path=tmp_path / "dense",
                          sparse_path=tmp_path / "sparse.sqlite3", observability_enabled=False)
    provider = Fake()
    fact, condition = "Badge desk opens at noon.", "Only staff can collect it."
    _, pdf = _document("pdf", "Badge", fact, condition)
    assert len(PdfReader(BytesIO(pdf)).pages) == 2
    with QdrantVectorStore(runtime.vector_store) as store:
        lifecycle = Lifecycle(store, SparseIndex(runtime.sparse_path), provider)
        kb, other = lifecycle.create_kb("Primary scope"), lifecycle.create_kb("Other scope")
        lifecycle.upload(other, "badge.pdf", pdf)
        original = lifecycle.upload(kb, "badge.pdf", pdf)
        lifecycle.upload(kb, "same-body.pdf", pdf)
        vector = provider.embed_query("Badge")
        hits = store.search(vector, provider.info, kb, top_k=5)
        anchor = next(hit for hit in hits if hit.chunk.page_number == 1 and hit.chunk.source_name == "badge.pdf")
        pairs = active_pairs(runtime.lifecycle_path, kb)
        adjacent = adjacent_evidence(store, kb, provider.info, [anchor], pairs, runtime.sparse_path)
        [neighbor] = adjacent
        assert neighbor.knowledge_base_id == kb and neighbor.document_instance_id == anchor.document_instance_id
        assert neighbor.chunk.page_number == 2 and neighbor.chunk.text.strip() == condition
        assert neighbor.chunk.end_offset - neighbor.chunk.start_offset == len(neighbor.chunk.text)
        base = prepare_answer("Badge", kb, [anchor])
        limited = prepare_answer("Badge", kb, [anchor], continuations=(neighbor,),
                                 max_context_chars=len(base.context_text))
        assert limited.context_text == base.context_text
        complete = prepare_answer("Badge", kb, [anchor], continuations=(neighbor,))
        assert list(complete.sources.values()) == [anchor, neighbor]
        collection = collection_name(provider.info.embedding_space_id)
        store.client.set_payload(collection, {"chunk_index": 2}, points=[neighbor.point_id])
        with pytest.raises(DataIntegrityError):
            adjacent_evidence(store, kb, provider.info, [anchor], pairs, runtime.sparse_path)
        store.client.set_payload(collection, {"chunk_index": 1}, points=[neighbor.point_id])
        _, newer = _document("pdf", "Badge", fact, "Only managers can collect it.")
        current = lifecycle.upload(kb, "badge.pdf", newer, document_id=original["document_id"])
        assert adjacent_evidence(store, kb, provider.info, [anchor],
                                 active_pairs(runtime.lifecycle_path, kb), runtime.sparse_path) == []
        old_result = store.client.retrieve(collection, [anchor.point_id], with_payload=True)[0]
        from types import SimpleNamespace

        forged = SimpleNamespace(id=old_result.id, payload=old_result.payload, score=1.0)
        monkeypatch.setattr(store.client, "query_points", lambda *_args, **_kwargs: SimpleNamespace(points=[forged]))
        with pytest.raises(ValueError, match="Payload"):
            store.search(vector, provider.info, kb, instance_ids=frozenset({current["dense_id"]}))


def test_on_demand_anchors_require_task_and_structure(tmp_path):
    runtime = load_config("evaluation", environ={}, dense_path=tmp_path/"dense",
                          sparse_path=tmp_path/"sparse.sqlite3", observability_enabled=False)
    provider = Fake()
    statement = "Balance sheets (in millions). Current assets 90 80. Property 40 35."
    continuation = "Current liabilities 30 25."
    _, pdf = _document("pdf","Annual statement",statement,continuation)
    with QdrantVectorStore(runtime.vector_store) as store:
        service = Lifecycle(store,SparseIndex(runtime.sparse_path),provider)
        kb = service.create_kb("Statement")
        service.upload(kb,"statement.pdf",pdf)
        hits = store.search(provider.embed_query("statement"),provider.info,kb,top_k=5)
        anchor = next(hit for hit in hits if hit.chunk.page_number==1)
        assert not adjacent_anchors("Who published this statement?",[anchor],"on_demand")
        question = "What is the difference between current assets and current liabilities?"
        selected = adjacent_anchors(question,[anchor],"on_demand")
        assert selected==[anchor]
        [extra] = adjacent_evidence(store,kb,provider.info,[anchor],active_pairs(runtime.lifecycle_path,kb),
                                    runtime.sparse_path,anchors=selected)
        result = prepare_answer(question,kb,[anchor],continuations=(extra,))
        assert result.sources["S2"].chunk.text.strip()==continuation
        assert result.sources["S2"].document_instance_id==anchor.document_instance_id
        assert result.sources["S2"].chunk.page_number==2
