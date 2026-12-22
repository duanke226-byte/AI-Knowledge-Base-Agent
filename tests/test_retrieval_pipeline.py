"""Exercise retrieval strategy, exact citations, and independent index maintenance."""

import json
import sqlite3
from contextlib import closing
from dataclasses import replace

import pytest

from src.context_builder import ContextError
from src.index_maintenance import IndexAlignmentError, IndexUnavailableError, check_index_alignment
from src.ingestion import ingest_document
from src.llm import LLMResponse
from src.rag import TracedRAGResponse, answer_question
from src.reranker import PairScore, RerankerConfig, RerankerError
from src.resource_diagnostics import capture_resources
from src.retrieval_pipeline import (
    RerankingPipelineError,
    RetrievalMode,
    RetrievalOptions,
    RetrievalPipeline,
    RetrievalRun,
)
from src.sparse_retriever import SparseIndex
from src.vector_store import QdrantVectorStore, VectorStoreConfig
from test_vector_store import Fake


class CaptureLLM:
    def __init__(self, answer):
        self.answer = answer
        self.evidence = None

    def generate(self, messages):
        self.evidence = json.loads(messages[-1]["content"])["evidence"]
        return LLMResponse(self.answer, "fake", "fake-model", None, "stop")


class FakeReranker:
    config = RerankerConfig()

    def score_batch(self, query, passages):
        return [PairScore(10.0 if "second" in passage else 0.0, 12, 12) for passage in passages]


def test_online_hybrid_checks_once_per_request_and_rejects_changed_index(indexes):
    provider, store, sparse = indexes
    pipeline = RetrievalPipeline(provider, store, RetrievalOptions(mode=RetrievalMode.HYBRID),
                                 sparse_path=sparse.path)
    with capture_resources() as valid:
        assert pipeline("leave", "main").results
    assert valid.consistency_checks == valid.sparse_opens == 1
    assert valid.consistency_reuses == 0 and valid.consistency_seconds >= 0

    pair, *_ = check_index_alignment(store, sparse.path, "main", provider.info)
    sparse.delete_document("main", pair.sparse_instance_id)
    with capture_resources() as changed, pytest.raises(IndexAlignmentError):
        pipeline("leave", "main")
    assert changed.consistency_checks == 1 and changed.consistency_reuses == changed.sparse_opens == 0


@pytest.fixture
def indexes(tmp_path):
    provider = Fake()
    sparse = SparseIndex(tmp_path / "sparse.sqlite3")
    config = VectorStoreConfig(tmp_path / "dense")
    with QdrantVectorStore(config) as store:
        for kb in ("main", "other"):
            for filename, body in (("first.txt", "leave first"), ("second.txt", "holiday second")):
                path = tmp_path / filename
                path.write_text(body, encoding="utf-8")
                ingest_document(path, kb, provider, store)
                sparse.ingest_document(path, kb)
        yield provider, store, sparse


@pytest.mark.parametrize("mode", list(RetrievalMode))
def test_all_modes_preserve_final_context_order_and_citations(indexes, mode):
    provider, store, sparse = indexes
    pipeline = RetrievalPipeline(provider, store, RetrievalOptions(mode=mode, final_top_k=1),
                                 sparse_path=sparse.path, scorer=FakeReranker())
    llm = CaptureLLM("证据 [S1] 和不存在的 [S2]")
    result = answer_question("leave", "main", provider, store, llm, retrieval_strategy=pipeline)
    assert isinstance(result, TracedRAGResponse) and result.status == "invalid_citation"
    assert result.invalid_source_ids == ["S2"]
    assert not result.citations and result.quality.publication == "withheld"
    llm = CaptureLLM("证据 [S1]")
    result = answer_question("leave", "main", provider, store, llm, retrieval_strategy=pipeline)
    assert result.status == "answered"
    first, = result.retrieved_results
    citation, = result.citations
    assert llm.evidence == [{"source_id": "S1", "source_name": first.chunk.source_name,
                             "page_number": None, "text": first.chunk.text}]
    assert citation.document_instance_id == first.document_instance_id
    assert (citation.chunk_id, citation.start_offset, citation.end_offset) == (
        first.chunk.chunk_id, first.chunk.start_offset, first.chunk.end_offset,
    )
    assert first.chunk.source_name == ("second.txt" if mode.reranked else "first.txt")
    chosen = next(row for row in result.retrieval.candidates if row.final_rank == 1)
    assert chosen.hit == first and chosen.hit.knowledge_base_id == "main"
    assert (chosen.reranker_score is not None) == mode.reranked
    assert (chosen.rrf_score is not None) == mode.hybrid
    assert (result.retrieval.rerank_seconds is not None) == mode.reranked
    if mode.reranked:
        discarded = next(row for row in result.retrieval.candidates if row.final_rank is None)
        assert discarded.reranker_score == 0.0


def test_fake_retriever_empty_and_context_budget_and_refusal(indexes):
    provider, store, _ = indexes
    options = RetrievalOptions()
    empty = RetrievalRun(options, [], (), .1, None)
    generator = CaptureLLM("unexpected")
    response = answer_question("q", "main", provider, store, generator,
                               retrieval_strategy=lambda *_: empty)
    assert response.status == "no_evidence" and generator.evidence is None

    trace = RetrievalPipeline(provider, store, options)("leave", "main")
    one = json.dumps([{"source_id": "S1", "source_name": "first.txt", "page_number": None, "text": "leave first"}],
                     ensure_ascii=False, separators=(",", ":"))
    llm = CaptureLLM("INSUFFICIENT_EVIDENCE")
    response = answer_question("q", "main", provider, store, llm, max_context_chars=len(one),
                               retrieval_strategy=lambda *_: trace)
    assert response.status == "insufficient_evidence" and not response.citations
    assert response.used_source_ids == ["S1"] and len(response.retrieved_results) == 2

    foreign = replace(trace, results=[replace(trace.results[0], knowledge_base_id="other")])
    with pytest.raises(ContextError, match="范围"):
        answer_question("q", "main", provider, store, llm, retrieval_strategy=lambda *_: foreign)


def test_missing_sparse_does_not_create_file_or_fall_back(indexes, tmp_path):
    provider, store, _ = indexes
    path = tmp_path / "missing.sqlite3"
    options = RetrievalOptions(mode=RetrievalMode.HYBRID)
    with pytest.raises(IndexUnavailableError, match="尚未建立"):
        RetrievalPipeline(provider, store, options, sparse_path=path)("leave", "main")
    assert not path.exists()


@pytest.mark.parametrize("column", ["tokenizer", "algorithm"])
def test_pairing_rejects_incompatible_sparse_contract(indexes, column):
    provider, store, sparse = indexes
    updates = {
        "tokenizer": "UPDATE contract SET tokenizer = 'old-tokenizer'",
        "algorithm": "UPDATE contract SET algorithm = 'old-algorithm'",
    }
    with closing(sqlite3.connect(sparse.path)) as db, db:
        db.execute(updates[column])
    with pytest.raises(IndexUnavailableError, match="不兼容"):
        check_index_alignment(store, sparse.path, "main", provider.info)


def test_pairing_detects_partial_delete_restart_and_recovery(indexes, tmp_path):
    provider, store, sparse = indexes
    mapping = check_index_alignment(store, sparse.path, "main", provider.info)
    assert len(mapping) == 2
    assert all(pair.dense_instance_id != pair.sparse_instance_id for pair in mapping)
    config = store.config
    source = tmp_path / "first.txt"
    removed = sparse.ingest_document(source, "main")
    assert removed.written_count == 0
    assert sparse.delete_document("main", removed.document_instance_id)
    with pytest.raises(IndexAlignmentError):
        RetrievalPipeline(provider, store, RetrievalOptions(RetrievalMode.HYBRID),
                          sparse_path=sparse.path)("leave", "main")
    # The Dense side is conserved. Replaying the missing Sparse operation restores its ID.
    reopened = SparseIndex(sparse.path)
    assert reopened.ingest_document(source, "main").document_instance_id == removed.document_instance_id
    assert check_index_alignment(store, sparse.path, "main", provider.info) == mapping
    assert store.config == config


@pytest.mark.parametrize("error,message", [(TimeoutError("private"), "超时"), (RerankerError("private"), "加载")])
def test_reranker_error_is_explicit_and_prevents_generation(indexes, error, message):
    provider, store, _ = indexes

    class FailingReranker(FakeReranker):
        def score_batch(self, query, passages):
            raise error

    pipeline = RetrievalPipeline(provider, store, RetrievalOptions(RetrievalMode.DENSE_RERANK),
                                 scorer=FailingReranker())
    llm = CaptureLLM("unexpected")
    with pytest.raises(RerankingPipelineError, match=message) as exc:
        answer_question("leave", "main", provider, store, llm, retrieval_strategy=pipeline)
    assert exc.value.__cause__ is error and llm.evidence is None


def test_same_document_with_different_chunking_is_rejected(indexes, tmp_path):
    from src.chunker import ChunkConfig

    provider, store, sparse = indexes
    path = tmp_path / "long.txt"
    path.write_text("leave " * 30, encoding="utf-8")
    ingest_document(path, "main", provider, store, ChunkConfig(chunk_size=100, chunk_overlap=0))
    sparse.ingest_document(path, "main", ChunkConfig(chunk_size=110, chunk_overlap=0))
    with pytest.raises(IndexAlignmentError, match="切片"):
        check_index_alignment(store, sparse.path, "main", provider.info)
