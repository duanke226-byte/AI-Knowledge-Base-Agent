"""Tests for RRF, provenance and scoped retrieval through both existing stores."""

import json
import sqlite3
from dataclasses import replace

import pytest

from src.evaluation.dataset import EvaluationCase, EvaluationDataset
from src.evaluation.hybrid_evaluator import evaluate_hybrid
from src.hybrid_retriever import (
    HybridConfig,
    HybridDocumentFilter,
    HybridRetrievalError,
    HybridRetriever,
    fuse_candidates,
)
from src.ingestion import ingest_document
from src.models import SearchResult, TextChunk
from src.sparse_retriever import SparseIndex, SparseSearchResult
from src.vector_store import QdrantVectorStore, VectorStoreConfig
from test_vector_store import Fake


def _chunk(chunk_id, source="policy.txt"):
    return TextChunk(chunk_id, "doc", source, "pdf", 0, 0, "page", 2, 8, 13, "leave", 5)


def _dense(chunk, instance_id="dense", score=0.95):
    return SearchResult("point", instance_id, "kb", chunk, Fake().info, score)


def _sparse(chunk, instance_id="sparse", score=4.7):
    return SparseSearchResult(instance_id, "kb", chunk, score, 1)


def test_rrf_accumulates_by_rank_once_per_route_and_preserves_provenance():
    shared = _chunk("shared")
    dense_only = _chunk("dense-only", "other.txt")
    sparse_only = _chunk("sparse-only")
    result = fuse_candidates([_dense(dense_only), _dense(shared), _dense(shared)],
                             [_sparse(shared), _sparse(sparse_only)], "kb")
    first = result[0]
    assert [item.chunk.chunk_id for item in result] == ["shared", "dense-only", "sparse-only"]
    assert [item.final_rank for item in result] == [1, 2, 3]
    assert (first.dense_rank, first.sparse_rank) == (2, 1)
    assert (first.dense_score, first.sparse_score) == (0.95, 4.7)
    assert first.rrf_score == pytest.approx(1 / 62 + 1 / 61)
    assert result[1].rrf_score == pytest.approx(1 / 61)
    assert (first.document_instance_id, first.dense_instance_id, first.sparse_instance_id) == (
        "dense", "dense", "sparse",
    )
    assert (first.chunk.page_number, first.chunk.start_offset, first.chunk.end_offset) == (2, 8, 13)
    assert result[-1].document_instance_id == "sparse"


def test_weighted_rrf_candidate_and_final_limits():
    dense, sparse = _dense(_chunk("d")), _sparse(_chunk("s"))
    config = HybridConfig(rrf_constant=0, dense_weight=2, sparse_weight=1,
                          dense_candidate_k=1, sparse_candidate_k=1, top_k=1)
    first, = fuse_candidates([dense, _dense(sparse.chunk)], [sparse], "kb", config)
    assert first.chunk == dense.chunk
    assert first.rrf_score == 2


def test_distinct_chunks_and_same_bytes_under_different_filename_do_not_merge():
    original = _chunk("shared")
    alias = replace(original, source_name="renamed.txt")
    different_chunk = replace(original, chunk_id="other", chunk_index=1)
    results = fuse_candidates([_dense(original)], [_sparse(alias), _sparse(different_chunk)], "kb")
    assert len(results) == 3
    assert all(item.dense_rank is None or item.sparse_rank is None for item in results)


def test_ties_stable_with_equal_rrf_and_per_route_score_changes():
    one, two = _chunk("a"), _chunk("b")
    dense = [_dense(two, score=1), _dense(one, score=0)]
    sparse = [_sparse(one, score=20), _sparse(two, score=2)]
    config = HybridConfig(top_k=1)
    expected, = fuse_candidates(dense, sparse, "kb", config)
    actual, = fuse_candidates([replace(hit, score=0.3) for hit in dense],
                              [replace(hit, score=100) for hit in sparse], "kb", config)
    assert actual.chunk == expected.chunk == one
    assert actual.rrf_score == expected.rrf_score


@pytest.mark.parametrize("change", [
    {"text": "xxxxx"}, {"page_number": 3}, {"start_offset": 2}, {"document_id": "different"},
])
def test_conflicting_content_or_location_is_rejected(change):
    chunk = _chunk("same")
    with pytest.raises(HybridRetrievalError, match="不一致"):
        fuse_candidates([_dense(chunk)], [_sparse(replace(chunk, **change))], "kb")


def test_out_of_scope_candidate_rejected_defensively():
    with pytest.raises(HybridRetrievalError, match="过滤范围"):
        fuse_candidates([replace(_dense(_chunk("x")), knowledge_base_id="other")], [], "kb")


@pytest.fixture
def retriever(tmp_path):
    provider = Fake()
    sparse = SparseIndex(tmp_path / "sparse.sqlite3")
    with QdrantVectorStore(VectorStoreConfig(tmp_path / "dense")) as dense:
        yield HybridRetriever(provider, dense, sparse)


def _ingest_both(retriever, tmp_path, name, text, kb="kb"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    dense = ingest_document(path, kb, retriever.provider, retriever.dense_store)
    sparse = retriever.sparse_index.ingest_document(path, kb)
    return HybridDocumentFilter(dense.document_instance_id, sparse.document_instance_id)


def test_real_index_kb_source_and_paired_document_filters(retriever, tmp_path):
    pair = _ingest_both(retriever, tmp_path, "policy.txt", "leave policy")
    other = _ingest_both(retriever, tmp_path, "other.txt", "leave notice")
    foreign = _ingest_both(retriever, tmp_path, "policy.txt", "leave foreign", "foreign")
    assert pair.dense_instance_id != pair.sparse_instance_id
    assert not retriever.retrieve("leave", "kb", document_filter=foreign)
    assert not retriever.retrieve("leave", "kb", source_name="other.txt", document_filter=pair)
    assert {item.chunk.text for item in retriever.retrieve("leave", "kb")} == {"leave policy", "leave notice"}
    for filters in ({"source_name": "policy.txt"}, {"document_filter": pair}):
        hit, = retriever.retrieve("leave", "kb", **filters)
        assert hit.chunk.text == "leave policy"
        assert hit.dense_rank == hit.sparse_rank == 1
        assert hit.dense_instance_id == pair.dense_instance_id
        assert hit.sparse_instance_id == pair.sparse_instance_id
    mismatched = HybridDocumentFilter(pair.dense_instance_id, other.sparse_instance_id)
    with pytest.raises(HybridRetrievalError, match="不同来源或版本"):
        retriever.retrieve("leave", "kb", document_filter=mismatched)


def test_empty_routes_through_real_indexes(retriever, tmp_path):
    assert retriever.retrieve("leave", "kb") == ()
    path = tmp_path / "leave.txt"
    path.write_text("leave", encoding="utf-8")
    retriever.sparse_index.ingest_document(path, "kb")
    sparse_only, = retriever.retrieve("leave", "kb")
    assert sparse_only.dense_rank is None and sparse_only.sparse_rank == 1
    ingest_document(path, "kb", retriever.provider, retriever.dense_store)
    dense_only, = retriever.retrieve("dental", "kb")
    assert dense_only.sparse_rank is None and dense_only.dense_rank == 1


@pytest.mark.parametrize("route", ["Dense", "Sparse"])
def test_route_error_is_explicit_and_not_partial(route, retriever, tmp_path, monkeypatch):
    _ingest_both(retriever, tmp_path, "policy.txt", "leave policy")
    failure = sqlite3.OperationalError("runtime issue")

    def fail(*args, **kwargs):
        raise failure

    target, method = ((retriever.dense_store, "search") if route == "Dense"
                      else (retriever.sparse_index, "retrieve"))
    monkeypatch.setattr(target, method, fail)
    with pytest.raises(HybridRetrievalError, match=f"{route} 检索失败") as exc:
        retriever.retrieve("leave", "kb")
    assert exc.value.__cause__ is failure


def test_evaluation_uses_candidate_union_and_phase_61_metrics(retriever, tmp_path):
    _ingest_both(retriever, tmp_path, "shared.txt", "leave")
    path = tmp_path / "sparse.txt"
    path.write_text("leave", encoding="utf-8")
    retriever.sparse_index.ingest_document(path, "kb")
    dataset = EvaluationDataset("test", (
        EvaluationCase("covered", "leave", ("shared.txt", "sparse.txt"), True),
        EvaluationCase("no-evidence", "dental", (), False),
    ))
    report = json.loads(json.dumps(evaluate_hybrid(dataset, retriever, "kb"), allow_nan=False))
    assert report["answerable_cases"] == report["unanswerable_cases"] == 1
    assert report["unanswerable_with_results"] == {"dense": 1, "sparse": 0, "hybrid": 1}
    assert report["candidate_metrics"]["dense_candidate_recall"] == 0.5
    assert report["candidate_metrics"]["candidate_union_recall"] == 1.0
    assert report["metrics"]["hybrid"] == {
        "recall_at_k": 1.0, "mrr": 1.0, "hit_rate_at_k": 1.0, "precision_at_k": 0.4,
    }
    assert report["cases"][0]["candidate_overlap"] == 0.5
    assert report["cases"][0]["sparse_unique_sources"] == ["sparse.txt"]
    assert report["cases"][1]["hybrid_final_recall"] is None
