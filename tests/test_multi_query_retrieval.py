import json
from dataclasses import replace

import pytest

from src.index_maintenance import IndexAlignmentError, check_index_alignment
from src.multi_query_retrieval import MultiQueryBudgetError, QueryCandidates, _fuse, retrieve_multi_query
from src.rag import answer_question
from src.resource_diagnostics import capture_resources
from src.retrieval_pipeline import RetrievalMode, RetrievalOptions, RetrievalPipeline
from src.vector_store import DataIntegrityError
from test_retrieval_pipeline import CaptureLLM, FakeReranker, indexes


def test_fusion_uses_ranks_and_deduplicates_before_one_global_rerank(indexes, monkeypatch):
    import src.retrieval_pipeline as retrieval_pipeline

    provider, store, _ = indexes
    options = RetrievalOptions(RetrievalMode.DENSE_RERANK, dense_candidate_k=5, final_top_k=2)
    pipeline = RetrievalPipeline(provider, store, options, scorer=FakeReranker())
    first, second = pipeline._gather("leave", "main", 2, 0)
    boosted = replace(second, score=-0.1)
    calls = []

    def gather(query, kb, dense_depth, sparse_depth, sparse):
        assert kb == "main" and sparse_depth == 0 and sparse is None
        calls.append((query, dense_depth))
        return [first] if query == "leave" else [boosted, first][:dense_depth]

    reranks = []
    actual_rerank = retrieval_pipeline.rerank

    def tracked(query, candidates, scorer, *, top_k):
        reranks.append((query, [hit.chunk.chunk_id for hit in candidates]))
        return actual_rerank(query, candidates, scorer, top_k=top_k)

    monkeypatch.setattr(pipeline, "_gather", gather)
    monkeypatch.setattr(retrieval_pipeline, "rerank", tracked)
    multi = retrieve_multi_query(pipeline, "leave", ("holiday", "time away"), "main", candidate_budget=6)
    assert calls == [("leave", 2), ("holiday", 2), ("time away", 2)]
    assert multi.fused[0].hit.chunk.chunk_id == first.chunk.chunk_id
    assert multi.fused[0].rrf_score == pytest.approx(1 / 61 + 2 / 62)
    assert multi.added_count == 1 and len(multi.fused) == 2
    assert len(reranks) == 1 and reranks[0][0] == "leave" and len(set(reranks[0][1])) == 2
    assert multi.retrieval.candidates[0].dense_rank is None
    assert multi.queries[1].hits[0].score == -0.1


@pytest.mark.parametrize("change", ["text", "page_number", "start_offset", "end_offset", "instance"])
def test_fusion_rejects_source_or_version_mismatch(indexes, change):
    provider, store, _ = indexes
    pipeline = RetrievalPipeline(provider, store, RetrievalOptions())
    hit = pipeline._gather("leave", "main", 1, 0)[0]
    changed = (replace(hit, document_instance_id="different-version") if change == "instance" else
               replace(hit, chunk=replace(hit.chunk, **{change: "tampered" if change == "text" else 4})))
    rows = [QueryCandidates("leave", (hit,), 1, 0, 0), QueryCandidates("holiday", (changed,), 1, 0, 0)]
    with pytest.raises(DataIntegrityError):
        _fuse(rows, "main", {}, 60)


def test_budget_rejects_before_fanout(indexes, monkeypatch):
    provider, store, _ = indexes
    pipeline = RetrievalPipeline(provider, store, RetrievalOptions())
    monkeypatch.setattr(provider, "max_tokens", 4)
    for auxiliary, budget in [(("a", "b", "c"), 6), (("too many tokens",), 6), (("a",), 61), (("a",), 1)]:
        with pytest.raises(MultiQueryBudgetError):
            retrieve_multi_query(pipeline, "leave", auxiliary, "main", candidate_budget=budget)


def test_hybrid_multi_validates_index_once_and_detects_missing_version(indexes):
    provider, store, sparse = indexes
    pipeline = RetrievalPipeline(provider, store, RetrievalOptions(RetrievalMode.HYBRID),
                                 sparse_path=sparse.path)
    with capture_resources() as valid:
        multi = retrieve_multi_query(pipeline, "leave", ("holiday",), "main")
    assert valid.consistency_checks == 1 and len(multi.queries) == 2 and len(multi.fused) == 2
    for item in multi.fused:
        assert item.hit.dense_instance_id and item.hit.document_instance_id == item.hit.dense_instance_id
    pair, *_ = check_index_alignment(store, sparse.path, "main", provider.info)
    sparse.delete_document("main", pair.sparse_instance_id)
    with pytest.raises(IndexAlignmentError):
        retrieve_multi_query(pipeline, "leave", ("holiday",), "main")


def test_multi_query_uses_original_question_and_real_citation(indexes):
    provider, store, _ = indexes
    pipeline = RetrievalPipeline(provider, store, RetrievalOptions())
    multi = retrieve_multi_query(pipeline, "unknown sick pay policy", ("no such policy",), "main")

    class EvidenceProbe(CaptureLLM):
        def generate(self, messages):
            payload = json.loads(messages[-1]["content"])
            assert payload["question"] == "unknown sick pay policy"
            assert "no such policy" not in messages[-1]["content"]
            return super().generate(messages)

    response = answer_question("unknown sick pay policy", "main", provider, store, EvidenceProbe("核验 [S1]"),
                               retrieval_strategy=lambda *_: multi.retrieval)
    hit = response.retrieved_results[0]
    citation, = response.citations
    assert citation.chunk_id == hit.chunk.chunk_id and citation.document_instance_id == hit.document_instance_id
    refusal = answer_question("unknown sick pay policy", "main", provider, store,
                              EvidenceProbe("INSUFFICIENT_EVIDENCE"), retrieval_strategy=lambda *_: multi.retrieval)
    assert refusal.status == "insufficient_evidence" and not refusal.citations
