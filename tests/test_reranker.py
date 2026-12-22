"""Fast tests use a scored-pair fake; the pinned model runs behind real_model."""

import json
import math
from dataclasses import replace

import pytest

from src.evaluation.dataset import EvaluationCase, EvaluationDataset
from src.evaluation.reranker_evaluator import evaluate_reranker
from src.hybrid_retriever import HybridRetriever, HybridSearchResult
from src.ingestion import ingest_document
from src.models import SearchResult, TextChunk
from src.reranker import LocalCrossEncoder, PairScore, RerankerConfig, RerankerError, rerank
from src.sparse_retriever import SparseIndex, SparseSearchResult
from src.vector_store import QdrantVectorStore, VectorStoreConfig
from test_vector_store import Fake


def _dense(text, source="policy.pdf", chunk_id="chunk"):
    chunk = TextChunk(chunk_id, "doc", source, "pdf", 0, 0, "page", 3, 7, 7 + len(text), text, len(text))
    return SearchResult("point", "dense-instance", "kb", chunk, Fake().info, 0.95)


class Scorer:
    config = RerankerConfig(batch_size=2)

    def __init__(self):
        self.calls = []

    def score_batch(self, query, passages):
        self.calls.append((query, list(passages)))
        return [PairScore(1.0 if "prioritize" in text else -4.0, 520, 512) for text in passages]


def test_batching_ties_and_original_retrieval_provenance():
    dense = _dense("regular", chunk_id="dense")
    chunk = _dense("prioritize", chunk_id="sparse").chunk
    sparse = SparseSearchResult("sparse-instance", "kb", chunk, 5.3, 2)
    hybrid = HybridSearchResult("kb", _dense("prioritize", chunk_id="hybrid").chunk,
                                "dense-hybrid", "sparse-hybrid", 4, 5, .76, 2.2, .03, 1)
    scorer = Scorer()
    run = rerank("query", [dense, sparse, hybrid], scorer, top_k=2)
    assert scorer.calls == [("query", ["regular", "prioritize"]), ("query", ["prioritize"])]
    assert [hit.candidate for hit in run.results] == [sparse, hybrid]
    assert [(hit.original_rank, hit.final_rank) for hit in run.results] == [(2, 1), (3, 2)]
    assert run.results[0].candidate.chunk.page_number == 3
    assert run.results[1].candidate.sparse_instance_id == "sparse-hybrid"
    assert run.results[1].candidate.dense_score == .76
    assert (run.candidate_count, run.truncated_candidates, run.input_tokens, run.used_tokens) == (
        3, 3, 1560, 1536,
    )


@pytest.mark.parametrize("output", [[], [PairScore(math.nan, 5, 5)], [PairScore(0.1, 3, 4)]])
def test_reject_invalid_scores(output):
    class BadScorer(Scorer):
        def score_batch(self, query, passages):
            return output

    with pytest.raises(RerankerError, match="分数或 Token"):
        rerank("q", [_dense("text")], BadScorer())


def test_candidate_and_memory_budgets_and_empty_input():
    with pytest.raises(RerankerError, match="批量"):
        RerankerConfig(batch_size=5)
    scorer = Scorer()
    scorer.config = RerankerConfig(max_candidates=1, max_query_chars=3, max_chunk_chars=4)
    assert rerank("q", [], scorer).results == ()
    for query, candidates in [("long", []), ("q", [_dense("long body")]), ("q", [_dense("a"), _dense("b")])]:
        with pytest.raises(RerankerError, match="预算|范围"):
            rerank(query, candidates, scorer)
    assert scorer.calls == []


def test_rejects_cross_kb_candidate_list():
    candidate = _dense("text")
    with pytest.raises(RerankerError, match="同一知识库"):
        rerank("q", [candidate, replace(candidate, knowledge_base_id="other")], Scorer())


def test_four_route_evaluation_uses_full_union(tmp_path):
    sparse = SparseIndex(tmp_path / "sparse.sqlite3")
    provider = Fake()
    with QdrantVectorStore(VectorStoreConfig(tmp_path / "dense")) as store:
        for i in range(6):
            path = tmp_path / f"candidate-{i}.txt"
            path.write_text(f"leave {i}", encoding="utf-8")
            ingest_document(path, "kb", provider, store)
        extra = tmp_path / "extra.txt"
        extra.write_text("leave prioritize", encoding="utf-8")
        sparse.ingest_document(extra, "kb")
        dataset = EvaluationDataset("sample", (
            EvaluationCase("coverage", "leave", ("extra.txt",), True),
            EvaluationCase("unknown", "dental", (), False),
        ))
        report = json.loads(json.dumps(evaluate_reranker(dataset, HybridRetriever(provider, store, sparse),
                                                         Scorer(), "kb"), allow_nan=False))
    row = report["cases"][0]
    assert row["dense_reranked"]["candidate_count"] == 6
    assert row["hybrid_union_reranked"]["candidate_count"] == 7
    assert row["ranked_sources"]["hybrid_union_reranked"][0] == "extra.txt"
    assert report["metrics"]["hybrid_union_reranked"]["recall_at_k"] == 1
    assert report["metrics"]["dense_reranked"]["recall_at_k"] == 0
    assert report["metrics"]["hybrid_union_reranked"]["precision_at_k"] == 0.2


@pytest.mark.real_model
def test_real_cross_encoder_multilingual_and_passage_only_truncation():
    scorer = LocalCrossEncoder(RerankerConfig(max_pair_tokens=64, batch_size=2, max_batch_tokens=128))
    for query, evidence, distractor in (
        ("哪颗行星被称为红色星球？", "火星因其红色外观而被称为红色星球。", "纽约是美国一个人口众多的城市。"),
        ("Which planet is known as the Red Planet?", "Mars is called the Red Planet.", "The Atlantic is an ocean."),
        ("赤い惑星と呼ばれるのは何ですか？", "火星は赤い惑星と呼ばれています。", "日本の首都は東京です。"),
    ):
        run = rerank(query, [_dense(distractor), _dense(evidence)], scorer)
        assert run.results[0].candidate.chunk.text == evidence
        assert run.truncated_candidates == 0
    text = "Mars is called the Red Planet. " * 64
    run = rerank("Red Planet", [_dense(text)], scorer)
    assert run.results[0].candidate.chunk.text == text
    assert run.results[0].tokens.used_tokens == 64
    assert run.truncated_candidates == 1
    with pytest.raises(RerankerError, match="查询 Token"):
        rerank("planet " * 100, [_dense("Mars")], scorer)
