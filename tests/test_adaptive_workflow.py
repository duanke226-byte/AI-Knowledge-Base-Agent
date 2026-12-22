"""Exercise the public entry point with isolated indexes and controlled search windows."""

import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from src.adaptive_retrieval import RetrievalBudget
from src.config import load_config
from src.ingestion import ingest_document
from src.llm import LLMResponse
from src.question_workflow import run_question
from src.reranker import PairScore, RerankerConfig
from src.retrieval_pipeline import RetrievalOptions, RetrievalPipeline
from src.sparse_retriever import SparseIndex
from src.vector_store import DataIntegrityError, QdrantVectorStore
from test_vector_store import Fake


@pytest.mark.parametrize(("path", "action", "calls", "stop"), [
    ("empty", "switch_to_hybrid", 3, "round_budget"),
    ("expand", "expand_candidates", 2, "round_budget"),
    ("rerank", "enable_reranker", 1, "round_budget"),
    ("hybrid", "switch_to_hybrid", 3, "round_budget"),
    ("rewrite", "rewrite_and_retrieve", 4, "round_budget"),
    ("stalled", "switch_to_hybrid", 3, "no_progress"),
    ("budget", "stop_with_current_evidence", 1, "resource_budget"),
    ("integrity", "expand_candidates", 2, None),
    ("nonmonotonic", "expand_candidates", 2, "round_budget"),
    ("rewrite_budget", "stop_with_current_evidence", 2, "resource_budget"),
])
def test_adaptive_actions_through_public_entry(tmp_path, monkeypatch, path, action, calls, stop):
    runtime = load_config("web", environ={}, dense_path=tmp_path / "dense",
                          sparse_path=tmp_path / "sparse.sqlite3", observability_enabled=False)
    provider = Fake()
    sparse = SparseIndex(runtime.sparse_path)
    with QdrantVectorStore(runtime.vector_store) as store:
        for name, body in (("first.txt", "leave policy ALPHA-17"), ("second.txt", "leave days second")):
            file = tmp_path / name
            file.write_text(body, encoding="utf-8")
            ingest_document(file, "main", provider, store)
            sparse.ingest_document(file, "main")

    class Scorer:
        config = RerankerConfig()

        def score_batch(self, query, passages):
            return [PairScore(10 if "second" in text else 0, 12, 12) for text in passages]

    invoked = []
    question = "leave MISSING-17" if path in {"hybrid", "stalled"} else "leave"

    class Provider:
        def generate(self, messages):
            payload = json.loads(messages[-1]["content"])
            if "budgets" in payload:
                invoked.append("router")
                response = {
                    "analysis": {"language": "en", "intent": "factual", "complexity": "simple",
                                 "requires_retrieval": True, "requires_rewrite": False,
                                 "requires_decomposition": False, "reasoning_summary": "Controlled test"},
                    "route": {"retrieval_mode": ("Hybrid + Reranker" if path.startswith("rewrite") else "Dense"),
                              "candidate_top_k": 4, "final_top_k": 2, "decision_reason": "Controlled test"},
                }
            elif "max_queries" in payload:
                invoked.append("rewrite")
                response = {"rewrite_type": "keywords", "rewrite_reason": "Broaden the lookup",
                            "rewritten_queries": [{"query": "leave schedule", "language": "en"}]}
            else:
                invoked.append("generator")
                return LLMResponse("Leave is documented [S1]", "fake", "fixture", None, "stop")
            return LLMResponse(json.dumps(response), "fake", "fixture", None, "stop")

    original = RetrievalPipeline._gather
    searches = []

    def gather(pipeline, query, kb, dense, sparse_depth, sparse_index):
        searches.append((query, dense, sparse_depth))
        hits = original(pipeline, query, kb, dense, sparse_depth, sparse_index)
        if path in {"empty", "budget", "rewrite", "rewrite_budget"} and len(searches) == 1:
            return []
        if path in {"expand", "integrity", "nonmonotonic"}:
            if dense == 2:
                initial_hits[:] = hits[:1]
                return hits[:1]
            if path == "integrity":
                return [replace(hits[0], document_instance_id="wrong-version")]
            if path == "nonmonotonic":
                previous = initial_hits[0]
                return [hit for hit in hits if hit.chunk.chunk_id != previous.chunk.chunk_id]
        if path == "rerank":
            ordered = sorted(hits, key=lambda hit: hit.chunk.source_name)
            return [replace(hit, score=0.25) for hit in ordered]
        return hits

    initial_hits = []
    monkeypatch.setattr(RetrievalPipeline, "_gather", gather)
    budget = RetrievalBudget(rounds=1, calls=1 if path == "budget" else 3 if path == "rewrite_budget" else 12)
    fake = Provider()

    def run():
        return run_question(question, "main", fake, runtime=runtime, planner=fake, auto_route=True,
                            adaptive_enabled=True, adaptive_budget=budget, rewrite_enabled=path.startswith("rewrite"),
                            retrieval=RetrievalOptions(final_top_k=2),
                            resources=SimpleNamespace(embedding=lambda _: provider, reranker=lambda _: Scorer()))

    if path == "integrity":
        with pytest.raises(DataIntegrityError):
            run()
        assert len(searches) == calls and invoked == ["router"]
        return
    result = run()
    adaptive = result.diagnostics.adaptive
    assert adaptive.executed_actions[0].action == action
    assert adaptive.retrieval_calls == calls
    expected_stops = {"round_budget", "no_progress"} if path == "hybrid" else {stop}
    assert adaptive.termination_reason in expected_stops
    if path in {"empty", "hybrid"}:
        assert adaptive.executed_actions[0].retrieval.queries[0].sparse_limit > 0
    assert calls == sum(1 + bool(sparse_depth) for _, _, sparse_depth in searches)
    assert budget.slots - adaptive.diagnostics.remaining_budget.slots == sum(
        dense + sparse_depth for _, dense, sparse_depth in searches)
    assert invoked.count("rewrite") == (1 if path == "rewrite" else 0)
    assert invoked.count("generator") == bool(result.context_sources)
    if path in {"expand", "nonmonotonic"}:
        assert {hit.chunk.source_name for hit in adaptive.final_candidates} == {"first.txt", "second.txt"}
    if path == "rerank":
        assert adaptive.final_strategy.value == "Dense + Reranker"
        assert adaptive.diagnostics.remaining_budget.rerank_pairs == 58
    payload = json.loads(json.dumps(asdict(result), allow_nan=False))
    assert payload["trace_id"] and payload["usage"] and payload["diagnostics"]["adaptive"]["executed_actions"]
    for citation in result.response.citations:
        assert citation.chunk_id == result.context_sources[citation.source_id].chunk.chunk_id
