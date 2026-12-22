import json
from dataclasses import asdict
from threading import Lock
from types import SimpleNamespace

import pytest

from src.adaptive_retrieval import RetrievalBudget
from src.config import load_config
from src.evaluation.v11_quality_evaluator import ScriptedProvider
from src.evidence_evaluator import SYSTEM_PROMPT
from src.ingestion import ingest_document
from src.lifecycle import Lifecycle
from src.llm import LLMResponse, LLMTimeoutError
from src.question_workflow import run_question
from src.retrieval_pipeline import RetrievalOptions, RetrievalPipeline
from src.sparse_retriever import SparseIndex
from src.vector_store import DataIntegrityError, QdrantVectorStore
from test_corrective_rag import Scorer
from test_vector_store import Fake


QUESTION = "Where do employees collect their equipment?"


@pytest.fixture
def progressive_kb(tmp_path, monkeypatch):
    runtime = load_config("evaluation", environ={}, dense_path=tmp_path / "dense",
                          sparse_path=tmp_path / "absent.sqlite3", observability_enabled=False)
    embedding = Fake()
    documents = [("a.md", "Employees collect office stationery in the West lobby."),
                 ("b.md", "Company printers are in the East lobby."),
                 ("c.md", "Employees collect their equipment in the North lobby.")]
    with QdrantVectorStore(runtime.vector_store) as store:
        for name, text in documents:
            path = tmp_path / name
            path.write_text(text, encoding="utf8")
            ingest_document(path, "progressive", embedding, store)
    original = RetrievalPipeline._gather
    ordering = [name for name, _ in documents]
    search_depths = []

    def gather(pipeline, query, kb, dense_depth, sparse_depth, sparse):
        hits = {hit.chunk.source_name: hit for hit in original(pipeline, query, kb, 10, sparse_depth, sparse)}
        search_depths.append(dense_depth)
        return [hits[name] for name in ordering[:dense_depth]]

    monkeypatch.setattr(RetrievalPipeline, "_gather", gather)
    return SimpleNamespace(runtime=runtime, embedding=embedding, resources=SimpleNamespace(
        embedding=lambda _: embedding, reranker=lambda _: Scorer()), order=ordering, depths=search_depths,
        lock=Lock(), kb="progressive")


class Fixture(ScriptedProvider):
    def __init__(self, kb, *, answer_at="North", action="expand_candidates", stop=None, multi=False):
        super().__init__()
        self.kb, self.answer_at, self.action, self.stop, self.multi = kb, answer_at, action, stop, multi

    def generate(self, messages):
        # All LLM roles must be outside the index lock, including the follow-up evaluator.
        assert self.kb.lock.acquire(blocking=False)
        self.kb.lock.release()
        if messages[0]["content"] != SYSTEM_PROMPT:
            return super().generate(messages)
        if self.stop:
            self.stop()
        body = json.loads(messages[-1]["content"])
        hit = next((row for row in body["evidence"] if self.answer_at in row["text"]), None)
        needs = [{"need": QUESTION, "status": "supported" if hit else "missing",
                  "source_ids": [hit["source_id"]] if hit else []}]
        if self.multi:
            needs.append({"need": "How much does equipment delivery cost?", "status": "missing", "source_ids": []})
        return LLMResponse(json.dumps({"needs": needs, "recommended_action": self.action,
                                       "reason": "Controlled context inspection"}), "fake", "fixture", None, "stop")


def ask(kb, fixture, *, progressive=True, high=True, final_top_k=2, budget=None, question=QUESTION):
    return run_question(question, kb.kb, fixture, runtime=kb.runtime, resources=kb.resources,
                        operation_lock=kb.lock, retrieval=RetrievalOptions(final_top_k=final_top_k),
                        progressive_retrieval=progressive, high_reliability=high, adaptive_budget=budget)


@pytest.mark.parametrize("high", [False, True])
def test_sufficient_dense_stops_without_routing(progressive_kb, high):
    progressive_kb.order.reverse()
    run = ask(progressive_kb, Fixture(progressive_kb), high=high)
    assert run.diagnostics.adaptive.termination_reason == "evidence_sufficient"
    assert run.diagnostics.adaptive.retrieval_rounds == 0
    assert run.response.status == "answered" and run.response.quality.publication == "verified"
    assert [row["role"] for row in run.usage] == ["evidence_evaluator", "generator", "answer_validator"]
    assert json.loads(json.dumps(asdict(run), allow_nan=False))["trace_id"]


def test_full_top_k_without_evidence_expands_then_reranks(progressive_kb):
    run = ask(progressive_kb, Fixture(progressive_kb))
    result = run.diagnostics.adaptive
    assert len(result.initial_ranked) == 2 and "short_window" not in result.initial_diagnostics.retrieval_risk_flags
    assert [row.evidence_status for row in run.diagnostics.corrective.assessments] == ["insufficient", "sufficient"]
    assert [action.action for action in result.executed_actions] == [
        "expand_candidates", "enable_reranker", "accept_current_results"]
    assert progressive_kb.depths == [2, 4]
    assert run.context_sources["S1"].chunk.source_name == "c.md"
    assert run.response.citations[0].chunk_id == run.context_sources["S1"].chunk.chunk_id
    assert result.diagnostics.remaining_budget.rerank_pairs == 57


def test_short_window_expansion_can_recover_without_reranker(progressive_kb, monkeypatch):
    progressive_kb.order[:] = ["a.md", "c.md", "b.md"]
    gather = RetrievalPipeline._gather
    monkeypatch.setattr(RetrievalPipeline, "_gather",
                        lambda self, query, kb, dense, sparse, index:
                        gather(self, query, kb, 1 if dense == 2 else dense, sparse, index))
    run = ask(progressive_kb, Fixture(progressive_kb))
    result = run.diagnostics.adaptive
    assert "short_window" in result.initial_diagnostics.retrieval_risk_flags
    assert [action.action for action in result.executed_actions] == ["expand_candidates", "accept_current_results"]
    assert result.diagnostics.remaining_budget.rerank_pairs == 60
    assert [citation.source_name for citation in run.response.citations] == ["c.md"]


def test_initial_empty_expands_under_same_budget(progressive_kb, monkeypatch):
    gather = RetrievalPipeline._gather
    monkeypatch.setattr(RetrievalPipeline, "_gather",
                        lambda self, query, kb, dense, sparse, index:
                        [] if dense == 2 else gather(self, query, kb, dense, sparse, index))
    run = ask(progressive_kb, Fixture(progressive_kb))
    assert "empty" in run.diagnostics.adaptive.initial_diagnostics.retrieval_risk_flags
    assert run.diagnostics.adaptive.executed_actions[0].action in {"switch_to_hybrid", "expand_candidates"}
    assert run.diagnostics.adaptive.retrieval_rounds <= run.diagnostics.progressive_budget.rounds


def test_no_progress_and_budget_refuse_without_generation(progressive_kb):
    progressive_kb.order[:] = ["a.md", "b.md"]
    stalled = ask(progressive_kb, Fixture(progressive_kb, answer_at="absent"))
    assert stalled.diagnostics.adaptive.termination_reason == "no_progress"
    limited = ask(progressive_kb, Fixture(progressive_kb, answer_at="absent"), budget=RetrievalBudget(calls=1, rounds=0))
    assert limited.diagnostics.adaptive.termination_reason == "round_budget"
    for run in (stalled, limited):
        assert run.response.status == "insufficient_evidence"
        assert [row["role"] for row in run.usage] == ["evidence_evaluator"]


def test_partial_evidence_is_preserved_and_task_remains_partial(progressive_kb):
    progressive_kb.order.reverse()
    run = ask(progressive_kb, Fixture(progressive_kb, multi=True),
              question=f"{QUESTION}; How much does equipment delivery cost?")
    assert run.response.quality.task == "partial"
    assert run.context_sources[run.response.citations[0].source_id].chunk.source_name == "c.md"
    assert [need.answered for need in run.response.quality.needs] == [True, False]


def test_evaluator_timeout_stops_before_generation(progressive_kb):
    def timeout():
        raise LLMTimeoutError("fixture")

    run = ask(progressive_kb, Fixture(progressive_kb, stop=timeout))
    assert run.response.status == "assessment_failed"
    assert run.diagnostics.adaptive.termination_reason == "assessment_failed"
    assert not run.response.citations


@pytest.mark.parametrize("action", ["expand_candidates", "enable_reranker"])
def test_followup_rejects_changed_active_version(progressive_kb, action):
    runtime = progressive_kb.runtime
    with QdrantVectorStore(runtime.vector_store) as store:
        lifecycle = Lifecycle(store, SparseIndex(runtime.sparse_path), progressive_kb.embedding)
        progressive_kb.kb = lifecycle.create_kb("Managed version test")
        previous = lifecycle.upload(progressive_kb.kb, "a.md", b"Employees collect stationery in the West lobby.")
        assert previous["status"] == "active"
    progressive_kb.order[:] = ["a.md"]

    def update():
        with progressive_kb.lock, QdrantVectorStore(runtime.vector_store) as store:
            lifecycle = Lifecycle(store, SparseIndex(runtime.sparse_path), progressive_kb.embedding)
            current = lifecycle.upload(progressive_kb.kb, "a.md", b"Employees collect equipment in the North lobby.",
                                       document_id=previous["document_id"])
            assert current["status"] == "active" and current["id"] != previous["id"]

    with pytest.raises(DataIntegrityError):
        ask(progressive_kb, Fixture(progressive_kb, stop=update, action=action))


def test_default_dense_does_not_enable_progressive(progressive_kb):
    run = ask(progressive_kb, Fixture(progressive_kb), progressive=False, high=False)
    assert run.diagnostics.progressive_budget is None and run.diagnostics.adaptive is None
    assert [call["role"] for call in run.usage] == ["generator"]
