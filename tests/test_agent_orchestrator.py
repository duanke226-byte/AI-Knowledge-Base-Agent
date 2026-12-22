import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from src.agent_orchestrator import AgentBudget
from src.config import load_config
from src.ingestion import ingest_document
from src.llm import LLMResponse
from src.question_workflow import run_question
from src.retrieval_pipeline import RetrievalOptions
from src.sparse_retriever import SparseIndex
from src.vector_store import QdrantVectorStore
from test_corrective_rag import FixtureLLM, Scorer
from test_vector_store import Fake


class AgentFixture(FixtureLLM):
    def generate(self, messages):
        response = super().generate(messages)
        if self.calls[-1] != "router":
            return response
        route = json.loads(response.content)
        payload = json.loads(messages[-1]["content"])
        if payload["question"] == "你好":
            route["analysis"].update(intent="conversational", requires_retrieval=False)
        if self.path not in {"direct", "greeting"}:
            route["analysis"]["complexity"] = "moderate"
        route["route"]["final_top_k"] = 1
        if self.path == "invalid_route":
            route["route"]["retrieval_mode"] = "arbitrary"
        if self.path == "hybrid":
            route["route"]["retrieval_mode"] = "Hybrid"
        return LLMResponse(json.dumps(route), "fake", "fixture", {"total_tokens": 2}, "stop")


@pytest.fixture
def agent_environment(tmp_path):
    runtime = load_config("web", environ={}, dense_path=tmp_path / "dense",
                          sparse_path=tmp_path / "missing.sqlite3", observability_enabled=False)
    provider = Fake()
    document = tmp_path / "pickup.txt"
    document.write_text("Employees collect badges in the North lobby.", encoding="utf-8")
    with QdrantVectorStore(runtime.vector_store) as store:
        ingest_document(document, "main", provider, store)
    return runtime, SimpleNamespace(embedding=lambda _: provider, reranker=lambda _: Scorer())


@pytest.mark.parametrize(("path", "state", "names"), [
    ("direct", "completed", ("router", "dense_retrieval", "answer_generation")),
    ("greeting", "completed", ("router",)),
    ("semantic", "completed", ("router", "dense_retrieval", "evidence_assessment", "answer_generation", "answer_validation")),
    ("partial_only", "partial", ("router", "dense_retrieval", "evidence_assessment", "targeted_retrieval",
                                  "dense_retrieval", "answer_generation", "answer_validation")),
    ("validation_timeout", "failed", ("router", "dense_retrieval", "evidence_assessment",
                                      "answer_generation", "answer_validation")),
    ("invalid_route", "completed", ("router", "dense_retrieval", "evidence_assessment",
                                   "answer_generation", "answer_validation")),
])
def test_agent_execution_contract(agent_environment, path, state, names):
    runtime, resources = agent_environment
    llm = AgentFixture(path)
    query = "你好" if path == "greeting" else "员工在哪里取件？"
    result = run_question(query, "main", llm, runtime=runtime, resources=resources,
                          retrieval=RetrievalOptions(final_top_k=1), agentic_auto=True)
    agent = result.agent
    assert agent.execution_status == state
    assert tuple(tool.name for tool in agent.executed_tools) == names
    assert agent.state_transitions[0].state == "initialized"
    assert agent.state_transitions[-1].state == state
    assert json.loads(json.dumps(asdict(result), allow_nan=False))["diagnostics"]["agent"]["trace_id"] == result.trace_id
    if path in {"direct", "greeting"}:
        assert agent.validation_status is None and agent.evidence_status is None
    if path == "invalid_route":
        assert result.diagnostics.routing.decision.fallback_used and agent.executed_tools[0].status == "failed"
    if path == "semantic":
        assert agent.validation_status == "verified"
        assert agent.evidence["S1"].chunk.chunk_id == agent.citations[0].chunk_id


def test_tool_budget_rejects_next_call(agent_environment):
    runtime, resources = agent_environment
    llm = AgentFixture("direct")
    result = run_question("员工在哪里取件？", "main", llm, runtime=runtime, resources=resources,
                          retrieval=RetrievalOptions(final_top_k=1), agentic_auto=True,
                          agent_budget=AgentBudget(max_tool_calls=2))
    assert result.agent.execution_status == "budget_exhausted"
    assert result.agent.termination_reason == "tool_budget"
    assert result.agent.budget_usage["tool_calls"] == 2 and llm.calls == ["router"]
    assert result.agent.budget_usage["actual_retrieval_calls"] == 1
    assert result.agent.evidence


def test_missing_index_is_tool_failure(tmp_path):
    runtime = load_config("web", environ={}, dense_path=tmp_path / "missing", observability_enabled=False)
    llm = AgentFixture("direct")
    result = run_question("员工在哪里取件？", "main", llm, runtime=runtime,
                          resources=SimpleNamespace(embedding=lambda _: Fake()),
                          retrieval=RetrievalOptions(final_top_k=1), agentic_auto=True)
    assert result.response.status == result.agent.execution_status == "failed"
    assert result.agent.termination_reason == "FileNotFoundError"
    assert llm.calls == ["router"]


def test_nested_hybrid_budget_distinguishes_reserved_and_dispatched_calls(agent_environment, tmp_path):
    runtime, resources = agent_environment
    SparseIndex(runtime.sparse_path).ingest_document(tmp_path / "pickup.txt", "main")
    llm = AgentFixture("hybrid")
    result = run_question("员工在哪里取件？", "main", llm, runtime=runtime, resources=resources,
                          retrieval=RetrievalOptions(final_top_k=1), agentic_auto=True,
                          agent_budget=AgentBudget(max_tool_calls=3))
    assert result.agent.termination_reason == "tool_budget"
    assert [(tool.name, tool.status) for tool in result.agent.executed_tools] == [
        ("router", "ok"), ("hybrid_retrieval", "failed"), ("dense_retrieval", "ok"),
    ]
    assert result.agent.budget_usage["retrieval_used"]["calls"] == 2
    assert result.agent.budget_usage["actual_retrieval_calls"] == 1
    assert llm.calls == ["router"]


def test_cooperative_deadline_stops_after_provider_returns(agent_environment, monkeypatch):
    import src.agent_orchestrator as orchestration

    runtime, resources = agent_environment
    clock = [0.0]
    monkeypatch.setattr(orchestration, "perf_counter", lambda: clock[0])

    class Slow(AgentFixture):
        def generate(self, messages):
            output = super().generate(messages)
            clock[0] += 2
            return output

    llm = Slow("direct")
    result = run_question("员工在哪里取件？", "main", llm, runtime=runtime, resources=resources,
                          retrieval=RetrievalOptions(final_top_k=1), agentic_auto=True,
                          agent_budget=AgentBudget(deadline_seconds=1))
    assert result.agent.execution_status == "budget_exhausted" and result.agent.termination_reason == "execution_deadline"
    assert llm.calls == ["router"] and result.usage[0]["total_tokens"] == 2
