import json

import pytest

from src.evaluation.agent_end_to_end_evaluator import CASE_IDS, PaidJournal, PaidRunStopped, freeze_cases
from src.llm import LLMConfig, LLMResponse, LLMTimeoutError
from src.observability import observe_llm_call, trace_scope
from src.question_workflow import run_question
from src.retrieval_pipeline import RetrievalOptions
from test_agent_orchestrator import AgentFixture, agent_environment  # noqa: F401


class LocalProvider:
    config = LLMConfig()

    def generate(self, messages):
        if messages:
            raise LLMTimeoutError("simulated")
        return LLMResponse("ok", "fake", "fixture", {"total_tokens": 9}, "stop")


def test_frozen_scope():
    rows = freeze_cases()
    assert tuple(row["case_id"] for row in rows) == CASE_IDS
    assert [row["case_id"] for row in rows if row["expected_outcome"] == "partial"] == ["partial"]


def test_paid_journal_stops_on_budget_and_api_failure(tmp_path):
    journal = PaidJournal(tmp_path / "journal.json")
    baseline = journal.provider(LocalProvider(), "A", "zh-01")
    agent = journal.provider(LocalProvider(), "B", "zh-01")
    with trace_scope("evaluation"):
        observe_llm_call(baseline, lambda: baseline.generate([]))
        with pytest.raises(PaidRunStopped):
            observe_llm_call(baseline, lambda: baseline.generate([]))
        with pytest.raises(PaidRunStopped, match="LLMTimeoutError"):
            observe_llm_call(agent, lambda: agent.generate([{}]), role="router")
        with pytest.raises(PaidRunStopped):
            observe_llm_call(agent, lambda: agent.generate([]), role="generator")
    saved = json.loads(journal.path.read_text())
    assert [(row["role"], row["status"]) for row in saved] == [("generator", "ok"), ("router", "failed")]


def test_paid_journal_reserves_last_attempt_for_validator(tmp_path):
    journal = PaidJournal(tmp_path / "journal.json", limit=2)
    first = journal.provider(LocalProvider(), "A", "zh-05")
    next_case = journal.provider(LocalProvider(), "B", "zh-05")
    adversarial = journal.provider(LocalProvider(), "adversarial", "zh-01")
    with trace_scope("evaluation"):
        observe_llm_call(first, lambda: first.generate([]))
        with pytest.raises(PaidRunStopped):
            observe_llm_call(next_case, lambda: next_case.generate([]), role="router")
        observe_llm_call(adversarial, lambda: adversarial.generate([]), role="answer_validator")
    assert [row["group"] for row in journal.events] == ["A", "adversarial"]


def test_fixed_top_k_keeps_router_mode_while_widening_publication_depth(agent_environment):
    runtime, resources = agent_environment
    result = run_question("员工在哪里取件？", "main", AgentFixture("direct"), runtime=runtime,
                          resources=resources, retrieval=RetrievalOptions(final_top_k=5),
                          agentic_auto=True, fixed_final_top_k=True)
    assert result.diagnostics.routing.decision.retrieval_mode == "Dense"
    assert result.diagnostics.routing.decision.final_top_k == 5
    assert result.response.retrieval.options.final_top_k == 5
