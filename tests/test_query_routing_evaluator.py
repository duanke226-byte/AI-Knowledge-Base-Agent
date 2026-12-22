import pytest

from functools import partial

from src.config import RouterPromptVersion
from src.evaluation.query_routing_evaluator import OfflineRouter, RoutingCall, _assess, evaluate_pilot, load_pilot
from src.llm import LLMResponse, LLMTimeoutError
from src.retrieval_pipeline import RetrievalOptions, RetrievalRun


def test_offline_pilot_respects_scope_and_reports_policy_separately():
    _, cases = load_pilot()
    assert [case.case_id for case in cases[:4]] == ["zh-01", "zh-05", "en-05", "ja-04"]
    calls = []

    def execute(case, options):
        calls.append(case.case_id)
        return RetrievalRun(options, [], (), 0, None)

    historical = {"cases": {"en-05": {"dense": [], "dense_reranked": ["annual_leave.md"]}}}
    router = partial(OfflineRouter, prompt_version=RouterPromptVersion.V2)
    rows = evaluate_pilot(cases, RetrievalOptions(), 200, router, execute, historical,
                          prompt_version=RouterPromptVersion.V2)
    assert len(rows) == 8 and len(calls) == 7
    assert all(row["api_attempts"] == 1 for row in rows)
    assert rows[-2]["executed_mode"] is None
    assert rows[-2]["retrieval_quality"] is None
    assert rows[-1]["fallback_reason"] == "retrieval_required"
    assert rows[-1]["executed_mode"] == "Dense"
    assert rows[2]["routing_checks"]["retrieval_policy"]
    assert rows[2]["retrieval_quality"]["recall_at_k"] == 0
    assert rows[2]["historical_recall"]["Dense + Reranker"]["recall_at_k"] == 1
    assert rows[1]["assessment"]["legacy_multi_source_gate"] is False
    assert rows[1]["assessment"]["information_needs_v2_match"] is True


def test_old_score_and_missing_v1_need_count_are_preserved():
    v1 = _assess("multi_source", {"intent": "factual", "complexity": "simple"})
    assert v1["intent_v1_exact"] is False and v1["legacy_multi_source_gate"] is False
    assert v1["intent_v2_acceptable"] is True and v1["complexity_v2_acceptable"] is True
    assert v1["information_needs_v2_match"] is None


def test_counted_router_captures_tokens_and_allows_only_one_call():
    class Fake:
        def generate(self, _messages):
            return LLMResponse("{}", "fake", "fake", {"input_tokens": 2, "output_tokens": 3,
                                                     "total_tokens": 5}, "stop")

    counted = RoutingCall(Fake())
    counted.generate([])
    assert counted.usage == {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}
    assert counted.seconds >= 0
    with pytest.raises(RuntimeError):
        counted.generate([])
    assert counted.attempts == 1


def test_pilot_stops_on_api_failure_without_resending():
    class Timeout:
        def generate(self, _messages):
            raise LLMTimeoutError("private details")

    _, cases = load_pilot()
    rows = evaluate_pilot(cases, RetrievalOptions(), 200, lambda _case: Timeout(),
                          lambda _case, options: RetrievalRun(options, [], (), 0, None), {"cases": {}},
                          prompt_version=RouterPromptVersion.V2)
    failed, = rows
    assert failed["api_attempts"] == 1 and failed["api_error_type"] == "LLMTimeoutError"
    assert failed["fallback_reason"] == "query_analysis_api_failure"
    assert failed["executed_mode"] == "Dense"
