import json
import os
import shutil
from functools import partial
from itertools import cycle
from pathlib import Path

import pytest

from src.config import RouterPromptVersion
from src.embedding import SentenceTransformerProvider
from src.evaluation.dataset import load_dataset
from src.index_maintenance import IndexAlignmentError, IndexUnavailableError
from src.llm import LLMResponse, LLMTimeoutError
from src.observability import trace_scope
from src.operations_loader import load_operations
from src.query_router import run_route, select_route
from src.query_understanding import SYSTEM_PROMPT_V1, SYSTEM_PROMPT_V2, QueryAnalysisError, analyze_query
from src.rag import answer_question
from src.reranker import LocalCrossEncoder
from src.retrieval_pipeline import RetrievalMode, RetrievalOptions, RetrievalPipeline
from src.vector_store import DataIntegrityError, QdrantVectorStore, VectorStoreConfig
from test_retrieval_pipeline import CaptureLLM


def suggestion(*, intent="factual", language="en", complexity="simple", retrieve=True,
               mode="Dense", candidate=10, final=5, prompt_version=RouterPromptVersion.V2, **changes):
    body = {"analysis": {"language": language, "intent": intent, "complexity": complexity,
                         "information_need_count": 0 if intent == "conversational" and not retrieve else 1,
                         "evidence_scope": "none" if intent == "conversational" and not retrieve else "uncertain",
                         "requires_retrieval": retrieve, "requires_rewrite": False,
                         "requires_decomposition": complexity == "complex", "reasoning_summary": "generic",
                         **changes},
            "route": {"retrieval_mode": mode, "candidate_top_k": candidate, "final_top_k": final,
                      "decision_reason": "fixed Fake LLM suggestion"}}
    if prompt_version == RouterPromptVersion.V1:
        del body["analysis"]["information_need_count"], body["analysis"]["evidence_scope"]
    return body


_select_v2 = partial(select_route, prompt_version=RouterPromptVersion.V2)


class RoutingLLM:
    def __init__(self, value):
        self.value = value
        self.questions = []

    def generate(self, messages):
        self.questions.append(json.loads(messages[-1]["content"])["question"])
        if isinstance(self.value, Exception):
            raise self.value
        raw = self.value if isinstance(self.value, str) else json.dumps(self.value)
        return LLMResponse(raw, "fake", "fake", {"prompt_tokens": 23, "completion_tokens": 12,
                                                "total_tokens": 35}, "stop")


@pytest.mark.parametrize("version", list(RouterPromptVersion))
def test_versioned_prompt_preserves_wire_contract_and_unknown_fields(version):
    class Probe(RoutingLLM):
        def generate(self, messages):
            user = json.loads(messages[-1]["content"])
            if version is RouterPromptVersion.V1:
                assert messages[0]["content"] == SYSTEM_PROMPT_V1
                assert set(user) == {"question", "budgets"}
            else:
                assert messages[0]["content"] == SYSTEM_PROMPT_V2 and user["corpus_languages"] == ["ja"]
            return super().generate(messages)

    llm = Probe(suggestion(prompt_version=version))
    result = select_route("annual leave", llm, RetrievalOptions(), corpus_languages=("ja",), prompt_version=version)
    assert not result.decision.fallback_used
    assert result.analysis.information_need_count == (None if version is RouterPromptVersion.V1 else 1)
    assert result.analysis.evidence_scope == (None if version is RouterPromptVersion.V1 else "uncertain")
    wrong_version = RouterPromptVersion.V2 if version is RouterPromptVersion.V1 else RouterPromptVersion.V1
    wrong = select_route("leave", RoutingLLM(suggestion(prompt_version=wrong_version)), RetrievalOptions(),
                         prompt_version=version)
    assert wrong.decision.fallback_used and wrong.decision.decision_reason == "query_analysis_invalid"


def test_auto_budget_rejects_oversized_dense_fallback_before_api():
    llm = RoutingLLM(suggestion())
    with pytest.raises(ValueError, match="Top-K"):
        select_route("policy", llm, RetrievalOptions(dense_candidate_k=3, final_top_k=5))
    assert not llm.questions


@pytest.mark.parametrize(("question", "lang", "intent", "complexity", "mode"), [
    ("年假多少天？", "zh", "factual", "simple", "Dense"),
    ("Compare the travel and purchase rules.", "en", "comparison", "moderate", "Dense + Reranker"),
    ("経費精算と給与の締切を教えて。", "ja", "multi_source", "complex", "Hybrid + Reranker"),
    ("Summarize the onboarding policy.", "en", "summarization", "moderate", "Hybrid"),
    ("那个呢？", "zh", "unclear", "simple", "Dense"),
])
def test_query_intents_and_original_text(question, lang, intent, complexity, mode):
    query = " " + question + " "
    llm = RoutingLLM(suggestion(intent=intent, language=lang, complexity=complexity, mode=mode))
    result = _select_v2(query, llm, RetrievalOptions())
    assert result.analysis.original_query == llm.questions[0] == query
    assert result.analysis.language == lang and result.analysis.intent == intent
    assert result.analysis.complexity == complexity
    assert result.decision.requires_decomposition is (complexity == "complex")
    assert result.decision.retrieval_mode == mode and not result.decision.fallback_used
    assert result.total_tokens == 35


@pytest.mark.parametrize("query", ["Hello!", "你好！", "こんにちは。"])
@pytest.mark.parametrize("version", list(RouterPromptVersion))
def test_only_pure_greetings_may_skip_retrieval(query, version):
    llm = RoutingLLM(suggestion(intent="conversational", retrieve=False, prompt_version=version))
    result = select_route(query, llm, RetrievalOptions(), prompt_version=version)
    assert result.greeting and result.decision.retrieval_mode is None
    result = select_route(query + " What is the leave policy?", llm, RetrievalOptions(), prompt_version=version)
    assert not result.greeting and result.decision.retrieval_mode is RetrievalMode.DENSE
    assert result.decision.fallback_used and result.decision.decision_reason == "retrieval_required"


@pytest.mark.parametrize(("query", "count", "scope", "mode", "corpus_languages"), [
    ("Where do I collect my badge and what ID do I need?", 2, "single_possible", "Dense", ()),
    ("After reading the announcement sent when we first joined, could you tell me the signup deadline for the workshop?",
     1, "single_possible", "Dense", ()),
    ("How do I request a flexible start time?", 1, "uncertain", "Dense + Reranker", ("ja",)),
    ("手順書の ERR-4507 は何を示しますか。", 1, "uncertain", "Hybrid", ("ja",)),
])
def test_independent_needs_and_route_signals(query, count, scope, mode, corpus_languages):
    class Probe(RoutingLLM):
        def generate(self, messages):
            payload = json.loads(messages[-1]["content"])
            assert tuple(payload.get("corpus_languages", ())) == corpus_languages
            assert "独立信息需求数" in messages[0]["content"] and "融合可能" in messages[0]["content"]
            return super().generate(messages)

    llm = Probe(suggestion(mode=mode, information_need_count=count, evidence_scope=scope))
    result = _select_v2(query, llm, RetrievalOptions(), corpus_languages=corpus_languages)
    assert result.analysis.original_query == query
    assert result.analysis.intent == "factual" and result.analysis.complexity == "simple"
    assert result.analysis.information_need_count == count and result.analysis.evidence_scope == scope
    assert not result.decision.requires_decomposition and result.decision.retrieval_mode == mode


@pytest.mark.parametrize(("value", "reason"), [
    ("not JSON", "query_analysis_invalid"),
    ('{"analysis": {}, "analysis": {}, "route": {}}', "query_analysis_invalid"),
    ({"analysis": {}}, "query_analysis_invalid"),
    (suggestion(intent="invented"), "query_analysis_invalid"),
    (suggestion(retrieve="yes"), "query_analysis_invalid"),
    (suggestion(information_need_count=True), "query_analysis_invalid"),
    (suggestion(information_need_count=33), "query_analysis_invalid"),
    (suggestion(information_need_count=0), "query_analysis_invalid"),
    (suggestion(evidence_scope="certainly_two_files"), "query_analysis_invalid"),
    (suggestion(evidence_scope="none"), "query_analysis_invalid"),
    (suggestion(mode="invented"), "route_invalid_or_over_budget"),
    (suggestion(candidate=21), "route_invalid_or_over_budget"),
    (suggestion(candidate=4), "route_invalid_or_over_budget"),
    (suggestion(final=True), "route_invalid_or_over_budget"),
    (suggestion(mode="Hybrid + Reranker", candidate=16), "route_invalid_or_over_budget"),
    (LLMTimeoutError("private"), "query_analysis_api_failure"),
])
def test_malformed_over_budget_and_api_failure(value, reason):
    result = _select_v2("annual leave", RoutingLLM(value), RetrievalOptions(), max_rerank_candidates=30)
    assert result.decision.fallback_used and result.decision.decision_reason == reason
    assert result.decision.retrieval_mode is RetrievalMode.DENSE
    assert result.total_tokens == (None if isinstance(value, LLMTimeoutError) else 35)


def test_blank_analysis_does_not_call_llm():
    llm = RoutingLLM(suggestion())
    with pytest.raises(QueryAnalysisError):
        analyze_query("  ", llm, budgets={})
    assert not llm.questions


@pytest.mark.parametrize(("exception", "reason"), [
    (IndexUnavailableError, "sparse_index_unavailable"),
    (IndexAlignmentError, "index_inconsistent"),
])
def test_hybrid_fallback_is_distinct_and_never_uses_corrupt_evidence(exception, reason):
    base = RetrievalOptions()
    route = _select_v2("leave", RoutingLLM(suggestion(mode="Hybrid")), base)
    modes, updates = [], []

    def execute(options):
        modes.append(options.mode)
        if options.mode.hybrid:
            raise exception("private database detail")
        return "dense result"

    assert run_route(route, base, execute, on_fallback=updates.append) == "dense result"
    assert modes == [RetrievalMode.HYBRID, RetrievalMode.DENSE]
    assert updates[0].decision.decision_reason == reason and updates[0].decision.fallback_used
    with pytest.raises(DataIntegrityError):
        run_route(route, base, lambda *_: (_ for _ in ()).throw(DataIntegrityError("invalid source")))


@pytest.mark.parametrize("version", list(RouterPromptVersion))
def test_trace_records_router_usage_and_never_persists_question(tmp_path, monkeypatch, version):
    path = tmp_path / "trace.sqlite3"
    monkeypatch.setenv("RAG_OBSERVABILITY_DB", str(path))
    monkeypatch.setenv("RAG_OBSERVABILITY_ENABLED", "1")
    question = "sensitive unique document question"
    with trace_scope("rag", retrieval_mode="Auto Route"):
        select_route(question, RoutingLLM(suggestion(prompt_version=version)), RetrievalOptions(), prompt_version=version)
    traces, skipped = load_operations(path)
    assert not skipped
    trace, = traces
    assert [row["stage_name"] for row in trace["stages"]] == ["query_understanding", "query_routing"]
    assert trace["stages"][0]["metadata"]["prompt_version"] == version
    assert trace["usage"][0]["role"] == "router" and trace["usage"][0]["total_tokens"] == 35
    assert trace["stages"][1]["metadata"]["detected_intent"] == "factual"
    assert trace["stages"][1]["metadata"]["selected_retrieval_mode"] == "Dense"
    assert trace["stages"][1]["metadata"]["routing_token_usage"] == 35
    assert question.encode() not in path.read_bytes()


@pytest.mark.real_model
def test_auto_routing_on_existing_18_case_dataset(tmp_path):
    fixture_path = os.environ.get("RAG_PIPELINE_ACCEPTANCE_DB")
    if not fixture_path:
        pytest.skip("Set RAG_PIPELINE_ACCEPTANCE_DB to the closed local evaluation fixture.")
    fixture = Path(fixture_path)
    dense = shutil.copytree(fixture / "dense", tmp_path / "dense", ignore=shutil.ignore_patterns(".lock"))
    sparse = shutil.copy2(fixture / "sparse.sqlite3", tmp_path / "sparse.sqlite3")
    dataset = load_dataset(Path(__file__).resolve().parents[1] / "evaluation" / "retrieval_v1.jsonl")
    kb = os.environ.get("RAG_PIPELINE_ACCEPTANCE_KB", "reranker-evaluation")
    provider, scorer = SentenceTransformerProvider(), LocalCrossEncoder()
    base = RetrievalOptions()
    records = []
    with QdrantVectorStore(VectorStoreConfig(dense)) as store:
        # Round-robin Fake suggestions exercise each route independently of the question or case ID.
        for case, mode in zip(dataset.cases, cycle(RetrievalMode)):
            reroute = _select_v2(case.question, RoutingLLM(suggestion(mode=mode)), base)
            actual = run_route(reroute, base, lambda options: RetrievalPipeline(
                provider, store, options, sparse_path=sparse, scorer=scorer)(case.question, kb))
            matched = {hit.chunk.source_name: rank for rank, hit in enumerate(actual.results, 1)
                       if hit.chunk.source_name in case.relevant_sources}
            has_label_coverage = case.expected_answerability and set(case.relevant_sources) <= matched.keys()
            expected_response = ("Evidence " + " ".join(f"[S{rank}]" for rank in sorted(matched.values()))
                                 if has_label_coverage else "INSUFFICIENT_EVIDENCE")
            response = answer_question(case.question, kb, provider, store, CaptureLLM(expected_response),
                                       retrieval_strategy=lambda *_: actual)
            assert actual.options.mode is reroute.decision.retrieval_mode and actual.results
            for citation in response.citations:
                hit = actual.results[int(citation.source_id[1:]) - 1]
                assert citation.chunk_id == hit.chunk.chunk_id
                assert citation.document_instance_id == hit.document_instance_id
            records.append({"case": case.case_id, "recommended": reroute.recommended_mode, "executed": actual.options.mode,
                            "fallback": reroute.decision.fallback_used, "status": response.status,
                            "candidate_top_k": reroute.decision.candidate_top_k, "final_top_k": reroute.decision.final_top_k,
                            "routing_tokens": reroute.total_tokens,
                            "sources": [item.chunk.source_name for item in actual.results],
                            "citations": [item.source_name for item in response.citations]})
    assert len(records) == 18 and len({row["executed"] for row in records}) == 4
    report = tmp_path / "routing-report.json"
    report.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report)
