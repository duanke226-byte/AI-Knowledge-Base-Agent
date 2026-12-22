import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from src.adaptive_retrieval import RetrievalBudget, adaptive_retrieve
from src.config import RouterPromptVersion, load_config
from src.index_maintenance import IndexAlignmentError
from src.llm import LLMResponse
from src.operations_loader import load_operations
from src.question_workflow import run_question
from src.retrieval_pipeline import RetrievalMode, RetrievalOptions, RetrievalPipeline
from src.vector_store import DataIntegrityError
from test_query_routing import RoutingLLM, suggestion
from test_retrieval_pipeline import CaptureLLM, FakeReranker, indexes
from test_web_app import browser


def factory(indexes, sparse=True):
    provider, store, index = indexes
    return lambda options: RetrievalPipeline(provider, store, options, scorer=FakeReranker(),
                                             sparse_path=index.path if sparse else None)


def test_healthy_accepts_and_serializes(indexes):
    result = adaptive_retrieve("leave", "main", RetrievalOptions(final_top_k=2), factory(indexes),
                               budget=RetrievalBudget(), context_count=lambda run: len(run.retrieval.results))
    assert result.retrieval_calls == 1 and result.retrieval_rounds == 0
    assert result.executed_actions[-1].action == "accept_current_results"
    assert set(result.diagnostics.ranking_signals) == {"cosine"}
    json.dumps(asdict(result), allow_nan=False)


def test_expansion_and_cached_query_vector(indexes, monkeypatch):
    original = RetrievalPipeline._gather
    calls = []
    provider = indexes[0]
    original_embed = provider.embed_query
    embeddings = []

    def gather(self, query, kb, dense, sparse, index):
        calls.append(dense)
        hits = original(self, query, kb, dense, sparse, index)
        return hits[:1] if dense <= 2 else hits

    def embed(query):
        embeddings.append(query)
        return original_embed(query)

    monkeypatch.setattr(provider, "embed_query", embed)
    monkeypatch.setattr(RetrievalPipeline, "_gather", gather)
    result = adaptive_retrieve("leave", "main", RetrievalOptions(final_top_k=2), factory(indexes),
                               budget=RetrievalBudget(), context_count=lambda run: len(run.retrieval.results))
    assert calls == [2, 4] and embeddings == ["leave"]
    assert result.executed_actions[0].action == "expand_candidates"
    assert result.executed_actions[0].added_candidates == 1
    assert result.diagnostics.remaining_budget.slots == 54


def test_rerank_existing_without_retrieval_then_stop(indexes):
    result = adaptive_retrieve("leave", "main", RetrievalOptions(final_top_k=2), factory(indexes),
                               budget=RetrievalBudget(rounds=1), context_count=lambda _: 1)
    assert result.executed_actions[0].action == "enable_reranker"
    assert result.retrieval_calls == 1 and result.diagnostics.remaining_budget.rerank_pairs == 58
    assert result.termination_reason in {"round_budget", "no_progress"}


def test_missing_hybrid_retains_evidence_but_inconsistency_raises(indexes):
    options = RetrievalOptions(final_top_k=2)
    kwargs = dict(budget=RetrievalBudget(), context_count=lambda _: 2)
    result = adaptive_retrieve("unknown ABC-123", "main", options, factory(indexes, False), **kwargs)
    assert result.fallback_used and result.termination_reason == "sparse_index_unavailable"
    assert result.retrieval_calls == 1 and result.final_candidates
    _, _, sparse = indexes
    from src.index_maintenance import check_index_alignment
    provider, store, _ = indexes
    pairs = check_index_alignment(store, sparse.path, "main", provider.info)
    sparse.delete_document("main", pairs[0].sparse_instance_id)
    with pytest.raises(IndexAlignmentError):
        adaptive_retrieve("unknown ABC-123", "main", options, factory(indexes), **kwargs)


def test_budget_empty_and_no_progress_do_not_retry(indexes, monkeypatch):
    monkeypatch.setattr(RetrievalPipeline, "_gather", lambda *args: [])
    for calls, reason in [(1, "resource_budget"), (12, "no_progress")]:
        result = adaptive_retrieve("unknown", "main", RetrievalOptions(final_top_k=2), factory(indexes),
                                   budget=RetrievalBudget(calls=calls), context_count=lambda _: 0)
        assert result.termination_reason == reason
        assert not result.final_candidates and result.executed_actions[-1].action == "stop_with_current_evidence"


def test_rewrite_once_and_child_coverage(indexes):
    calls = []

    def rewrite():
        calls.append(1)
        return SimpleNamespace(applied=False, usage={"total_tokens": 4})

    mode = RetrievalOptions(RetrievalMode.HYBRID_RERANK, dense_candidate_k=3, sparse_candidate_k=3, final_top_k=2)
    kwargs = dict(budget=RetrievalBudget(), context_count=lambda _: 1, rewrite=rewrite)
    result = adaptive_retrieve("leave", "main", mode, factory(indexes), **kwargs)
    assert calls == [1] and result.usage["total_tokens"] == 4 and result.termination_reason == "rewrite_unusable"
    assert {"cosine", "rrf", "reranker_logit"} <= set(result.diagnostics.ranking_signals)
    result = adaptive_retrieve("leave", "main", mode, factory(indexes), auxiliary=("first", "second"),
                               need_count=2, **kwargs)
    assert len(result.diagnostics.information_need_coverage) == 2 and calls == [1]


def test_version_conflict_in_expansion_is_fatal(indexes, monkeypatch):
    original = RetrievalPipeline._gather

    def gather(self, query, kb, dense, sparse, index):
        hits = original(self, query, kb, dense, sparse, index)
        return [replace(hits[0], document_instance_id="bad"), *hits[1:]] if dense > 2 else hits[:1]

    monkeypatch.setattr(RetrievalPipeline, "_gather", gather)
    with pytest.raises(DataIntegrityError):
        adaptive_retrieve("leave", "main", RetrievalOptions(final_top_k=2), factory(indexes),
                          budget=RetrievalBudget(), context_count=lambda _: 1)


def test_public_workflow_trace_and_refusal(browser, tmp_path, monkeypatch):
    from web_app import _resources
    monkeypatch.setattr(_resources(), "reranker", lambda _: FakeReranker())

    runtime = load_config("web", router_prompt_version=RouterPromptVersion.V1, observability_enabled=True,
                          observability_path=tmp_path / "adaptive.sqlite3")
    planner = RoutingLLM(suggestion(prompt_version=RouterPromptVersion.V1, final=2))
    generator = CaptureLLM("INSUFFICIENT_EVIDENCE")
    result = run_question("unrelated confidential question", "phase5", generator, runtime=runtime,
                          planner=planner, resources=_resources(), auto_route=True, adaptive_enabled=True,
                          retrieval=RetrievalOptions(final_top_k=2))
    assert result.response.status == "insufficient_evidence" and not result.response.citations
    assert result.diagnostics.adaptive and [item["role"] for item in result.usage] == ["router", "generator"]
    traces, skipped = load_operations(runtime.observability.path)
    assert not skipped and traces[0]["trace_id"] == result.trace_id
    assert "adaptive_retrieval" in json.dumps(traces) and "confidential question" not in json.dumps(traces)


def test_web_opt_in_matches_public_workflow(browser, monkeypatch):
    import web_app
    from src.query_router import AUTO_ROUTE

    page, _ = browser
    monkeypatch.setattr(web_app._resources(), "reranker", lambda _: FakeReranker())
    monkeypatch.delenv("RAG_ADAPTIVE_RETRIEVAL_ENABLED", raising=False)
    monkeypatch.setenv("RAG_ROUTER_PROMPT_VERSION", "query-understanding-v1")

    class Fake:
        def __init__(self, _config=None):
            pass

        def generate(self, messages):
            payload = json.loads(messages[-1]["content"])
            content = (json.dumps(suggestion(prompt_version=RouterPromptVersion.V1, final=2))
                       if "budgets" in payload else "Verified [S1]")
            return LLMResponse(content, "fake", "fixture", None, "stop")

    monkeypatch.setattr(web_app, "DeepSeekProvider", Fake)
    page.run()
    assert page.checkbox(key="adaptive-retrieval").disabled
    page.selectbox(key="retrieval-mode").set_value(AUTO_ROUTE).run()
    assert not page.checkbox(key="adaptive-retrieval").value
    page.checkbox(key="adaptive-retrieval").check().run()
    page.chat_input[0].set_value("leave request").run()
    assert not page.exception and any(item.label == "查看自适应检索" for item in page.expander)
    turn = page.session_state["turns"][-1]
    result = run_question("leave request", "phase5", Fake(), runtime=load_config("web"), planner=Fake(),
                          resources=web_app._resources(), auto_route=True, adaptive_enabled=True)
    assert turn.response.citations == result.response.citations
    assert turn.adaptive.termination_reason == result.diagnostics.adaptive.termination_reason
