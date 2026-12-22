"""Validate model suggestions and route only within available retrieval budgets."""

import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, replace
from time import perf_counter

from .config import RouterPromptVersion
from .index_maintenance import IndexAlignmentError, IndexUnavailableError
from .llm import LLMError, LLMProvider
from .observability import stage
from .query_understanding import EvidenceScope, Intent, QueryAnalysis, QueryAnalysisError, analyze_query, short_summary
from .retrieval_pipeline import RerankingPipelineError, RetrievalMode, RetrievalOptions, RetrievalRun

AUTO_ROUTE = "Auto Route"
_GREETINGS = {
    "hi": "Hello! How can I help?", "hello": "Hello! How can I help?",
    "hey": "Hello! How can I help?", "good morning": "Good morning! How can I help?",
    "你好": "你好！有什么可以帮你？", "您好": "您好！有什么可以帮您？",
    "早上好": "早上好！有什么可以帮你？", "こんにちは": "こんにちは！何をお手伝いしましょうか。",
    "こんばんは": "こんばんは！何をお手伝いしましょうか。",
    "おはようございます": "おはようございます！何をお手伝いしましょうか。",
}


@dataclass(frozen=True)
class RouteDecision:
    retrieval_mode: RetrievalMode | None
    candidate_top_k: int
    final_top_k: int
    requires_rewrite: bool
    requires_decomposition: bool
    decision_reason: str
    fallback_used: bool = False


@dataclass(frozen=True)
class RoutingResult:
    analysis: QueryAnalysis | None
    recommended_mode: RetrievalMode | None
    decision: RouteDecision
    latency_ms: float
    total_tokens: int | None
    greeting: str | None = None
    prompt_version: RouterPromptVersion = RouterPromptVersion.V1


def _dense_fallback(base: RetrievalOptions, analysis: QueryAnalysis | None, reason: str) -> RouteDecision:
    return RouteDecision(RetrievalMode.DENSE, base.final_top_k, base.final_top_k,
                         bool(analysis and analysis.requires_rewrite),
                         bool(analysis and analysis.requires_decomposition), reason, True)


def _trace_metadata(result: RoutingResult) -> dict:
    decision = result.decision
    return {
        "detected_intent": result.analysis.intent.value if result.analysis else None,
        "selected_retrieval_mode": decision.retrieval_mode.value if decision.retrieval_mode else None,
        "fallback_used": decision.fallback_used,
        "routing_latency": result.latency_ms,
        "routing_token_usage": result.total_tokens,
    }


def _validate_suggestion(suggestion: dict, analysis: QueryAnalysis, mode: RetrievalMode, base: RetrievalOptions,
                         max_rerank_candidates: int) -> RouteDecision:
    if set(suggestion) != {"retrieval_mode", "candidate_top_k", "final_top_k", "decision_reason"}:
        raise ValueError
    candidate, final = suggestion["candidate_top_k"], suggestion["final_top_k"]
    cap = min(base.dense_candidate_k, base.sparse_candidate_k) if mode.hybrid else base.dense_candidate_k
    if (type(candidate) is not int or type(final) is not int or
            not 1 <= final <= min(candidate, base.final_top_k) or candidate > cap or
            (mode.reranked and candidate * (2 if mode.hybrid else 1) > max_rerank_candidates)):
        raise ValueError
    reason = short_summary(suggestion["decision_reason"])
    return RouteDecision(mode, candidate, final, analysis.requires_rewrite, analysis.requires_decomposition, reason)


def validate_auto_budget(base: RetrievalOptions) -> None:
    if base.final_top_k > base.dense_candidate_k:
        raise ValueError("自动路由的最终 Top-K 不得超过 Dense 候选上限。")


def select_route(query: str, provider: LLMProvider, base: RetrievalOptions, *,
                 max_rerank_candidates: int = 200, corpus_languages: tuple[str, ...] = (),
                 prompt_version: RouterPromptVersion = RouterPromptVersion.V1) -> RoutingResult:
    if not isinstance(query, str) or not query.strip():
        raise QueryAnalysisError("问题不能为空。")
    validate_auto_budget(base)
    started = perf_counter()
    analysis = None
    recommended = None
    tokens = None
    greeting = None
    error = None
    try:
        understood = analyze_query(query, provider, budgets={
            "dense_candidate_top_k": base.dense_candidate_k, "sparse_candidate_top_k": base.sparse_candidate_k,
            "final_top_k": base.final_top_k, "reranker_total_candidates": max_rerank_candidates,
        }, corpus_languages=corpus_languages, prompt_version=prompt_version)
        analysis, tokens = understood.analysis, understood.total_tokens
    except QueryAnalysisError as exc:
        tokens = exc.total_tokens
        error = "query_analysis_invalid"
    except LLMError:
        error = "query_analysis_api_failure"

    with stage("query_routing") as span:
        if error:
            decision = _dense_fallback(base, analysis, error)
            span.failed(error)
        else:
            suggestion = understood.suggestion
            try:
                if type(suggestion) is not dict:
                    raise ValueError
                recommended = RetrievalMode(suggestion.get("retrieval_mode"))
                decision = _validate_suggestion(suggestion, analysis, recommended, base, max_rerank_candidates)
                normalized = unicodedata.normalize("NFKC", query).strip().casefold().rstrip("!.?。！？").rstrip()
                greeting_shape = (prompt_version == RouterPromptVersion.V1 or
                                  (analysis.information_need_count == 0 and analysis.evidence_scope is EvidenceScope.NONE))
                if analysis.intent is Intent.CONVERSATIONAL and not analysis.requires_retrieval and greeting_shape:
                    greeting = _GREETINGS.get(normalized)
                    if greeting:
                        decision = replace(decision, retrieval_mode=None, candidate_top_k=0, final_top_k=0,
                                           decision_reason="pure_greeting")
                if not analysis.requires_retrieval and greeting is None:
                    decision = _dense_fallback(base, analysis, "retrieval_required")
            except ValueError:
                decision = _dense_fallback(base, analysis, "route_invalid_or_over_budget")
                span.failed("route_invalid_or_over_budget")
        result = RoutingResult(analysis, recommended, decision, (perf_counter() - started) * 1000,
                               tokens, greeting, prompt_version)
        span.metadata.update(_trace_metadata(result))
        return result


def routed_options(result: RoutingResult, base: RetrievalOptions) -> RetrievalOptions:
    decision = result.decision
    mode = decision.retrieval_mode
    if mode is None:
        raise ValueError("问候路由不需要索引。")
    return replace(base, mode=mode, final_top_k=decision.final_top_k,
                   dense_candidate_k=decision.candidate_top_k,
                   sparse_candidate_k=decision.candidate_top_k if mode.hybrid else base.sparse_candidate_k)


def run_route(result: RoutingResult, base: RetrievalOptions,
              execute: Callable[[RetrievalOptions], RetrievalRun], *,
              on_fallback: Callable[[RoutingResult], None] | None = None,
              retry_reranking_failure: Callable[[], bool] | None = None) -> RetrievalRun:
    """Run a validated retrieval decision, using the pipeline's live consistency checks."""
    options = routed_options(result, base)
    mode = options.mode
    started = perf_counter()
    try:
        return execute(options)
    except (IndexAlignmentError, IndexUnavailableError, RerankingPipelineError) as exc:
        if isinstance(exc, RerankingPipelineError) and mode.reranked:
            if retry_reranking_failure is not None and not retry_reranking_failure():
                raise
            error = "reranker_unavailable"
        elif isinstance(exc, IndexAlignmentError) and mode.hybrid:
            error = "index_inconsistent"
        elif isinstance(exc, IndexUnavailableError) and mode.hybrid:
            error = "sparse_index_unavailable"
        else:
            raise
        with stage("query_routing") as span:
            result = replace(result, decision=_dense_fallback(base, result.analysis, error),
                             latency_ms=result.latency_ms + (perf_counter() - started) * 1000)
            span.failed(error)
            span.metadata.update(_trace_metadata(result))
        if on_fallback is not None:
            on_fallback(result)
        return execute(replace(base, mode=RetrievalMode.DENSE))
