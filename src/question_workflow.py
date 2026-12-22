"""Public, UI-independent entry point for one grounded knowledge-base question."""

import sqlite3
from contextlib import closing, contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from threading import Lock

from .agent_orchestrator import AGENTIC_AUTO, AgentBudget, AgentBudgetExceeded, AgentExecutionResult, AgentOrchestrator
from .adaptive_retrieval import AdaptiveRetrievalResult, RetrievalBudget, adaptive_retrieve
from .config import RuntimeConfig, active_credentials, use_runtime_config
from .corrective_rag import CorrectiveRun, CorrectiveSession
from .context_builder import ContextError, ContextTokenBudget, build_context
from .decomposition_rag import generate_decomposed_answer, prepare_decomposed_answer, retrieve_sub_questions
from .embedding import EmbeddingError
from .evidence_completeness import AdjacentPolicy, adjacent_anchors, adjacent_evidence as find_adjacent_evidence
from .hybrid_retriever import HybridRetrievalError, logical_chunk_key
from .index_maintenance import IndexAlignmentError, IndexUnavailableError
from .lifecycle import LifecycleError, active_documents, active_pairs
from .llm import LLMError, LLMProvider
from .multi_query_retrieval import MAX_TOTAL_CANDIDATES, MultiQueryBudgetError, MultiQueryRun, retrieve_multi_query
from .observability import CURRENT, STAGE_OBSERVER, record_rag_status, stage, trace_scope
from .query_decomposer import DecompositionResult, decompose_query
from .query_rewriter import RewriteResult, rewrite_query
from .query_router import AUTO_ROUTE, RoutingResult, routed_options, run_route, select_route
from .query_scope import CLARIFICATION_NOTICE, CLARIFICATION_REQUIRED, DocumentScope, ScopeResolution, resolve_document_scope
from .rag import Citation, INSUFFICIENT_EVIDENCE, PreparedAnswer, RAGResponse, TracedRAGResponse, generate_answer, prepare_answer
from .resources import ResourceManager
from .retrieval_pipeline import EvidenceResult, RerankingPipelineError, RetrievalOptions, RetrievalPipeline, RetrievalMode
from .vector_store import DataIntegrityError, QdrantVectorStore, VectorStoreError

_INDEX_LOCK = Lock()
_RESOURCES = ResourceManager()
PROGRESSIVE_RETRIEVAL = "Progressive Retrieval"


def index_lock():
    """Share the process-local index lock with lifecycle callers in the same process."""
    return _INDEX_LOCK


def indexed_knowledge_bases(path: Path) -> list[str]:
    registry = path / "registry.sqlite3"
    if not registry.is_file() or not (path / "vectors" / "meta.json").is_file():
        raise FileNotFoundError
    with closing(sqlite3.connect(registry.as_uri() + "?mode=ro", uri=True)) as connection:
        rows = connection.execute(
            "SELECT DISTINCT kb FROM instances WHERE status = ? ORDER BY kb", ("complete",)
        ).fetchall()
    return [row[0] for row in rows]


@dataclass(kw_only=True)
class QuestionDiagnostics:
    routing: RoutingResult | None = None
    rewrite: RewriteResult | None = None
    decomposition: DecompositionResult | None = None
    multi_query: MultiQueryRun | None = None
    planning_strategy: str | None = None
    adaptive: AdaptiveRetrievalResult | None = None
    corrective: CorrectiveRun | None = None
    agent: AgentExecutionResult | None = None
    progressive_budget: RetrievalBudget | None = None
    scope: ScopeResolution | None = None


@dataclass(frozen=True)
class QuestionRun:
    response: RAGResponse
    context_sources: dict[str, EvidenceResult]
    trace_id: str
    usage: tuple[dict, ...]
    diagnostics: QuestionDiagnostics

    @property
    def agent(self) -> AgentExecutionResult | None:
        return self.diagnostics.agent

    def to_public_dict(self) -> dict:
        """Export published content only. Full dataclass serialization is for trusted diagnostics."""
        response = self.response
        quality = response.quality
        withheld = quality.publication == "withheld"
        credentials = active_credentials()

        def safe(text: str) -> str:
            return "[redacted]" if any(secret in text for secret in credentials) else text

        citations, evidence = [], []
        for citation in () if withheld else response.citations:
            hit = self.context_sources.get(citation.source_id)
            if hit is None:
                raise DataIntegrityError("发布引用缺少本轮证据。")
            chunk = hit.chunk
            expected = Citation(citation.source_id, chunk.source_name, chunk.page_number,
                                hit.document_instance_id, chunk.chunk_id, chunk.start_offset, chunk.end_offset)
            if citation != expected:
                raise DataIntegrityError("发布引用的来源或偏移不一致。")
            entry = {key: safe(value) if isinstance(value, str) else value
                     for key, value in asdict(citation).items()}
            citations.append(entry)
            evidence.append({**entry, "text": safe(chunk.text)})
        allowed_ids = {c["source_id"] for c in citations}
        needs = [{"need": safe(need.need), "evidence": need.evidence, "answered": need.answered if not withheld else None,
                  "verified": need.verified and not withheld, "coverage": need.coverage if not withheld else "unknown",
                  "source_ids": [source_id for source_id in need.source_ids if source_id in allowed_ids]}
                 for need in quality.needs]
        usage = [{"role": safe(row.get("role") or ""), "status": safe(row.get("status") or ""),
                  **{key: row.get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens", "latency_ms")}}
                 for row in self.usage]
        result = {"answer": "本轮未发布回答。" if withheld else safe(response.answer),
                "status": response.status, "quality": {"execution": quality.execution, "generation": quality.generation,
                    "citation": quality.citation, "semantic": quality.semantic, "task": quality.task,
                    "publication": quality.publication, "dimensions": asdict(quality.dimensions)},
                "needs": needs, "citations": citations, "evidence": evidence,
                "trace_id": safe(self.trace_id), "usage": usage}
        if self.diagnostics.scope is not None:
            result["scope"] = {"reason": self.diagnostics.scope.reason,
                               "clarification_required": self.diagnostics.scope.needs_clarification}
        return result


def run_question(question: str, knowledge_base_id: str, generator: LLMProvider, *, runtime: RuntimeConfig,
                 retrieval: RetrievalOptions | None = None, auto_route: bool = False,
                 planner: LLMProvider | None = None, decomposition_enabled: bool | None = None,
                 rewrite_enabled: bool | None = None, candidate_budget: int = MAX_TOTAL_CANDIDATES,
                 adaptive_enabled: bool | None = None, adaptive_budget: RetrievalBudget | None = None,
                 corrective_enabled: bool | None = None, evidence_evaluator: LLMProvider | None = None,
                 answer_validator: LLMProvider | None = None,
                 fixed_corrective_strategy: bool = False,
                 agentic_auto: bool = False, agent_budget: AgentBudget | None = None,
                 fixed_final_top_k: bool = False,
                 high_reliability: bool | None = None,
                 progressive_retrieval: bool = False,
                 adjacent_evidence: bool | AdjacentPolicy = False,
                 document_scope: DocumentScope | None = None,
                 resources: ResourceManager | None = None, diagnostics: QuestionDiagnostics | None = None,
                 operation_lock=None) -> QuestionRun:
    """Run one question. The caller supplies providers and owns credential configuration.

    The planning flags override runtime defaults and apply only with automatic routing.
    Manual modes use the selected retrieval strategy directly. A supplied diagnostics
    object is per-call and can capture a plan even when a later stage raises.
    Progressive Retrieval is a separate opt-in mode that starts with Dense and uses
    evidence to select bounded follow-up actions without a routing or decomposition step.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("问题不能为空。")
    if type(candidate_budget) is not int or not 1 <= candidate_budget <= MAX_TOTAL_CANDIDATES:
        raise ValueError("候选槽位预算无效。")
    options = retrieval if retrieval is not None else runtime.retrieval
    if fixed_final_top_k and (not agentic_auto or options.sparse_candidate_k < options.final_top_k):
        raise ValueError("固定实验 Top-K 需要 Agentic Auto，且候选上限必须覆盖最终 Top-K。")
    auto_route = auto_route or agentic_auto
    adjacent_policy = "all" if adjacent_evidence is True else "off" if adjacent_evidence is False else adjacent_evidence
    if adjacent_policy not in ("off", "all", "on_demand"):
        raise ValueError("相邻证据策略无效。")
    if adjacent_policy != "off" and (auto_route or progressive_retrieval or fixed_corrective_strategy or options.mode.hybrid):
        raise ValueError("相邻证据实验仅支持固定 Dense 或 Dense + Reranker。")
    if document_scope is not None and (auto_route or progressive_retrieval or fixed_corrective_strategy):
        raise ValueError("文档范围限定仅支持固定检索策略。")
    if progressive_retrieval:
        if auto_route or fixed_corrective_strategy:
            raise ValueError("渐进式检索须独立启用，不能与自动路由或固定纠错策略同时使用。")
        if options.sparse_candidate_k < options.final_top_k:
            raise ValueError("渐进式检索的 Sparse 候选上限须覆盖最终 Top-K。")
        options = replace(options, mode=RetrievalMode.DENSE)
    diagnostic = diagnostics if diagnostics is not None else QuestionDiagnostics()
    diagnostic.routing = diagnostic.rewrite = diagnostic.decomposition = None
    diagnostic.multi_query = diagnostic.planning_strategy = None
    diagnostic.adaptive = None
    diagnostic.corrective = None
    diagnostic.agent = None
    diagnostic.progressive_budget = None
    diagnostic.scope = None
    decompose = ((agentic_auto or runtime.query_decomposition_enabled) if decomposition_enabled is None
                 else decomposition_enabled)
    rewrite = (agentic_auto or runtime.query_rewrite_enabled) if rewrite_enabled is None else rewrite_enabled
    adaptive = auto_route and (runtime.adaptive_retrieval_enabled if adaptive_enabled is None else adaptive_enabled)
    if fixed_corrective_strategy and (auto_route or corrective_enabled is not True):
        raise ValueError("固定纠错策略要求显式启用纠错并关闭自动路由。")
    corrective = progressive_retrieval or (auto_route or fixed_corrective_strategy) and (
        (agentic_auto or runtime.corrective_rag_enabled) if corrective_enabled is None else corrective_enabled)
    reliable = runtime.high_reliability_enabled if high_reliability is None else high_reliability
    session = (CorrectiveSession(question, evidence_evaluator if evidence_evaluator is not None else generator,
                                 answer_validator if answer_validator is not None else generator,
                                 require_need_bindings=reliable) if corrective or reliable else None)
    if session is not None and not agentic_auto:
        diagnostic.corrective = session.run
    limits = None
    if adaptive or corrective or agentic_auto:
        selected_limits = adaptive_budget if adaptive_budget is not None else RetrievalBudget()
        limits = replace(selected_limits, slots=min(candidate_budget, selected_limits.slots))
        if agentic_auto and adaptive_enabled is False:
            limits = replace(limits, rounds=0)
        if limits.slots < options.final_top_k or limits.calls < 1:
            raise ValueError("自适应预算不足以执行初始检索。")
        if progressive_retrieval:
            limits = replace(limits, rewrite_calls=limits.rewrite_calls if rewrite else 0, decomposition_calls=0)
            diagnostic.progressive_budget = limits
            diagnostic.planning_strategy = "progressive_retrieval"
    if auto_route and decompose and candidate_budget < max(2, options.final_top_k):
        raise ValueError("拆解候选槽位不得少于最终 Top-K，且须至少为两路各预留一个槽位。")
    # Callers may extend this trace with session information, as the Web adapter does.
    parent = CURRENT.get()
    scope = (nullcontext(parent) if parent and parent.kind == "rag" else
             trace_scope("rag", knowledge_base_id=knowledge_base_id,
                         retrieval_mode=PROGRESSIVE_RETRIEVAL if progressive_retrieval else
                         AGENTIC_AUTO if agentic_auto else AUTO_ROUTE if auto_route else options.mode))
    orchestrator = (AgentOrchestrator(agent_budget or AgentBudget(), limits,
                                     {"max_chars": runtime.context.max_chars,
                                      "max_tokens": runtime.context.max_tokens or 2048})
                    if agentic_auto else None)
    with use_runtime_config(runtime), scope as trace:
        execute = partial(_execute,
            question, knowledge_base_id, generator, planner if planner is not None else generator,
            runtime, options, auto_route, diagnostic,
            decompose, rewrite, candidate_budget,
            _RESOURCES if resources is None else resources, index_lock() if operation_lock is None else operation_lock,
            limits, session if corrective else None, orchestrator, corrective_enabled is True or runtime.corrective_rag_enabled,
            fixed_final_top_k, session if reliable else None, adjacent_policy, document_scope,
        )
        if orchestrator is None:
            response, sources = execute()
        else:
            response, sources = _execute_agent(question, trace, diagnostic, orchestrator, execute)
        return QuestionRun(response, sources, trace.trace_id, tuple(trace.usage), diagnostic)


def _execute_agent(question, trace, diagnostic, orchestrator, execute):
    observer_token = STAGE_OBSERVER.set(orchestrator)
    reason = None
    try:
        response, sources = execute()
        orchestrator.checkpoint()
        adaptive = diagnostic.adaptive
        if (adaptive and response.status in {"no_evidence", "insufficient_evidence"}
                and adaptive.termination_reason in {"reranking_unavailable", "sparse_index_unavailable"}):
            reason = adaptive.termination_reason
            response = replace(response, answer="检索工具执行失败，当前证据无法支持回答。", status="failed")
            trace.failed("agent_tool_failed")
    except (DataIntegrityError, IndexAlignmentError, HybridRetrievalError, LifecycleError) as exc:
        diagnostic.agent = orchestrator.finish(
            trace, RAGResponse(question, "", [], [], [], None, "failed"),
            orchestrator.prepared_evidence, diagnostic, type(exc).__name__)
        raise
    except AgentBudgetExceeded as exc:
        reason = str(exc)
        response = RAGResponse(question, "本次执行已达到预算上限。", [], [], [], None, "budget_exhausted")
        sources = orchestrator.prepared_evidence
        trace.failed("agent_budget_exhausted")
        record_rag_status(response.status)
    except (LLMError, EmbeddingError, ContextError, IndexUnavailableError, RerankingPipelineError,
            MultiQueryBudgetError, VectorStoreError, FileNotFoundError, sqlite3.Error) as exc:
        reason = type(exc).__name__
        response = RAGResponse(question, "本次执行遇到工具错误。", [], [], [], None, "failed")
        sources = orchestrator.prepared_evidence
        trace.failed("agent_tool_failed")
    finally:
        STAGE_OBSERVER.reset(observer_token)
    diagnostic.agent = orchestrator.finish(trace, response, sources, diagnostic, reason)
    with stage("agent_execution", agent_status=diagnostic.agent.execution_status,
               agent_termination=diagnostic.agent.termination_reason,
               selected_retrieval_mode=diagnostic.agent.selected_strategy,
               tool_calls=diagnostic.agent.budget_usage["tool_calls"]):
        pass
    return response, sources


def _plan(question, options, diagnostic, planner, runtime, decompose, rewrite, fixed_final_top_k):
    routing = diagnostic.routing = select_route(
        question, planner, options, max_rerank_candidates=runtime.reranker.max_candidates,
        prompt_version=runtime.router_prompt_version,
    )
    decision = routing.decision
    if fixed_final_top_k and routing.greeting is None:
        decision = replace(decision, final_top_k=options.final_top_k,
                           candidate_top_k=max(decision.candidate_top_k, options.final_top_k))
        diagnostic.routing = replace(routing, decision=decision)
    if routing.greeting or decision.fallback_used:
        return
    if decompose and decision.requires_decomposition:
        diagnostic.planning_strategy = ("decomposition_over_rewrite" if rewrite and decision.requires_rewrite
                                        else "decomposition")
        with stage("query_planning", planning_strategy=diagnostic.planning_strategy):
            diagnostic.decomposition = decompose_query(
                question, planner, expected_need_count=routing.analysis.information_need_count)
    elif rewrite and decision.requires_rewrite:
        diagnostic.planning_strategy = "rewrite"
        diagnostic.rewrite = rewrite_query(question, planner,
                                           source_language=routing.analysis.language if routing.analysis else None)


def _single_query_fallback(diagnostic, reason):
    if diagnostic.decomposition is not None and diagnostic.decomposition.applied:
        diagnostic.decomposition = replace(diagnostic.decomposition, applied=False, fallback_used=True,
                                           fallback_reason=reason)
        with stage("sub_question_retrieval", fallback_reason=reason) as span:
            span.failed(reason)
    if diagnostic.rewrite is not None and diagnostic.rewrite.applied:
        diagnostic.rewrite = replace(diagnostic.rewrite, applied=False, fallback_used=True, fallback_reason=reason)
        with stage("multi_query_retrieval", fallback_reason=reason) as span:
            span.failed(reason)


def _execute(question, kb, generator, planner, runtime, options, auto_route, diagnostic,
             decomposition_enabled, rewrite_enabled, candidate_budget, resources, lock, adaptive_budget, corrective,
             agent=None, explicit_semantic=False, fixed_final_top_k=False, publication_gate=None,
             adjacent_policy="off", document_scope=None):
    if auto_route:
        _plan(question, options, diagnostic, planner, runtime,
              decomposition_enabled and (adaptive_budget is None or adaptive_budget.decomposition_calls > 0),
              rewrite_enabled and (adaptive_budget is None or adaptive_budget.rewrite_calls > 0), fixed_final_top_k)
        if diagnostic.routing.greeting is not None:
            record_rag_status("conversational")
            return RAGResponse(question, diagnostic.routing.greeting, [], [], [], None, "conversational"), {}
    if agent is not None:
        routing = diagnostic.routing
        analysis = routing.analysis
        selected = routing.decision.retrieval_mode
        agent.strategy = selected.value
        agent.semantic = corrective is not None and (
            explicit_semantic or bool(analysis and (
                analysis.complexity.value != "simple" or analysis.intent.value in {"comparison", "multi_source",
                                                                                  "summarization", "unclear"}
                or routing.decision.requires_decomposition)))
        agent.transition("planning", "semantic_path" if agent.semantic else "direct_path", "select_strategy", "ready")
        if agent.semantic:
            diagnostic.corrective = corrective.run
        else:
            corrective = None

    provider = resources.embedding(runtime.embedding)
    max_tokens = runtime.context.max_tokens
    if max_tokens is None and adaptive_budget is not None:
        max_tokens = 2048
    token_budget = (ContextTokenBudget(max_tokens, partial(provider.count_tokens, input_type="document"))
                    if max_tokens is not None else None)
    if corrective is not None or agent is not None:
        return _execute_corrective(question, kb, generator, planner, runtime, options, diagnostic, rewrite_enabled,
                                   adaptive_budget, token_budget, provider, resources, lock, corrective, agent,
                                   publication_gate)
    with lock:
        if kb not in indexed_knowledge_bases(runtime.dense_path):
            raise VectorStoreError("知识库不可用。")
        with QdrantVectorStore(runtime.vector_store) as store:
            if document_scope is None:
                pairs = active_pairs(runtime.lifecycle_path, kb)
            else:
                # The local Qdrant store is already exclusively open, so
                # lifecycle writers cannot publish a new version mid-resolution.
                with stage("document_scope") as span:
                    inventory = active_documents(runtime.lifecycle_path, kb)
                    scope = resolve_document_scope(question, kb, document_scope, inventory)
                    diagnostic.scope = scope
                    span.metadata.update(reason=scope.reason, clarification_required=scope.needs_clarification)
                    if scope.needs_clarification:
                        record_rag_status(CLARIFICATION_REQUIRED)
                        return RAGResponse(
                            question, CLARIFICATION_NOTICE, [], [], [], None, CLARIFICATION_REQUIRED), {}
                selected_documents = scope.documents if scope.documents is not None else inventory
                pairs = None if selected_documents is None else [doc.indexes for doc in selected_documents]

            def make_pipeline(selected: RetrievalOptions):
                if auto_route and selected.mode.hybrid and pairs == []:
                    raise IndexUnavailableError("当前知识库暂无可检索的双索引版本。")
                scorer = resources.reranker(runtime.reranker) if selected.mode.reranked else None
                return RetrievalPipeline(provider, store, selected, sparse_path=runtime.sparse_path,
                                         scorer=scorer, instance_pairs=pairs)

            def execute(selected: RetrievalOptions):
                pipeline = make_pipeline(selected)
                plan = diagnostic.decomposition
                rewrite = diagnostic.rewrite
                try:
                    if plan is not None and plan.applied:
                        diagnostic.multi_query = retrieve_sub_questions(pipeline, plan, kb, candidate_budget=candidate_budget)
                        return diagnostic.multi_query.retrieval
                    if rewrite is not None and rewrite.applied:
                        diagnostic.multi_query = retrieve_multi_query(
                            pipeline, question, rewrite.rewritten_queries, kb, candidate_budget=candidate_budget)
                        return diagnostic.multi_query.retrieval
                except MultiQueryBudgetError:
                    _single_query_fallback(diagnostic, "multi_query_over_budget")
                if plan is not None:
                    depth = selected.final_top_k if selected.mode is RetrievalMode.DENSE else selected.dense_candidate_k
                    if selected.mode.hybrid:
                        depth += selected.sparse_candidate_k
                    if depth > candidate_budget:
                        return retrieve_multi_query(pipeline, question, (), kb, candidate_budget=candidate_budget).retrieval
                return pipeline(question, kb)

            def route_fallback(result):
                _single_query_fallback(diagnostic, "retrieval_route_fallback")
                diagnostic.routing = result

            if adaptive_budget is not None:
                retrieval = _run_adaptive(question, kb, diagnostic, planner, runtime, options, make_pipeline,
                                          rewrite_enabled, adaptive_budget, token_budget, provider)
            elif diagnostic.routing is None:
                retrieval = execute(options)
            else:
                retrieval = run_route(
                    diagnostic.routing, options, execute, on_fallback=route_fallback,
                    retry_reranking_failure=lambda: diagnostic.decomposition is None,
                )
            plan = diagnostic.decomposition
            if plan is not None and plan.applied:
                prepared = prepare_decomposed_answer(plan, kb, diagnostic.multi_query,
                                                     max_context_chars=runtime.context.max_chars,
                                                     token_budget=token_budget)
            elif diagnostic.adaptive is not None and retrieval.results and not diagnostic.adaptive.diagnostics.context_count:
                record_rag_status("insufficient_evidence")
                return TracedRAGResponse(question, INSUFFICIENT_EVIDENCE, [], retrieval.results, [], None,
                                         "insufficient_evidence", retrieval=retrieval), {}
            else:
                adjacent = ()
                if adjacent_policy != "off":
                    with stage("adjacent_evidence") as span:
                        anchors = adjacent_anchors(question, retrieval.results, adjacent_policy)
                        adjacent = tuple(find_adjacent_evidence(
                            store, kb, provider.info, retrieval.results, pairs, runtime.sparse_path,
                            anchors=anchors))
                        span.metadata.update(anchor_count=len(anchors), candidate_count=len(adjacent))
                prepared = prepare_answer(question, kb, retrieval.results, retrieval=retrieval,
                                          max_context_chars=runtime.context.max_chars, context_token_budget=token_budget,
                                          continuations=adjacent)
    if plan is not None and plan.applied:
        generate = partial(generate_decomposed_answer, prepared, generator)
        return _publish(prepared.answer, generate, diagnostic, gate=publication_gate,
                        children=plan.sub_questions), prepared.answer.sources
    return _publish(prepared, partial(generate_answer, prepared, generator), diagnostic,
                    gate=publication_gate), prepared.sources


def _publish(prepared, generate, diagnostic, *, corrective=None, gate=None, children=()):
    if corrective is not None:
        return corrective.answer(prepared, generate)
    if gate is None:
        return generate()
    # Validate only the selected Context on this path. Do not reopen or expand the indexes.
    diagnostic.corrective = gate.run
    gate.assess(prepared.context_text, (child.question for child in children))
    return gate.answer(prepared, generate)


def _execute_corrective(question, kb, generator, planner, runtime, options, diagnostic, rewrite_enabled,
                        budget, token_budget, provider, resources, lock, corrective, agent=None, publication_gate=None):
    fingerprint = None

    def make_pipeline(selected, store=None, pairs=None):
        if store is not None and selected.mode.hybrid and pairs == []:
            raise IndexUnavailableError("当前知识库暂无可检索的双索引版本。")
        scorer = resources.reranker(runtime.reranker) if selected.mode.reranked else None
        return RetrievalPipeline(provider, store, selected, sparse_path=runtime.sparse_path,
                                 scorer=scorer, instance_pairs=pairs)

    @contextmanager
    def search_scope():
        nonlocal fingerprint
        with lock:
            if agent is not None:
                agent.checkpoint()
            if kb not in indexed_knowledge_bases(runtime.dense_path):
                if fingerprint is not None:
                    raise DataIntegrityError("补检前知识库已发生变化。请重新发起查询。")
                raise VectorStoreError("知识库不可用。")
            with QdrantVectorStore(runtime.vector_store) as store:
                pairs = active_pairs(runtime.lifecycle_path, kb)
                documents = store.list_documents(kb)
                if pairs is not None:
                    active = {pair.dense_instance_id for pair in pairs}
                    documents = [document for document in documents if document.document_instance_id in active]
                    if {document.document_instance_id for document in documents} != active:
                        raise DataIntegrityError("知识库活跃版本缺少 Dense 实例。")
                current = (tuple(documents), None if pairs is None else tuple(pairs))
                if fingerprint is not None and current != fingerprint:
                    raise DataIntegrityError("补检前知识库的活跃版本已变化。请重新发起查询。")
                fingerprint = current
                yield partial(make_pipeline, store=store, pairs=pairs)

    retrieval = _run_adaptive(question, kb, diagnostic, planner, runtime, options, make_pipeline,
                              rewrite_enabled, budget, token_budget, provider, corrective, search_scope)
    plan = diagnostic.decomposition
    if plan is not None and plan.applied:
        prepared = prepare_decomposed_answer(plan, kb, diagnostic.multi_query,
                                             max_context_chars=runtime.context.max_chars, token_budget=token_budget)
        if agent is not None:
            agent.prepared_evidence = prepared.answer.sources
            agent.context["evidence_chars"] = len(prepared.answer.context_text)
            agent.context["evidence_estimated_tokens"] = provider.count_tokens(prepared.answer.context_text,
                                                                             input_type="document")
        generate = partial(generate_decomposed_answer, prepared, generator)
        return _publish(prepared.answer, generate, diagnostic, corrective=corrective,
                        gate=publication_gate, children=plan.sub_questions), prepared.answer.sources
    if retrieval.results and not diagnostic.adaptive.diagnostics.context_count:
        if corrective is None:
            record_rag_status("insufficient_evidence")
            return TracedRAGResponse(question, INSUFFICIENT_EVIDENCE, [], retrieval.results, [], None,
                                     "insufficient_evidence", retrieval=retrieval), {}
        prepared = PreparedAnswer(question, retrieval.results, retrieval, "[]", {})
    else:
        prepared = prepare_answer(question, kb, retrieval.results, retrieval=retrieval,
                                  max_context_chars=runtime.context.max_chars, context_token_budget=token_budget)
    if agent is not None:
        agent.prepared_evidence = prepared.sources
        agent.context["evidence_chars"] = len(prepared.context_text)
        agent.context["evidence_estimated_tokens"] = provider.count_tokens(prepared.context_text, input_type="document")
    return _publish(prepared, partial(generate_answer, prepared, generator), diagnostic,
                    corrective=corrective, gate=publication_gate), prepared.sources


def _run_adaptive(question, kb, diagnostic, planner, runtime, options, make_pipeline,
                  rewrite_enabled, budget, token_budget, provider, corrective=None, search_scope=None):
    plan, rewrite = diagnostic.decomposition, diagnostic.rewrite
    children = plan.sub_questions if plan and plan.applied else ()
    auxiliary = tuple(child.question for child in children) or (
        rewrite.rewritten_queries if rewrite and rewrite.applied else ())
    budget = replace(budget, rewrite_calls=budget.rewrite_calls - (rewrite.llm_calls if rewrite else 0),
                     decomposition_calls=budget.decomposition_calls - (plan.llm_calls if plan else 0))
    selected = routed_options(diagnostic.routing, options) if diagnostic.routing is not None else options
    branches = 2 if selected.mode.hybrid else 1
    if auxiliary and (branches * (1 + len(auxiliary)) > min(budget.calls, budget.slots) or
                      any(provider.count_tokens(q, input_type="query") > provider.max_tokens for q in auxiliary)):
        _single_query_fallback(diagnostic, "adaptive_initial_budget")
        children, auxiliary = (), ()

    def rewrite_once():
        analysis = diagnostic.routing.analysis if diagnostic.routing else None
        diagnostic.rewrite = rewrite_query(question, planner, source_language=analysis.language if analysis else None)
        return diagnostic.rewrite

    def context_for(multi):
        if children:
            answer = prepare_decomposed_answer(plan, kb, multi, max_context_chars=runtime.context.max_chars,
                                               token_budget=token_budget).answer
            return answer.context_text, answer.sources
        context = build_context(multi.retrieval.results, max_chars=runtime.context.max_chars,
                                token_budget=token_budget)
        return context.text, {source.source_id: source.result for source in context.sources}

    def assess(multi):
        context_text, sources = context_for(multi)
        feedback = corrective.assess(context_text, (child.question for child in children))
        if diagnostic.progressive_budget is not None and corrective.run.final_assessment.evidence_status == "partial":
            return replace(feedback, preserve=tuple(logical_chunk_key(sources[source_id])
                                                   for source_id in corrective.run.final_assessment.supporting_source_ids))
        return feedback

    with stage("adaptive_retrieval") as trace:
        diagnostic.adaptive = adaptive_retrieve(
            question, kb, selected, make_pipeline, budget=budget, auxiliary=auxiliary, need_count=len(children),
            context_count=lambda multi: len(context_for(multi)[1]),
            rewrite=rewrite_once if rewrite_enabled and rewrite is None else None,
            evidence_feedback=assess if corrective is not None else None,
            search_scope=search_scope,
            recheck_before_rerank=diagnostic.progressive_budget is not None,
        )
        result = diagnostic.adaptive
        trace.metadata.update(adaptive_stop=result.termination_reason, retrieval_calls=result.retrieval_calls,
                              candidate_count=result.diagnostics.unique_candidate_count,
                              rerank_pairs=budget.rerank_pairs - result.diagnostics.remaining_budget.rerank_pairs,
                              candidate_slots=budget.slots - result.diagnostics.remaining_budget.slots)
    if children or auxiliary or diagnostic.rewrite and diagnostic.rewrite.applied:
        diagnostic.multi_query = result.retrieval
    return result.retrieval.retrieval
