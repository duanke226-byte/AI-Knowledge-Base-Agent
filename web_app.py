"""Local browser interface for the existing RAG pipeline."""

import os
import sqlite3
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

import streamlit as st
from dotenv import load_dotenv

from src.agent_orchestrator import AGENTIC_AUTO
from src.config import RuntimeConfig, active_credentials, load_config, use_runtime_config
from src.context_builder import ContextError
from src.corrective_rag import CorrectiveRAGResponse
from src.decomposition_rag import DecomposedRAGResponse
from src.embedding import EmbeddingError
from src.hybrid_retriever import HybridRetrievalError, HybridSearchResult, logical_chunk_key
from src.index_maintenance import IndexAlignmentError, IndexUnavailableError, require_sparse_index
from src.lifecycle import LifecycleError, list_knowledge_bases
from src.lifecycle_ui import render_management
from src.llm import DeepSeekProvider, LLMConfig, LLMError, LLMTimeoutError, MissingAPIKeyError
from src.multi_query_retrieval import MultiQueryBudgetError, MultiQueryRun
from src.observability import Trace, trace_scope
from src.query_router import AUTO_ROUTE, validate_auto_budget
from src.question_workflow import QuestionDiagnostics, index_lock, indexed_knowledge_bases as _knowledge_bases, run_question
from src.rag import Citation, RAGResponse, TracedRAGResponse
from src.resources import ResourceManager
from src.retrieval_pipeline import EvidenceResult, RerankingPipelineError, RetrievalMode, RetrievalOptions
from src.vector_store import DataIntegrityError, VectorStoreError


ROOT = Path(__file__).resolve().parent
DEFAULT_KB = "phase5"
STATUS = {
    "ok": "answered · 已回答",
    "answered": "answered · 已回答",
    "partial_evidence": "partial_evidence · 仅部分需求有足够证据",
    "no_evidence": "no_evidence · 无检索证据",
    "insufficient_evidence": "insufficient_evidence · 证据不足，无法确定",
    "no_citation": "no_citation · 答案未提供引用",
    "invalid_citation": "invalid_citation · 引用验证失败",
    "assessment_failed": "assessment_failed · 证据评价未完成",
    "generation_failed": "generation_failed · 答案生成失败",
    "generation_incomplete": "generation_incomplete · 模型回答被截断",
    "validation_failed": "validation_failed · 答案未验证",
    "unsupported_answer": "unsupported_answer · 答案未获证据支持",
    "conflicting_evidence": "conflicting_evidence · 证据冲突",
    "conversational": "conversational · 问候",
}


@dataclass
class Turn(QuestionDiagnostics):
    question: str
    response: RAGResponse | None = None
    error: str | None = None
    trace: Trace | None = None


@st.cache_resource
def _load_environment(path: Path, modified_ns: int = 0) -> None:
    key_was_present = "DEEPSEEK_API_KEY" in os.environ
    load_dotenv(path, override=False, interpolate=False)
    if not key_was_present and not os.environ.get("DEEPSEEK_API_KEY", "").strip():
        # An unfilled template must not mask a later first-time configuration.
        os.environ.pop("DEEPSEEK_API_KEY", None)


def _database_lock():
    return index_lock()


@st.cache_resource
def _resources() -> ResourceManager:
    # Streamlit keeps the manager across reruns. Only the manager caches model instances.
    return ResourceManager()


def _answer(question: str, kb: str, options: RetrievalOptions, config: LLMConfig, *,
            runtime: RuntimeConfig | None = None, auto_route: bool = False,
            rewrite_enabled: bool | None = None, decomposition_enabled: bool | None = None,
            adaptive_enabled: bool | None = None,
            corrective_enabled: bool | None = None,
            agentic_auto: bool = False,
            high_reliability: bool | None = None,
            diagnostics: QuestionDiagnostics | None = None) -> RAGResponse:
    runtime = runtime or load_config("web")
    planner = (DeepSeekProvider(replace(config, max_output_tokens=min(config.max_output_tokens, 512)))
               if auto_route or agentic_auto else None)
    return run_question(question, kb, DeepSeekProvider(config), runtime=runtime, retrieval=options, auto_route=auto_route,
                        planner=planner, resources=_resources(), operation_lock=_database_lock(),
                        rewrite_enabled=rewrite_enabled, decomposition_enabled=decomposition_enabled,
                        adaptive_enabled=adaptive_enabled,
                        corrective_enabled=corrective_enabled,
                        agentic_auto=agentic_auto,
                        high_reliability=high_reliability,
                        diagnostics=diagnostics).response


def _view(text: str) -> str:
    # Keep a credential out of displayed text even if entered in the chat box.
    for key in sorted(active_credentials(), key=len, reverse=True):
        text = text.replace(key, "••••")
    return text


def _source_label(hit: EvidenceResult) -> str:
    chunk = hit.chunk
    page = f"物理第 {chunk.page_number} 页" if chunk.page_number is not None else "未提供页码"
    return f"{chunk.source_name} · {page} · 字符 [{chunk.start_offset}, {chunk.end_offset})"


def _show_source(hit: EvidenceResult) -> None:
    st.text(_view(_source_label(hit)))
    st.text(_view(f"文档实例 {hit.document_instance_id}\n切片 {hit.chunk.chunk_id}"))
    st.text(_view(hit.chunk.text))


def _show_diagnostics(response: TracedRAGResponse, context_hits, verified) -> None:
    run = response.retrieval
    context_ids = {logical_chunk_key(hit): source_id for source_id, hit in context_hits.items()}
    cited_keys = {logical_chunk_key(hit) for hit in verified.values()}
    rerank_time = "N/A" if run.rerank_seconds is None else f"{run.rerank_seconds:.3f} 秒"
    st.caption(f"模式 {run.options.mode.value} · 检索 {run.retrieval_seconds:.3f} 秒 · 重排序 {rerank_time}")
    rows = []
    for candidate in sorted(run.candidates, key=lambda row: row.final_rank or len(run.candidates) + 1):
        key = logical_chunk_key(candidate.hit)
        scores = {"Cosine": candidate.dense_score, "BM25": candidate.sparse_score,
                  "RRF": candidate.rrf_score, "Reranker logit": candidate.reranker_score}
        rows.append({
            "来源": _view(candidate.hit.chunk.source_name),
            "切片": _view(candidate.hit.chunk.chunk_id),
            "Dense 名次": str(candidate.dense_rank or "N/A"),
            "Sparse 名次": str(candidate.sparse_rank or "N/A"),
            **{label: "N/A" if value is None else f"{value:.6f}" for label, value in scores.items()},
            "最终名次": str(candidate.final_rank or "N/A"),
            "Context": context_ids.get(key, "未进入"),
            "引用": "是" if key in cited_keys else "否",
        })
    if rows:
        st.dataframe(rows, hide_index=True, alt="本轮候选的各路分数、最终名次、上下文来源 ID 和引用状态")


def _show_trace(trace: Trace | None) -> None:
    if trace is None:
        return
    st.caption(f"Trace {trace.trace_id} · 总耗时 {trace.total_duration_ms:.1f} ms")
    for name, label in (("retrieval", "检索"), ("reranking", "重排序"), ("llm_generation", "LLM")):
        duration = next((span.duration_ms for span in trace.stages if span.stage_name == name), None)
        st.caption(f"{label} · " + ("N/A" if duration is None else f"{duration:.1f} ms"))
    known = [row["total_tokens"] for row in trace.usage if row["total_tokens"] is not None]
    st.caption(f"Token · {sum(known) if known else 'N/A'}")


def _show_answer(response: RAGResponse, trace: Trace | None = None) -> None:
    quality = response.quality
    answer = response.answer
    if quality.publication == "withheld" and response.status in {"invalid_citation", "no_citation"}:
        answer = "引用检查未通过，本轮未发布回答。"
    st.text(_view(answer))
    label = "已生成回答" if response.status == "answered" else STATUS.get(response.status, response.status)
    st.caption(_view(f"{label} · {response.model or '未调用模型'}"))
    st.caption(f"执行 {quality.execution} · 生成 {quality.generation} · 引用 {quality.citation} · "
               f"语义 {quality.semantic} · 任务 {quality.task} · 发布 {quality.publication}")
    dimensions = quality.dimensions
    st.caption(f"原稿验证 · 事实支持 {dimensions.faithfulness} · 切题 {dimensions.answer_relevancy} · "
               f"需求覆盖 {dimensions.requirement_coverage} · 条件保留 {dimensions.constraint_preservation}")
    for need in quality.needs:
        state = ("已验证部分内容" if need.verified and need.coverage == "partial" else
                 "已验证回答" if need.verified else "已回答，尚未验证" if need.answered else
                 "覆盖未知" if need.answered is None else "未完成")
        citations = " ".join(f"[{source}]" for source in need.source_ids)
        st.text(_view(f"{need.need} · {state} · 证据 {need.evidence} {citations} {need.reason or ''}".strip()))
    if response.invalid_source_ids:
        st.error(_view("引用验证失败：" + "、".join(response.invalid_source_ids or [])))
    if isinstance(response, (DecomposedRAGResponse, CorrectiveRAGResponse)):
        context_hits = response.context_sources
    else:
        context_hits = dict(zip(response.used_source_ids,
                                response.retrieved_results[:len(response.used_source_ids)], strict=True))
    verified = {}
    for citation in response.citations:
        hit = context_hits.get(citation.source_id)
        if hit is None:
            continue
        chunk = hit.chunk
        expected = Citation(citation.source_id, chunk.source_name, chunk.page_number,
                            hit.document_instance_id, chunk.chunk_id, chunk.start_offset, chunk.end_offset)
        if citation == expected:
            verified[citation.source_id] = hit
    if response.status != "insufficient_evidence":
        with st.expander("查看引用证据"):
            if not verified:
                st.caption("本轮没有可映射的引用。")
            for source_id, hit in verified.items():
                st.text(f"[{source_id}]")
                _show_source(hit)
    with st.expander("查看全部检索结果"):
        _show_trace(trace)
        if isinstance(response, TracedRAGResponse):
            _show_diagnostics(response, context_hits, verified)
        if not response.retrieved_results:
            st.caption("本轮没有检索结果。")
        ids_by_chunk = {logical_chunk_key(hit): key for key, hit in context_hits.items()}
        for rank, hit in enumerate(response.retrieved_results, start=1):
            source_id = ids_by_chunk.get(logical_chunk_key(hit))
            if response.status == "insufficient_evidence":
                label = "已检索，但不足以支持回答"
            else:
                label = f"[{source_id}] 已被模型引用" if source_id in verified else "已检索但未被模型引用"
            st.text(f"第 {rank} 项 · {label}")
            _show_source(hit)


_ROUTE_REASONS = {
    "pure_greeting": "整句是普通问候",
    "retrieval_required": "Python 要求检索证据",
    "query_analysis_invalid": "分析输出未通过结构校验",
    "query_analysis_api_failure": "分析 API 调用失败",
    "route_invalid_or_over_budget": "检索建议无效或超出预算",
    "index_inconsistent": "Dense 与 Sparse 索引不一致，需要检查双索引",
    "sparse_index_unavailable": "Sparse 索引缺失、不可读或不兼容",
    "reranker_unavailable": "重排序模型不可用或执行失败",
}


def _show_assistant(turn: Turn) -> None:
    if turn.error:
        st.error(turn.error)
        if turn.trace is not None:
            with st.expander("请求诊断"):
                _show_trace(turn.trace)
    elif turn.response is not None:
        _show_answer(turn.response, turn.trace)
    if (agent := turn.agent) is not None:
        with st.expander("查看 Agentic Auto 执行"):
            st.caption(f"{agent.execution_status} · {agent.selected_strategy or '无需检索'} · {agent.termination_reason}")
            st.caption(f"证据 {agent.evidence_status or '未评价'} · 答案 {agent.validation_status or '未验证'}")
            for transition in agent.state_transitions:
                st.text(f"{transition.state} · {transition.action} · {transition.reason}")
            for tool in agent.executed_tools:
                st.text(f"{tool.name} · {tool.status} · {tool.seconds:.3f} 秒"
                        + (f" · {tool.error}" if tool.error else ""))
            tokens = [row["total_tokens"] for row in agent.model_usage if row["total_tokens"] is not None]
            st.caption(f"总耗时 {agent.latency:.3f} 秒 · Token {sum(tokens) if tokens else 'N/A'}")
    if (routing := turn.routing) is not None:
        with st.expander("查看自动路由"):
            analysis, decision = routing.analysis, routing.decision
            st.caption(f"Router Prompt · {routing.prompt_version}")
            st.text(f"问题类型 {analysis.intent if analysis else 'N/A'} · 复杂度 {analysis.complexity if analysis else 'N/A'}")
            st.text(f"推荐 {routing.recommended_mode or 'N/A'} · 执行 {decision.retrieval_mode or '无需检索'}")
            st.text(_view(_ROUTE_REASONS.get(decision.decision_reason, decision.decision_reason)))
            if analysis is not None:
                st.text(_view(analysis.reasoning_summary))
            st.text(f"建议改写 {'是' if decision.requires_rewrite else '否'} · "
                    f"建议拆解 {'是' if decision.requires_decomposition else '否'} · "
                    f"降级 {'是' if decision.fallback_used else '否'}")
            st.caption(f"路由耗时 {routing.latency_ms:.1f} ms · 路由 Token "
                       f"{routing.total_tokens if routing.total_tokens is not None else 'N/A'}")
    if (rewrite := turn.rewrite) is not None:
        with st.expander("查看查询改写与融合"):
            st.text(_view(f"原始问题 {rewrite.original_query}"))
            if rewrite.rewrite_reason:
                st.text(_view(f"改写理由 {rewrite.rewrite_reason}"))
            accepted = iter(rewrite.rewritten_queries)
            for check in rewrite.query_checks:
                status = "通过" if check.accepted else "拒绝"
                st.caption(f"辅助查询 {check.position} · {status} · {check.reason}")
                if check.accepted:
                    st.text(_view(next(accepted)))
            if rewrite.fallback_reason:
                st.caption(f"降级 · {rewrite.fallback_reason}")
            total_tokens = rewrite.usage["total_tokens"]
            tokens = total_tokens if total_tokens is not None else "N/A"
            st.caption(f"改写 {rewrite.llm_seconds:.3f} 秒 · Token {tokens}")
            if turn.multi_query is not None:
                _show_query_candidates(turn.multi_query)
            elif turn.response is not None:
                st.text(_view(f"执行 · {rewrite.original_query}"))
    if (plan := turn.decomposition) is not None:
        with st.expander("查看问题拆解与证据覆盖"):
            st.text(_view(f"原始问题 {plan.original_query}"))
            if turn.planning_strategy == "decomposition_over_rewrite":
                st.caption("同时建议改写和拆解，本轮优先拆解。")
            if plan.decomposition_reason:
                st.text(_view(plan.decomposition_reason))
            if plan.fallback_reason:
                st.caption(f"回退原题 · {plan.fallback_reason}")
            tokens = plan.usage["total_tokens"]
            st.caption(f"拆解 {plan.latency:.3f} 秒 · Token {tokens if tokens is not None else 'N/A'}")
            for child in plan.sub_questions:
                st.text(_view(f"{child.sub_question_id} · {child.question}"))
                st.caption(_view(f"信息需求 · {child.information_need}"))
            if turn.multi_query is not None:
                _show_query_candidates(turn.multi_query)
            if isinstance(turn.response, DecomposedRAGResponse):
                labels = {"supported": "模型给出带有效引用的回答", "insufficient_evidence": "证据不足",
                          "not_evaluated": "未评估", "invalid_citation": "引用无效", "no_citation": "缺少引用"}
                for row in turn.response.coverage:
                    context = "、".join(row.context_source_ids) or "无"
                    citations = "、".join(row.cited_source_ids) or "无"
                    st.caption(f"{row.sub_question.sub_question_id} · 候选 {row.candidate_count} · "
                               f"入选 Context {context} · {labels[row.answer_status]} · 引用 {citations}")
                for source_id, hit in turn.response.context_sources.items():
                    st.text(_view(f"[{source_id}] · {_source_label(hit)}"))


    if (adaptive := turn.adaptive) is not None:
        with st.expander("查看自适应检索"):
            st.caption(f"{adaptive.initial_strategy} → {adaptive.final_strategy} · {adaptive.termination_reason}")
            st.caption(f"初始候选 {adaptive.initial_diagnostics.unique_candidate_count} · "
                       f"最终候选 {adaptive.diagnostics.unique_candidate_count} · {adaptive.latency:.3f} 秒")
            for rank, hit in enumerate(adaptive.initial_ranked, 1):
                st.text(_view(f"初始第 {rank} 项 · {_source_label(hit)}"))
            for attempt in adaptive.executed_actions:
                budget = attempt.budget_remaining
                st.text(f"{attempt.action} · {attempt.decision_reason} · 新增 {attempt.added_candidates} · "
                        f"剩余调用 {budget.calls} / 槽位 {budget.slots} / 重排对 {budget.rerank_pairs}")
                for rank, hit in enumerate(attempt.ranked_candidates, 1):
                    st.text(_view(f"{rank} · {_source_label(hit)}"))
                if attempt.retrieval is not None:
                    _show_query_candidates(attempt.retrieval)
            if adaptive.usage:
                st.caption(f"追加改写 Token · {adaptive.usage.get('total_tokens') or 'N/A'}")


    if (corrective := turn.corrective) is not None and corrective.final_assessment is not None:
        with st.expander("查看证据评价与答案验证"):
            for index, assessment in enumerate(corrective.assessments, 1):
                usage = (assessment.usage or {}).get("total_tokens", "N/A")
                st.caption(f"评价 {index} · {assessment.evidence_status} · {assessment.latency:.3f} 秒 · Token {usage}")
                for need in assessment.information_needs:
                    st.text(_view(f"{need.status} · {need.need} · {', '.join(need.source_ids)}"))
            final = corrective.final_assessment
            st.caption(f"最终证据状态 · {final.evidence_status} · 剩余评价 {corrective.evidence_calls_remaining}")
            if final.error:
                st.caption(_view(final.error))
            if (validation := corrective.validation) is not None:
                usage = (validation.usage or {}).get("total_tokens", "N/A")
                st.caption(f"答案验证 · {validation.status} · {validation.latency:.3f} 秒 · Token {usage}")
                st.text(_view(validation.reason))
                for unit in validation.units:
                    st.caption(f"第 {unit.id} 段 · {unit.status} · {', '.join(unit.source_ids)}")


def _show_query_candidates(multi: MultiQueryRun) -> None:
    st.caption(f"候选融合 {multi.fusion_seconds:.3f} 秒")
    for position, executed in enumerate(multi.queries, 1):
        st.text(_view(f"执行 {position} · {executed.query}"))
        st.caption(f"{len(executed.hits)} 个候选 · {executed.seconds:.3f} 秒")
        for rank, hit in enumerate(executed.hits, 1):
            scores = f"Cosine {hit.score:.6f}"
            if isinstance(hit, HybridSearchResult):
                dense = f"#{hit.dense_rank} / {hit.dense_score:.6f}" if hit.dense_score is not None else "N/A"
                sparse = f"#{hit.sparse_rank} / {hit.sparse_score:.6f}" if hit.sparse_score is not None else "N/A"
                scores = f"Cosine {dense} · BM25 {sparse} · 单查询 RRF {hit.rrf_score:.6f}"
            st.text(_view(f"{rank} · {_source_label(hit)} · {scores}"))
    for item in multi.fused:
        st.text(_view(f"融合第 {item.fusion_rank} · {_source_label(item.hit)} · "
                      f"RRF {item.rrf_score:.6f} · 最终 {item.final_rank or '未入选'}"))


def _show_turn(turn: Turn) -> None:
    with st.chat_message("user"):
        st.text(_view(turn.question))
    with st.chat_message("assistant"):
        _show_assistant(turn)


def main() -> None:
    st.set_page_config(page_title="AI Knowledge Base Agent")
    env_path = ROOT / ".env"
    if env_path.is_file():
        _load_environment(env_path, env_path.stat().st_mtime_ns)
    try:
        runtime = load_config("web")
    except (ValueError, OSError) as exc:
        st.error(f"运行配置无效：{exc}")
        return
    with use_runtime_config(runtime):
        _render(runtime)


def _render(runtime: RuntimeConfig) -> None:
    config = runtime.llm
    has_key = runtime.api_key_configured
    turns = st.session_state.setdefault("turns", [])
    session_id = st.session_state.setdefault("trace_session_id", uuid4().hex)
    dense_path, sparse_path = runtime.dense_path, runtime.sparse_path
    page = st.sidebar.radio("工作区", ("问答", "知识库管理"), key="workspace-page")
    if page == "知识库管理":
        try:
            legacy_ids = _knowledge_bases(dense_path)
        except FileNotFoundError:
            legacy_ids = []
        except sqlite3.Error:
            st.error("Qdrant 注册表读取失败。")
            return
        provider = _resources().embedding(runtime.embedding)
        render_management(dense_path, sparse_path, provider, _database_lock(), legacy_ids)
        return
    with st.sidebar:
        st.subheader("AI Knowledge Base Agent")
        if st.button("新建对话", width="stretch"):
            turns.clear()
        st.caption(f"模型 · {config.model}")
        st.caption("API Key · 已配置" if has_key else "API Key · 未配置")
        try:
            bases = _knowledge_bases(dense_path)
            st.caption("Qdrant · 本地数据库可读取")
        except FileNotFoundError:
            st.error("Qdrant 数据库不存在或不完整。请检查 RAG_DENSE_PATH 或默认数据库路径。")
            bases = []
        except sqlite3.Error:
            st.error("Qdrant 注册表读取失败。")
            bases = []
        else:
            if not bases:
                st.warning("知识库不存在或为空。")
        managed = {base["id"]: base for base in list_knowledge_bases(runtime.lifecycle_path)}
        # The old picker was derived from the vector store, so empty managed KBs have no chat option.
        bases = [key for key in bases if key not in managed or managed[key]["status"] == "active"]
        default_index = bases.index(DEFAULT_KB) if DEFAULT_KB in bases else (0 if bases else None)
        kb = st.selectbox("当前知识库", bases, index=default_index,
                          format_func=lambda key: _view(managed[key]["name"] if key in managed else key))
        selected_mode = st.selectbox("Retrieval Mode", [*RetrievalMode, AUTO_ROUTE, AGENTIC_AUTO], format_func=str,
                                     key="retrieval-mode")
        auto_route = selected_mode == AUTO_ROUTE
        agentic_auto = selected_mode == AGENTIC_AUTO
        routed = auto_route or agentic_auto
        rewrite_enabled = st.checkbox("Query Rewrite", value=runtime.query_rewrite_enabled,
                                      disabled=not auto_route, key="query-rewrite")
        decomposition_enabled = st.checkbox(
            "Query Decomposition", value=runtime.query_decomposition_enabled, disabled=not auto_route,
            key="query-decomposition", help="自动路由建议拆解时，将独立的信息需求分别检索。")
        adaptive_enabled = st.checkbox("Adaptive Retrieval", value=runtime.adaptive_retrieval_enabled,
                                       disabled=not auto_route, key="adaptive-retrieval")
        corrective_enabled = st.checkbox("Corrective RAG", value=runtime.corrective_rag_enabled,
                                         disabled=not auto_route, key="corrective-rag")
        high_reliability = st.checkbox("高可靠性回答", value=runtime.high_reliability_enabled, key="high-reliability",
                                       help="要求证据评价和语义验答通过后才发布。")
        mode = RetrievalMode.DENSE if routed else selected_mode
        st.caption(f"Embedding · {runtime.embedding.model_name}")
        st.caption(f"Reranker · {runtime.reranker.model_name if routed or mode.reranked else '未启用'}")
        dense_k = st.slider("Dense Candidate K", 1, 100, runtime.retrieval.dense_candidate_k,
                            disabled=not routed and mode == RetrievalMode.DENSE)
        sparse_k = st.slider("Sparse Candidate K", 1, 100, runtime.retrieval.sparse_candidate_k,
                             disabled=not routed and not mode.hybrid)
        final_k = st.slider("Final Top-K", 1, 100, runtime.retrieval.final_top_k)
        rrf = st.number_input("RRF constant", min_value=1, max_value=1_000_000, value=runtime.retrieval.rrf_constant,
                              disabled=not routed and not mode.hybrid)
        settings_error = None
        try:
            options = replace(runtime.retrieval, mode=mode, dense_candidate_k=dense_k,
                              sparse_candidate_k=sparse_k, final_top_k=final_k, rrf_constant=rrf)
            if routed:
                validate_auto_budget(options)
            if agentic_auto and final_k > 60:
                raise ValueError("Agentic Auto 的 Final Top-K 不得超过候选总预算 60。")
            if mode.hybrid:
                require_sparse_index(sparse_path)
        except (ValueError, OSError) as exc:
            settings_error = str(exc) if isinstance(exc, ValueError) else "Sparse 索引不可访问。"
            st.error(settings_error)

    st.title("知识库问答")
    if not has_key:
        st.warning("API Key 未配置。请在 VS Code 中编辑项目根目录 .env，保存后刷新网页。")
    for turn in turns:
        _show_turn(turn)
    question = st.chat_input("向知识库提问", disabled=not has_key or not kb or bool(settings_error),
                             submit_mode="disable")
    if not question or not question.strip() or not has_key or not kb or settings_error:
        return
    if _view(question) != question:
        st.error("问题包含当前凭据，已阻止发送。")
        return
    with st.chat_message("user"):
        st.text(_view(question))
    turn = Turn(question)
    with st.chat_message("assistant"):
        with st.spinner("正在检索证据并生成回答…"):
            try:
                with trace_scope("rag", knowledge_base_id=kb, retrieval_mode=selected_mode,
                                 session_id=session_id) as trace:
                    turn.trace = trace
                    turn.response = _answer(question, kb, options, config, runtime=runtime, auto_route=auto_route,
                                            rewrite_enabled=None if agentic_auto else rewrite_enabled,
                                            decomposition_enabled=None if agentic_auto else decomposition_enabled,
                                            adaptive_enabled=None if agentic_auto else adaptive_enabled,
                                            corrective_enabled=None if agentic_auto else corrective_enabled,
                                            agentic_auto=agentic_auto,
                                            high_reliability=high_reliability,
                                            diagnostics=turn)
            except MissingAPIKeyError:
                turn.error = "API Key 未配置。"
            except LLMTimeoutError:
                turn.error = "DeepSeek 模型请求超时。"
            except LLMError:
                turn.error = "DeepSeek API 调用失败。请检查配置或稍后重试。"
            except FileNotFoundError:
                turn.error = "Qdrant 数据库不存在或不完整。"
            except DataIntegrityError:
                turn.error = "来源正文完整性验证失败。"
            except (IndexUnavailableError, IndexAlignmentError, MultiQueryBudgetError, RerankingPipelineError,
                    LifecycleError) as exc:
                turn.error = str(exc)
            except HybridRetrievalError:
                turn.error = "Hybrid 检索失败，请核对两套索引及候选来源。"
            except (EmbeddingError, VectorStoreError, ContextError, sqlite3.Error, OSError):
                turn.error = "检索或证据构造失败。请检查知识库、模型缓存和数据库占用情况。"
            except Exception:
                turn.error = "应用处理请求失败。"
        turns.append(turn)
        _show_assistant(turn)


if __name__ == "__main__":
    main()
