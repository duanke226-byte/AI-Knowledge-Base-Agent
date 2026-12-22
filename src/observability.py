"""Privacy-minimized, best-effort local traces for RAG and operation tasks."""

import json
import logging
import math
import re
import sqlite3
from collections.abc import Mapping
from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import wraps
from inspect import signature
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from .config import OBSERVABILITY_PATH as DEFAULT_DB, active_credentials, observability_settings

LOGGER = logging.getLogger(__name__)
CURRENT: ContextVar["Trace | None"] = ContextVar("observability_trace", default=None)
STAGE_OBSERVER: ContextVar[object | None] = ContextVar("stage_observer", default=None)
TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")
METADATA_FIELDS = frozenset({
    "operation", "target_id", "knowledge_base_id", "document_id", "version_id",
    "from_status", "to_status", "dense_status", "sparse_status", "exception_class", "cause_class",
    "provider", "model", "model_revision", "device", "role", "prompt_version",
    "candidate_count", "context_count", "citation_count", "invalid_count", "batch_size",
    "query_chars", "answer_chars", "top_k", "rrf_constant", "case_count",
    "detected_intent", "selected_retrieval_mode", "fallback_used", "routing_latency", "routing_token_usage",
    "rewrite_calls", "rewrite_count", "rewrite_item_1", "rewrite_item_2",
    "fallback_reason", "query_count", "query_index", "unique_candidates",
    "original_only_candidates", "rewrite_added_candidates",
    "sub_question_count", "decomposition_calls", "planning_strategy",
    "candidate_covered_count", "context_covered_count", "supported_count", "candidate_budget", "candidate_slots",
    "adaptive_action", "adaptive_stop", "retrieval_calls", "rerank_pairs",
    "evidence_status", "validation_status",
    "agent_status", "agent_termination", "tool_calls",
})
_ERROR_TYPES = {
    "IndexUnavailableError": "sparse_index_missing", "IndexAlignmentError": "index_inconsistent",
    "DataIntegrityError": "index_inconsistent", "HybridRetrievalError": "retrieval_error",
    "VectorStoreError": "retrieval_error", "EmbeddingError": "retrieval_error",
    "RerankingPipelineError": "reranker_error", "RerankerError": "reranker_error",
    "ContextError": "context_error", "MissingAPIKeyError": "llm_auth_error",
    "LLMAuthenticationError": "llm_auth_error", "LLMRateLimitError": "llm_rate_limit",
    "LLMTimeoutError": "llm_timeout", "LLMNetworkError": "llm_network_error",
    "LLMServerError": "llm_server_error", "LLMResponseError": "llm_response_error",
    "JudgeOutputError": "llm_response_error", "LifecycleError": "lifecycle_error",
    "EvidenceIntegrityError": "citation_error",
}
_STAGE_ERRORS = {
    "retrieval": "retrieval_error", "dense_retrieval": "retrieval_error",
    "sparse_retrieval": "retrieval_error", "hybrid_fusion": "retrieval_error",
    "reranking": "reranker_error", "context_build": "context_error",
    "llm_generation": "llm_response_error", "llm_judge": "llm_response_error",
    "query_understanding": "llm_response_error", "query_routing": "route_error",
    "llm_rewrite": "llm_response_error", "query_rewrite": "rewrite_error",
    "multi_query_retrieval": "retrieval_error", "candidate_fusion": "retrieval_error",
    "query_decomposition": "decomposition_error", "llm_decomposition": "llm_response_error",
    "sub_question_retrieval": "retrieval_error", "evidence_coverage": "context_error",
    "citation_validation": "citation_error", "lifecycle_operation": "lifecycle_error",
    "lifecycle_index": "lifecycle_error", "lifecycle_delete": "lifecycle_error",
    "lifecycle_publish": "lifecycle_error", "lifecycle_verify": "lifecycle_error",
    "evaluation_task": "evaluation_error",
}
_SENSITIVE = re.compile(r"(?i)authorization|bearer\s|api[_ -]?key|\.env\b|sk-[\w-]{8,}")
_LABEL = re.compile(r"[\w ./+:-]{1,200}")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS traces(
 trace_id TEXT PRIMARY KEY, request_id TEXT NOT NULL, parent_trace_id TEXT, session_id TEXT,
 kind TEXT NOT NULL, knowledge_base_id TEXT, retrieval_mode TEXT, started_at TEXT NOT NULL,
 completed_at TEXT NOT NULL, total_duration_ms REAL NOT NULL, final_status TEXT NOT NULL,
 error_type TEXT, error_message TEXT
);
CREATE INDEX IF NOT EXISTS traces_by_start ON traces(started_at DESC, trace_id);
CREATE TABLE IF NOT EXISTS trace_stages(
 trace_id TEXT NOT NULL REFERENCES traces(trace_id), seq INTEGER NOT NULL, stage_name TEXT NOT NULL,
 started_at TEXT NOT NULL, completed_at TEXT NOT NULL, duration_ms REAL NOT NULL,
 status TEXT NOT NULL, error_type TEXT, metadata TEXT NOT NULL, PRIMARY KEY(trace_id, seq)
);
CREATE TABLE IF NOT EXISTS llm_usage(
 trace_id TEXT NOT NULL REFERENCES traces(trace_id), seq INTEGER NOT NULL, role TEXT NOT NULL,
 provider TEXT, model TEXT, prompt_tokens INTEGER, completion_tokens INTEGER, total_tokens INTEGER,
 latency_ms REAL NOT NULL, status TEXT NOT NULL, PRIMARY KEY(trace_id, seq)
);
"""


def database_path() -> Path:
    return observability_settings().path


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def safe_label(value: object) -> str | None:
    """Identifiers only. Drop credential-like values and truncate accepted labels."""
    if not isinstance(value, str):
        return None
    if any(secret in value for secret in active_credentials()) or _SENSITIVE.search(value):
        return None
    label = value[:128]
    return label if _LABEL.fullmatch(label) else None


def _clean_metadata(values: Mapping) -> dict:
    clean = {}
    for key, value in values.items():
        if key not in METADATA_FIELDS:
            continue
        if type(value) is str:
            clean[key] = safe_label(value)
        elif value is None or type(value) is bool or type(value) is int and abs(value) < 2**53:
            clean[key] = value
        elif type(value) is float and math.isfinite(value):
            clean[key] = value
    return clean


def _error(exc: Exception, stage_name: str | None = None) -> str:
    for cls in type(exc).__mro__:
        if cls.__name__ in _ERROR_TYPES:
            return _ERROR_TYPES[cls.__name__]
    return _STAGE_ERRORS.get(stage_name, "unknown_error")


@dataclass
class Stage:
    stage_name: str
    started_at: str = field(default_factory=_utc)
    completed_at: str = ""
    duration_ms: float = 0.0
    status: str = "ok"
    error_type: str | None = None
    metadata: dict = field(default_factory=dict)

    def failed(self, error_type: str) -> None:
        self.status, self.error_type = "failed", error_type


@dataclass
class Trace:
    kind: str
    knowledge_base_id: str | None
    retrieval_mode: str | None
    session_id: str | None
    parent_trace_id: str | None
    trace_id: str = field(default_factory=lambda: uuid4().hex)
    request_id: str = field(default_factory=lambda: uuid4().hex)
    started_at: str = field(default_factory=_utc)
    completed_at: str = ""
    total_duration_ms: float = 0.0
    final_status: str = "ok"
    error_type: str | None = None
    error_message: str | None = None
    stages: list[Stage] = field(default_factory=list)
    usage: list[dict] = field(default_factory=list)

    def failed(self, error_type: str) -> None:
        self.final_status = "failed"
        self.error_type = error_type
        # Retain a bounded stable diagnostic, never arbitrary exception text.
        self.error_message = error_type.replace("_", " ")[:128]


def _persist(trace: Trace, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=0.1)) as db, db:
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript(_SCHEMA)
        db.execute("INSERT INTO traces VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", (
            trace.trace_id, trace.request_id, trace.parent_trace_id, trace.session_id, trace.kind,
            trace.knowledge_base_id, trace.retrieval_mode, trace.started_at, trace.completed_at,
            trace.total_duration_ms, trace.final_status, trace.error_type, trace.error_message,
        ))
        db.executemany("INSERT INTO trace_stages VALUES (?,?,?,?,?,?,?,?,?)", (
            (trace.trace_id, seq, item.stage_name, item.started_at, item.completed_at, item.duration_ms,
             item.status, item.error_type, json.dumps(_clean_metadata(item.metadata), ensure_ascii=False))
            for seq, item in enumerate(trace.stages)
        ))
        db.executemany("INSERT INTO llm_usage VALUES (?,?,?,?,?,?,?,?,?,?)", (
            (trace.trace_id, seq, row["role"], row["provider"], row["model"], row["prompt_tokens"],
             row["completion_tokens"], row["total_tokens"], row["latency_ms"], row["status"])
            for seq, row in enumerate(trace.usage)
        ))


@contextmanager
def trace_scope(kind: str, *, knowledge_base_id=None, retrieval_mode=None, session_id=None):
    settings = observability_settings()
    parent = CURRENT.get()
    trace = Trace(kind, safe_label(knowledge_base_id), safe_label(retrieval_mode), safe_label(session_id),
                  parent.trace_id if parent else None)
    token = CURRENT.set(trace)
    start = perf_counter()
    try:
        yield trace
    except Exception as exc:
        stage_error = next((item.error_type for item in reversed(trace.stages) if item.error_type), None)
        trace.failed(stage_error or _error(exc))
        raise
    finally:
        trace.completed_at = _utc()
        trace.total_duration_ms = (perf_counter() - start) * 1000
        CURRENT.reset(token)
        if settings.enabled:
            try:
                _persist(trace, settings.path)
            except Exception as exc:
                LOGGER.warning("observability_write_failed trace_id=%s exception_class=%s",
                               trace.trace_id, safe_label(type(exc).__name__))


@contextmanager
def stage(name: str, **metadata):
    trace = CURRENT.get()
    item = Stage(name, metadata=metadata)
    if trace is None:
        yield item
        return
    trace.stages.append(item)
    start = perf_counter()
    observer = STAGE_OBSERVER.get()
    ticket = None
    try:
        if observer is not None:
            ticket = observer.enter(item)
        yield item
    except Exception as exc:
        item.failed(_error(exc, name))
        item.metadata["exception_class"] = type(exc).__name__
        if exc.__cause__ is not None:
            item.metadata["cause_class"] = type(exc.__cause__).__name__
        raise
    finally:
        item.completed_at = _utc()
        item.duration_ms = (perf_counter() - start) * 1000
        if observer is not None:
            observer.leave(ticket, item)


def timed(name: str):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            if CURRENT.get() is None:
                return function(*args, **kwargs)
            with stage(name):
                return function(*args, **kwargs)
        return wrapped
    return decorate


def identify_knowledge_base(kb: str) -> None:
    trace = CURRENT.get()
    if trace is not None and trace.knowledge_base_id is None:
        trace.knowledge_base_id = safe_label(kb)


def observe_llm_call(provider, call, *, role="generator", prompt_version=None):
    trace = CURRENT.get()
    if trace is None:
        return call()
    backend = provider
    # Evaluation recorders and the Judge share the existing provider contract.
    for _ in range(3):
        embedded = getattr(backend, "provider", None)
        if not callable(getattr(embedded, "generate", None)):
            break
        backend = embedded
    config = getattr(backend, "config", None)
    response = None
    error_details = {}
    stage_name = {"generator": "llm_generation", "router": "query_understanding",
                  "rewriter": "llm_rewrite", "decomposer": "llm_decomposition",
                  "evidence_evaluator": "llm_evidence_evaluation",
                  "answer_validator": "llm_answer_validation"}.get(role, "llm_judge")
    with stage(stage_name, role=role,
               prompt_version=prompt_version, provider=getattr(config, "provider", None),
               model=getattr(config, "model", None)) as span:
        start = perf_counter()
        try:
            response = call()
            span.metadata["provider"] = getattr(response, "provider", span.metadata.get("provider"))
            span.metadata["model"] = getattr(response, "model", span.metadata.get("model"))
            return response
        except Exception as exc:
            details = getattr(exc, "metadata", None)
            if isinstance(details, dict):
                error_details = details
                span.metadata["model"] = details.get("model") or span.metadata.get("model")
            raise
        finally:
            usage = getattr(response, "usage", None) if response is not None else error_details.get("usage")
            counts = {}
            for field_name, alias in zip(TOKEN_FIELDS, ("input_tokens", "output_tokens", "total_tokens"), strict=True):
                value = usage.get(field_name, usage.get(alias)) if isinstance(usage, dict) else None
                counts[field_name] = value if type(value) is int and 0 <= value < 2**53 else None
            trace.usage.append({"role": role, "provider": safe_label(span.metadata.get("provider")),
                                "model": safe_label(span.metadata.get("model")), **counts,
                                "latency_ms": (perf_counter() - start) * 1000,
                                "status": "ok" if response is not None else "failed"})


def observed_generation(provider, messages):
    return observe_llm_call(provider, lambda: provider.generate(messages))


def record_rag_status(status: str) -> None:
    trace = CURRENT.get()
    if trace is not None and trace.kind == "rag":
        error = {
            "invalid_citation": "citation_error", "no_citation": "citation_error",
            "assessment_failed": "evidence_assessment_failed", "generation_failed": "generation_failed",
            "generation_incomplete": "generation_incomplete",
            "validation_failed": "answer_validation_failed", "unsupported_answer": "unsupported_answer",
        }.get(status)
        if error is not None and trace.error_type is None:
            trace.failed(error)
        trace.final_status = status


def observe_rag(function):
    @wraps(function)
    def wrapped(query, knowledge_base_id, provider, vector_store, llm_provider, **kwargs):
        strategy = kwargs.get("retrieval_strategy")
        mode = getattr(getattr(strategy, "options", None), "mode", "Dense")
        mode = getattr(mode, "value", mode)

        parent = CURRENT.get()
        if parent and parent.kind == "rag":
            return function(query, knowledge_base_id, provider, vector_store, llm_provider, **kwargs)
        with trace_scope("rag", knowledge_base_id=knowledge_base_id, retrieval_mode=mode):
            return function(query, knowledge_base_id, provider, vector_store, llm_provider, **kwargs)
    return wrapped


def operation(kind: str, *, name: str | None = None):
    """Trace lifecycle operations and evaluation tasks without serializing arguments."""
    def decorate(function):
        call_signature = signature(function)

        @wraps(function)
        def wrapped(*args, **kwargs):
            arguments = call_signature.bind(*args, **kwargs).arguments
            kb = arguments.get("kb") or arguments.get("knowledge_base")
            identifiers = {key: arguments.get(key) for key in ("version_id", "document_id")}
            if kb:
                identifiers["knowledge_base_id"] = kb
            parent = CURRENT.get()

            def run(trace):
                with stage("lifecycle_operation" if kind == "lifecycle" else "evaluation_task",
                           operation=name or function.__name__, **identifiers) as span:
                    result = function(*args, **kwargs)
                    if kind == "lifecycle":
                        if isinstance(result, dict):
                            span.metadata.update(version_id=result.get("id"), to_status=result.get("status"),
                                                 dense_status=result.get("dense_status"),
                                                 sparse_status=result.get("sparse_status"))
                            if result.get("status") == "failed":
                                span.failed("lifecycle_error")
                                trace.failed("lifecycle_error")
                        elif isinstance(result, str):
                            span.metadata["target_id"] = result
                        elif function.__name__.startswith("delete"):
                            span.metadata["to_status"] = "deleted"
                    elif isinstance(result, dict):
                        if type(result.get("total_cases")) is int:
                            span.metadata["case_count"] = result["total_cases"]
                        rows = result.get("cases", [])
                        if result.get("stopped") or any(
                            row.get("outcome") in {"generation_error", "data_integrity_error"}
                            or row.get("retrieval_error") or row.get("judge_failure")
                            or "judge_error" in row.get("failures", ()) for row in rows
                        ):
                            span.failed("evaluation_error")
                            trace.failed("evaluation_error")
                    return result

            if parent is not None and parent.kind == kind:
                return run(parent)
            with trace_scope(kind, knowledge_base_id=kb) as trace:
                return run(trace)
        return wrapped
    return decorate
