"""Request-local orchestration over the existing RAG tools and adaptive ledger."""

import math
from dataclasses import asdict, dataclass
from time import perf_counter

AGENTIC_AUTO = "Agentic Auto"


@dataclass(frozen=True)
class AgentBudget:
    max_tool_calls: int = 32
    deadline_seconds: float = 120

    def __post_init__(self):
        if type(self.max_tool_calls) is not int or not 1 <= self.max_tool_calls <= 100:
            raise ValueError("Agent 工具预算须为 1 至 100。")
        if (type(self.deadline_seconds) not in (float, int) or not math.isfinite(self.deadline_seconds)
                or not 0 < self.deadline_seconds <= 600):
            raise ValueError("Agent 时限须大于零且不超过 600 秒。")


class AgentBudgetExceeded(Exception):
    """A cooperative budget boundary rejected the next operation."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    state: str
    input: str
    output: str
    availability: str
    charge: str
    errors: str


TOOLS = {
    "query_understanding": ToolSpec("router", "routing", "question and retrieval limits", "validated route",
                                    "Agentic Auto", "router attempt", "LLMError, QueryAnalysisError"),
    "llm_rewrite": ToolSpec("query_rewrite", "planning", "original question and language", "RewriteResult",
                            "rewrite enabled and unused", "rewrite attempt", "LLMError, invalid output"),
    "llm_decomposition": ToolSpec("query_decomposition", "planning", "question and need count", "DecompositionResult",
                                  "route requests decomposition", "decomposition attempt", "LLMError, invalid output"),
    "dense_retrieval": ToolSpec("dense_retrieval", "retrieving", "query, scoped KB and top K", "ranked chunks",
                                "active dense index", "retrieval call and slots", "VectorStoreError, DataIntegrityError"),
    "sparse_retrieval": ToolSpec("sparse_retrieval", "retrieving", "query, scoped KB and top K", "ranked chunks",
                                 "aligned sparse index", "retrieval call and slots", "SparseIndexError"),
    "agent_hybrid_retrieval": ToolSpec("hybrid_retrieval", "retrieving", "query and scoped aligned indexes", "fused chunks",
                                       "alignment checks passed", "shared dense/sparse calls and slots",
                                       "HybridRetrievalError, DataIntegrityError"),
    "candidate_expansion": ToolSpec("candidate_expansion", "correcting", "current route and candidate limits", "wider search",
                                    "feedback and budget allow", "one correction round", "MultiQueryBudgetError"),
    "retrieve_missing_needs": ToolSpec("targeted_retrieval", "correcting", "bounded missing needs", "additional evidence",
                                       "partial evidence and budget allow", "one correction round", "IndexUnavailableError"),
    "reranking": ToolSpec("reranking", "retrieving", "original question and validated candidates", "reranked chunks",
                          "reranker available", "uncached scoring pairs", "RerankerError"),
    "llm_evidence_evaluation": ToolSpec("evidence_assessment", "assessing_evidence", "Context and question", "EvidenceAssessment",
                                        "semantic path and cache miss", "evaluator attempt", "LLMError, invalid output"),
    "llm_generation": ToolSpec("answer_generation", "generating", "prepared Context and question", "RAGResponse",
                               "publishable Context", "generator attempt", "LLMError"),
    "llm_answer_validation": ToolSpec("answer_validation", "validating", "cited answer and Context", "AnswerValidation",
                                      "semantic path with citations", "validator attempt", "LLMError, invalid output"),
}
_TERMINAL = {"completed", "partial", "insufficient_evidence", "failed", "budget_exhausted"}
_NEXT = {
    "initialized": {"routing"},
    "routing": {"planning", "retrieving"},
    "planning": {"retrieving", "correcting", "assessing_evidence"},
    "retrieving": {"planning", "assessing_evidence", "correcting", "generating"},
    "assessing_evidence": {"correcting", "generating", "retrieving"},
    "correcting": {"planning", "retrieving", "assessing_evidence", "generating"},
    "generating": {"validating"},
    "validating": set(),
}


@dataclass(frozen=True)
class StateTransition:
    previous: str | None
    state: str
    reason: str
    action: str
    outcome: str
    remaining: dict


@dataclass(frozen=True)
class ToolExecution:
    name: str
    status: str
    seconds: float
    error: str | None
    remaining: dict


@dataclass(frozen=True)
class AgentExecutionResult:
    request_id: str
    trace_id: str
    execution_status: str
    selected_strategy: str | None
    executed_tools: tuple[ToolExecution, ...]
    state_transitions: tuple[StateTransition, ...]
    answer: str
    evidence: dict
    citations: tuple
    evidence_status: str | None
    validation_status: str | None
    termination_reason: str
    budget_usage: dict
    model_usage: tuple[dict, ...]
    latency: float
    correction_actions: tuple[dict, ...]


class AgentOrchestrator:
    def __init__(self, budget, retrieval_budget, context):
        self.started = perf_counter()
        self.budget = budget
        self.initial = asdict(retrieval_budget)
        self.retrieval = self.initial.copy()
        self.context = context
        self.semantic = False
        self.strategy = None
        self.transitions = []
        self.tools = {}
        self.counts = {}
        self.active_tools = 0
        self.ledger_active = False
        self.state = None
        self.prepared_evidence = {}
        self.transition("initialized", "request_accepted", "initialize", "ready")

    def seconds_left(self):
        return max(0.0, self.budget.deadline_seconds - (perf_counter() - self.started))

    def remaining(self):
        return {**self.retrieval, "tools": self.budget.max_tool_calls - len(self.tools) - self.active_tools,
                "seconds": self.seconds_left()}

    def update_retrieval_budget(self, budget):
        self.ledger_active = True
        self.retrieval = asdict(budget)

    def transition(self, state, reason, action, result="started"):
        if state == self.state:
            return
        if self.state is not None and (self.state in _TERMINAL or
                                       state not in _NEXT[self.state] | _TERMINAL):
            raise RuntimeError(f"Illegal agent transition {self.state} -> {state}")
        self.transitions.append(StateTransition(self.state, state, reason, action, result, self.remaining()))
        self.state = state

    def checkpoint(self):
        if not self.seconds_left():
            raise AgentBudgetExceeded("execution_deadline")

    def enter(self, stage):
        name = stage.stage_name
        spec = TOOLS.get(name)
        if name == "adaptive_round":
            action = stage.metadata.get("adaptive_action")
            self.checkpoint()
            self.transition("correcting", "retrieval_feedback", action)
            spec = TOOLS.get(action)
        if spec is None:
            return None
        self.checkpoint()
        if self.remaining()["tools"] <= 0:
            raise AgentBudgetExceeded("tool_budget")
        self.transition(spec.state, "tool_ready", spec.name)
        order = len(self.tools) + self.active_tools
        self.active_tools += 1
        self.counts[spec.name] = self.counts.get(spec.name, 0) + 1
        planning_budget = {"query_rewrite": "rewrite_calls", "query_decomposition": "decomposition_calls"}.get(spec.name)
        if planning_budget and not self.ledger_active:
            self.retrieval[planning_budget] -= 1
        return spec.name, order

    def leave(self, ticket, stage):
        if ticket is not None:
            name, order = ticket
            remaining = self.remaining()
            self.active_tools -= 1
            self.tools[order] = ToolExecution(name, stage.status, stage.duration_ms / 1000, stage.error_type,
                                              remaining)
        if stage.status == "failed":
            tool = {"query_routing": "router", "query_decomposition": "query_decomposition",
                    "query_rewrite": "query_rewrite", "evidence_assessment": "evidence_assessment",
                    "answer_validation": "answer_validation"}.get(stage.stage_name)
            for order, entry in reversed(self.tools.items()):
                if entry.name == tool:
                    if entry.status != "failed":
                        self.tools[order] = ToolExecution(entry.name, "failed", entry.seconds,
                                                          stage.error_type, entry.remaining)
                    break

    def finish(self, trace, response, evidence, diagnostic, reason=None):
        corrective = diagnostic.corrective
        adaptive = diagnostic.adaptive
        assessment = corrective.final_assessment if corrective else None
        validation = corrective.validation if corrective else None
        if reason is None:
            if response.status == "partial_evidence":
                state = "partial"
            elif response.status in {"answered", "conversational", "ok"}:
                state = "completed"
            elif response.status in {"no_evidence", "insufficient_evidence", "conflicting_evidence"}:
                state = "insufficient_evidence"
            else:
                state = "failed"
            reason = response.status
            if adaptive and adaptive.termination_reason == "assessment_budget":
                state, reason = "budget_exhausted", "assessment_budget"
            if adaptive and state == "insufficient_evidence":
                reason = adaptive.termination_reason
                if reason in {"round_budget", "resource_budget", "assessment_budget"}:
                    state = "budget_exhausted"
        else:
            state = "budget_exhausted" if response.status == "budget_exhausted" else "failed"
        self.transition(state, reason, "finish", state)
        return AgentExecutionResult(
            trace.request_id, trace.trace_id, state, adaptive.final_strategy.value if adaptive else self.strategy,
            tuple(tool for _, tool in sorted(self.tools.items())), tuple(self.transitions),
            response.answer, evidence, tuple(response.citations),
            assessment.evidence_status if assessment else None, validation.status if validation else None,
            reason, {"tool_calls": len(self.tools), "tool_counts": self.counts.copy(), "limits": self.initial,
                     "retrieval_used": {key: limit - self.retrieval[key] for key, limit in self.initial.items()},
                     "actual_retrieval_calls": sum(self.counts.get(name, 0) for name in
                                                   ("dense_retrieval", "sparse_retrieval")),
                     "context": self.context, "remaining": self.remaining()},
            tuple(trace.usage), perf_counter() - self.started,
            tuple({"action": decision.action, "reason": decision.decision_reason,
                   "before": decision.strategy_before.value, "after": decision.strategy_after.value,
                   "stop_reason": decision.stop_reason, "remaining": asdict(decision.budget_remaining)}
                  for decision in adaptive.executed_actions) if adaptive else (),
        )
