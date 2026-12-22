"""Machine-readable answer states, independent of the UI and retrieval policy."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class ValidationDimensions:
    """Judgments about the original draft, before publication filtering."""

    faithfulness: Literal["pass", "fail", "unknown"] = "unknown"
    answer_relevancy: Literal["pass", "fail", "unknown"] = "unknown"
    requirement_coverage: Literal["complete", "partial", "missing", "unknown"] = "unknown"
    constraint_preservation: Literal["pass", "fail", "unknown"] = "unknown"


@dataclass(frozen=True)
class NeedOutcome:
    need: str
    evidence: Literal["sufficient", "missing", "conflicting", "unknown"]
    answered: bool | None
    source_ids: tuple[str, ...] = ()
    verified: bool = False
    reason: str | None = None
    coverage: Literal["complete", "partial", "missing", "unknown"] = "unknown"


@dataclass(frozen=True)
class SemanticReview:
    decision: Literal["verified", "partially_verified", "unsupported", "failed", "unverified"]
    needs: tuple[NeedOutcome, ...] = ()
    draft_citation: Literal["valid", "invalid", "missing", "not_applicable"] | None = None
    dimensions: ValidationDimensions = ValidationDimensions()


@dataclass(frozen=True)
class AnswerQuality:
    execution: Literal["completed", "failed", "budget_exhausted"]
    generation: Literal["complete", "incomplete", "failed", "unknown", "not_run"]
    citation: Literal["valid", "invalid", "missing", "not_applicable"]
    semantic: Literal["verified", "partially_verified", "unsupported", "failed", "unverified"]
    task: Literal["complete", "partial", "insufficient_evidence", "clarification_required", "unknown", "failed"]
    publication: Literal["verified", "partially_verified", "unverified", "notice", "withheld"]
    needs: tuple[NeedOutcome, ...]
    dimensions: ValidationDimensions = ValidationDimensions()


def generation_outcome(reason, *, invoked):
    if reason == "stop":
        return "complete"
    if reason == "length":
        return "incomplete"
    if reason in {"content_filter", "tool_calls", "function_call", "error"}:
        return "failed"
    return "unknown" if invoked else "not_run"


def describe_answer(response):
    status = response.status
    review = response.review
    semantic = review.decision if review else "unverified"
    generation = generation_outcome(response.finish_reason, invoked=response.model is not None)
    if status == "generation_failed":
        generation = "failed"
    failed = status in {"failed", "generation_incomplete", "generation_failed", "assessment_failed", "validation_failed"}
    execution = "budget_exhausted" if status == "budget_exhausted" else "failed" if failed else "completed"
    if status == "invalid_citation" or response.invalid_source_ids:
        citation = "invalid"
    elif status == "no_citation":
        citation = "missing"
    elif response.citations:
        citation = "valid"
    elif review and review.draft_citation:
        citation = review.draft_citation
    else:
        citation = "not_applicable"
    if review:
        needs = review.needs
    else:
        needs = tuple(NeedOutcome(
            row.sub_question.information_need, "unknown" if row.context_source_ids else "missing",
            None if row.answer_status == "not_evaluated" else row.answer_status == "supported",
            row.cited_source_ids, reason=None if row.answer_status == "supported" else row.answer_status,
        ) for row in getattr(response, "coverage", ()))
    if execution != "completed":
        task, publication = "failed", "withheld"
    elif status in {"no_evidence", "insufficient_evidence", "conflicting_evidence"}:
        task, publication = "insufficient_evidence", "notice"
    elif status == "conversational":
        task, publication = "unknown", "notice"
    elif status == "clarification_required":
        task, publication = "clarification_required", "notice"
    elif status in {"answered", "partial_evidence"} and citation == "valid":
        if semantic in {"verified", "partially_verified"} and generation == "complete":
            task = ("complete" if needs and all(need.verified and need.answered for need in needs) and
                    semantic == "verified" else "partial" if status == "partial_evidence" else "unknown")
            publication = semantic
        else:
            task = "partial" if status == "partial_evidence" else "unknown"
            publication = "unverified"
    else:
        task, publication = "unknown", "withheld"
    return AnswerQuality(execution, generation, citation, semantic, task, publication, needs,
                         review.dimensions if review else ValidationDimensions())
