"""Request-local semantic feedback and final answer publication policy."""

import json
from dataclasses import dataclass, field, replace

from .adaptive_retrieval import EvidenceFeedback
from .answer_quality import NeedOutcome, SemanticReview
from .answer_validator import AnswerValidation, validate_answer
from .evidence_evaluator import EvidenceAssessment, evaluate_evidence
from .llm import LLMError
from .observability import record_rag_status
from .rag import INSUFFICIENT_EVIDENCE, NO_EVIDENCE, RAGResponse, TracedRAGResponse
from .retrieval_pipeline import EvidenceResult

PARTIAL_ANSWER_NOTICE = "其余需求缺少已验证的完整回答，无法确认。"


@dataclass(frozen=True, kw_only=True)
class CorrectiveRAGResponse(TracedRAGResponse):
    context_sources: dict[str, EvidenceResult]


@dataclass
class CorrectiveRun:
    assessments: list[EvidenceAssessment] = field(default_factory=list)
    final_assessment: EvidenceAssessment | None = None
    validation: AnswerValidation | None = None
    original_response: RAGResponse | None = None
    evidence_calls_remaining: int = 3
    generator_calls_remaining: int = 1
    validator_calls_remaining: int = 1
    generation_error: str | None = None


class CorrectiveSession:
    def __init__(self, question, evaluator, validator, *, require_need_bindings=False):
        self.question = question
        self.evaluator = evaluator
        self.validator = validator
        self.require_need_bindings = require_need_bindings
        self.run = CorrectiveRun()
        self.cache = {}
        self.conflicting_sources = set()

    def assess(self, context_text, sub_questions):
        evidence = json.loads(context_text)
        payload = {"question": self.question, "sub_questions": list(sub_questions), "evidence": evidence}
        serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        # Source IDs are scoped to this Context. Compare the underlying excerpts across rounds.
        source_keys = {row["source_id"]: json.dumps({key: value for key, value in row.items()
                                                   if key != "source_id"}, sort_keys=True)
                       for row in evidence}
        if serialized in self.cache:
            assessment = self.cache[serialized]
        else:
            if not evidence:
                assessment = EvidenceAssessment("insufficient", assessment_reason="empty_context")
            elif not self.run.evidence_calls_remaining or len(serialized) > 40000:
                self.run.final_assessment = EvidenceAssessment("assessment_failed", error="assessment_budget")
                return EvidenceFeedback(stop_reason="assessment_budget")
            else:
                self.run.evidence_calls_remaining -= 1
                assessment = evaluate_evidence(self.evaluator, serialized, set(source_keys),
                                               sub_question_count=len(payload["sub_questions"]))
            self.cache[serialized] = assessment
            for need in assessment.conflicting_needs:
                self.conflicting_sources.update(source_keys[source_id] for source_id in need.source_ids)
            self.run.assessments.append(assessment)
        if (self.conflicting_sources and assessment.evidence_status not in {"assessment_failed", "conflicting"}
                and not self.conflicting_sources <= set(source_keys.values())):
            assessment = replace(assessment, evidence_status="conflicting",
                                 assessment_reason="prior_conflicting_evidence_missing")
        self.run.final_assessment = assessment
        if assessment.evidence_status == "sufficient":
            return EvidenceFeedback(stop_reason="evidence_sufficient")
        if assessment.evidence_status == "assessment_failed":
            return EvidenceFeedback(stop_reason="assessment_failed")
        return EvidenceFeedback(preferred_action=assessment.recommended_action,
                                missing_queries=assessment.missing_information if assessment.evidence_status == "partial" else ())

    def answer(self, prepared, generate):
        assessment = self.run.final_assessment
        assert assessment is not None
        status = assessment.evidence_status
        if status == "assessment_failed":
            return self._withhold(prepared, "assessment_failed", "证据评价未完成，无法给出已验证的回答。")
        if status == "conflicting":
            return self._withhold(prepared, "conflicting_evidence", "检索到的证据存在冲突，无法确认一致的答案。")
        if status == "insufficient":
            if prepared.results:
                return self._withhold(prepared, "insufficient_evidence", INSUFFICIENT_EVIDENCE)
            return self._withhold(prepared, "no_evidence", NO_EVIDENCE)

        self.run.generator_calls_remaining -= 1
        try:
            response = generate()
        except LLMError as exc:
            self.run.generation_error = type(exc).__name__
            return self._withhold(prepared, "generation_failed", "生成请求未完成，无法提供回答。")
        self.run.original_response = response
        if response.quality.generation in {"incomplete", "failed"}:
            return replace(response, review=self._review("unverified"))
        if response.quality.generation != "complete" and response.status not in {"no_evidence", "insufficient_evidence"}:
            self.run.validation = AnswerValidation("validation_failed", error="generation_end_unknown")
            return self._withhold(prepared, "validation_failed", "生成结束状态未知，本轮未发布。")
        if response.status == "insufficient_evidence" or response.invalid_source_ids or not response.citations:
            self.run.validation = AnswerValidation("unsupported", reason="no_publishable_citations")
            return self._withhold(prepared, "unsupported_answer", INSUFFICIENT_EVIDENCE)
        if any(citation.source_id not in prepared.sources for citation in response.citations):
            self.run.validation = AnswerValidation("unsupported", reason="invalid_citations")
            return self._withhold(prepared, "unsupported_answer", INSUFFICIENT_EVIDENCE)

        units = [text.strip() for text in response.answer.split("\n\n") if text.strip()]
        payload = json.dumps({
            "question": self.question, "needs": [item.need for item in assessment.information_needs],
            "evidence": json.loads(prepared.context_text),
            "units": [{"id": index, "text": text} for index, text in enumerate(units, 1)],
        }, ensure_ascii=False)
        if not units or len(units) > 32 or len(payload) > 40000:
            result = AnswerValidation("validation_failed", error="validation_budget")
        else:
            self.run.validator_calls_remaining -= 1
            result = validate_answer(self.validator, payload, units,
                                     {citation.source_id for citation in response.citations},
                                     need_sources=tuple(need.source_ids if need.status == "supported" else ()
                                                        for need in assessment.information_needs)
                                     if self.require_need_bindings else None)
        if result.status == "verified" and (status == "partial" or response.status == "partial_evidence"):
            result = replace(result, status="partially_supported", complete=False)
        self.run.validation = result
        if result.status == "validation_failed":
            return self._withhold(prepared, "validation_failed", "答案验证未完成，无法给出已验证的回答。")
        if result.unresolved_conflict:
            return self._withhold(prepared, "conflicting_evidence", "证据存在未解决的冲突，无法确认答案。")
        if not self.require_need_bindings and not result.safe_to_display:
            return self._withhold(prepared, "unsupported_answer", INSUFFICIENT_EVIDENCE)
        published = {unit.id for unit in result.units if unit.status == "supported"}
        if self.require_need_bindings:
            bound = set().union(*self._linked_units(result))
            if not bound:
                self.run.validation = replace(result, status="unsupported", complete=False)
                return self._withhold(prepared, "unsupported_answer", INSUFFICIENT_EVIDENCE)
            if bound != published or not all(self._linked_units(result)):
                result = replace(result, status="partially_supported", complete=False)
            published = bound
        self.run.validation = result
        source_ids = {source for unit in result.units if unit.id in published for source in unit.source_ids}
        citations = [citation for citation in response.citations if citation.source_id in source_ids]
        answer = "\n\n".join(units[unit.id - 1] for unit in result.units if unit.id in published)
        status = "partial_evidence" if result.status == "partially_supported" else response.status
        review = self._review("partially_verified" if status == "partial_evidence" else "verified", result)
        if status == "partial_evidence":
            answer += f"\n\n{PARTIAL_ANSWER_NOTICE}"
        response = replace(response, status=status, answer=answer, citations=citations, review=review)
        record_rag_status(response.status)
        return response

    def _linked_units(self, result):
        units = {unit.id: set(unit.source_ids) for unit in result.units if unit.status == "supported"}
        return tuple(tuple(i for i in linked if units.get(i, set()) & set(need.source_ids))
                     if need.status == "supported" else () for need, linked in
                     zip(self.run.final_assessment.information_needs, result.need_units, strict=True))

    def _review(self, decision, result=None):
        assessments = self.run.final_assessment.information_needs
        diagnostic = result or self.run.validation
        bindings = self._linked_units(result) if result and result.need_units else ()
        units = {unit.id: unit.source_ids for unit in result.units if unit.status == "supported"} if result else {}
        needs = []
        for i, need in enumerate(assessments):
            linked = bindings[i] if bindings else ()
            coverage = result.requirement_coverage[i] if bindings else "unknown"
            if need.status != "supported" or (coverage in {"complete", "partial"} and not linked):
                coverage = "missing"
            answered = (True if linked and coverage == "complete" else
                        False if need.status != "supported" or (bindings and coverage != "unknown") else None)
            citations = tuple(dict.fromkeys(source for unit_id in linked for source in units[unit_id]))
            needs.append(NeedOutcome(need.need, "sufficient" if need.status == "supported" else need.status,
                                     answered, citations, bool(linked),
                                     None if answered else "partial_coverage" if linked else
                                     "evidence_missing" if need.status == "missing" else
                                     "evidence_conflicting" if need.status == "conflicting" else
                                     "need_not_verified", coverage=coverage))
        review = SemanticReview(decision, tuple(needs))
        return replace(review, dimensions=diagnostic.dimensions) if diagnostic else review

    def _withhold(self, prepared, status, message):
        record_rag_status(status)
        draft = self.run.original_response
        decision = ("failed" if status in {"assessment_failed", "validation_failed"} else
                    "unsupported" if status in {"unsupported_answer", "conflicting_evidence"} else "unverified")
        review = self._review(decision)
        if draft is not None:
            review = replace(review, draft_citation=draft.quality.citation)
        return CorrectiveRAGResponse(prepared.query, message, [], prepared.results, list(prepared.sources),
                                     draft.model if draft else None, status, draft.usage if draft else None,
                                     draft.invalid_source_ids if draft else None,
                                     finish_reason=draft.finish_reason if draft else None, review=review,
                                     retrieval=prepared.retrieval, context_sources=prepared.sources)
