"""Deterministic reductions of validated generation and judge evidence."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from statistics import mean


@dataclass(frozen=True)
class CitationAccuracy:
    id_validity: float | None
    support_rate: float | None


def faithfulness_score(claim_support: Sequence[bool]) -> float | None:
    return mean(claim_support) if claim_support else None


def answer_relevancy_score(score: float | None) -> float | None:
    return score


def answer_correctness_score(facts_covered: Sequence[bool], material_error: bool) -> float | None:
    if not facts_covered:
        return None
    return 0.0 if material_error else mean(facts_covered)


def citation_accuracy(observed_ids: Collection[str], verified_ids: Collection[str],
                      claim_citation_support: Sequence[bool] = ()) -> CitationAccuracy:
    observed = set(observed_ids)
    validity = len(observed.intersection(verified_ids)) / len(observed) if observed else None
    support = mean(claim_citation_support) if claim_citation_support else None
    return CitationAccuracy(validity, support)


def refusal_accuracy(*, refused: bool, expected_answerability: bool,
                     retrieval_missing: bool) -> float | None:
    if expected_answerability and retrieval_missing:
        return None
    return float(refused == (not expected_answerability))
