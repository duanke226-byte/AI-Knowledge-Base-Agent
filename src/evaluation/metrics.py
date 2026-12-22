"""Source-level metrics on a prefix of the retriever's ranked chunk results."""

from collections.abc import Collection, Iterable, Sequence
from statistics import mean

Ranking = tuple[Sequence[str], Collection[str]]


def validate_k(k: int) -> None:
    if type(k) is not int or k <= 0:
        raise ValueError("K 必须为正整数。")


def _top_sources(ranked: Sequence[str], k: int) -> list[str]:
    validate_k(k)
    return list(dict.fromkeys(ranked[:k]))


def recall_at_k(ranked: Sequence[str], relevant: Collection[str], k: int) -> float | None:
    sources = _top_sources(ranked, k)
    labels = set(relevant)
    return len(labels.intersection(sources)) / len(labels) if labels else None


def precision_at_k(ranked: Sequence[str], relevant: Collection[str], k: int) -> float | None:
    sources = _top_sources(ranked, k)
    return len(set(relevant).intersection(sources)) / k if relevant else None


def reciprocal_rank(ranked: Sequence[str], relevant: Collection[str], k: int) -> float | None:
    sources = _top_sources(ranked, k)
    if not relevant:
        return None
    labels = set(relevant)
    return next((1 / rank for rank, source in enumerate(sources, 1) if source in labels), 0.0)


def mean_reciprocal_rank(cases: Iterable[Ranking], k: int) -> float | None:
    validate_k(k)
    scores = [score for ranked, relevant in cases
              if (score := reciprocal_rank(ranked, relevant, k)) is not None]
    return mean(scores) if scores else None


def hit_rate_at_k(cases: Iterable[Ranking], k: int) -> float | None:
    validate_k(k)
    hits = [bool(set(relevant).intersection(_top_sources(ranked, k)))
            for ranked, relevant in cases if relevant]
    return mean(hits) if hits else None
