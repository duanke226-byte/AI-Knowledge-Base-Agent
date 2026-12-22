"""Fuse bounded retrieval fan-out while retaining evidence identity and query traces."""

import math
from dataclasses import dataclass
from time import perf_counter

from .hybrid_retriever import ChunkKey, HybridSearchResult, logical_chunk_key
from .models import SearchResult
from .observability import stage
from .query_rewriter import MAX_AUXILIARY_QUERIES, MAX_REWRITE_CHARS, _normalized
from .retrieval_pipeline import EvidenceResult, RerankingPipelineError, RetrievalPipeline, RetrievalRun
from .vector_store import DataIntegrityError

MAX_TOTAL_CANDIDATES = 60


class MultiQueryBudgetError(ValueError):
    """Fan-out cannot fit the configured pre-retrieval budget."""


@dataclass(frozen=True)
class QueryCandidates:
    query: str
    hits: tuple[EvidenceResult, ...]
    dense_limit: int
    sparse_limit: int
    seconds: float


@dataclass(frozen=True)
class FusedCandidate:
    hit: EvidenceResult
    rrf_score: float
    fusion_rank: int
    final_rank: int | None


@dataclass(frozen=True)
class MultiQueryRun:
    retrieval: RetrievalRun
    queries: tuple[QueryCandidates, ...]
    fused: tuple[FusedCandidate, ...]
    fusion_seconds: float
    original_only_count: int
    added_count: int
    instance_pairs: tuple[tuple[str, str], ...] = ()


def _identity(hit: EvidenceResult, pairs: dict[str, str]) -> str:
    if isinstance(hit, SearchResult):
        return hit.document_instance_id
    if hit.sparse_instance_id:
        dense_id = pairs.get(hit.sparse_instance_id)
        if not dense_id or hit.dense_instance_id and hit.dense_instance_id != dense_id:
            raise DataIntegrityError("多查询候选的 Dense 与 Sparse 实例版本不一致。")
        return dense_id
    return hit.document_instance_id


def _fuse(rows: list[QueryCandidates], kb: str, pairs: dict[str, str], constant: int):
    evidence: dict[ChunkKey, EvidenceResult] = {}
    identities: dict[ChunkKey, str] = {}
    scores: dict[ChunkKey, float] = {}
    original, auxiliary = set(), set()
    for query_index, row in enumerate(rows):
        seen = set()
        for rank, hit in enumerate(row.hits, 1):
            if hit.knowledge_base_id != kb or not math.isfinite(hit.score):
                raise DataIntegrityError("多查询候选的知识库或分数无效。")
            key = logical_chunk_key(hit)
            instance = _identity(hit, pairs)
            existing = evidence.setdefault(key, hit)
            if (not instance or identities.setdefault(key, instance) != instance or existing.chunk != hit.chunk
                    or (isinstance(existing, SearchResult) and isinstance(hit, SearchResult)
                        and (existing.point_id != hit.point_id or
                             existing.embedding_info.embedding_space_id != hit.embedding_info.embedding_space_id))):
                raise DataIntegrityError("多查询候选的来源版本、正文、页码或偏移不一致。")
            if (isinstance(existing, HybridSearchResult) and isinstance(hit, HybridSearchResult)
                    and not existing.dense_instance_id and hit.dense_instance_id):
                evidence[key] = hit
            if key not in seen:
                seen.add(key)
                scores[key] = scores.get(key, 0.0) + 1 / (constant + rank)
        (original if query_index == 0 else auxiliary).update(seen)
    keys = sorted(scores, key=lambda key: (-scores[key], key))
    return [(evidence[key], scores[key]) for key in keys], len(original - auxiliary), len(auxiliary - original)


def retrieve_multi_query(pipeline: RetrievalPipeline, question: str, auxiliary: tuple[str, ...], kb: str, *,
                         candidate_budget: int = MAX_TOTAL_CANDIDATES) -> MultiQueryRun:
    if len(auxiliary) > MAX_AUXILIARY_QUERIES:
        raise MultiQueryBudgetError("多查询的数量超出预算。")
    return _retrieve_query_set(pipeline, question, auxiliary, kb, candidate_budget=candidate_budget)


def _coverage_order(ranked: list[EvidenceResult], rows: list[QueryCandidates]) -> list[EvidenceResult]:
    # Give each child a turn to contribute an unused chunk, then fill by global rank.
    by_key = {logical_chunk_key(hit): hit for hit in ranked}
    global_rank = {key: rank for rank, key in enumerate(by_key)}
    selected = {}
    for row in rows[1:]:
        child_rank = {logical_chunk_key(hit): rank for rank, hit in reversed(list(enumerate(row.hits)))}
        available = child_rank.keys() - selected.keys()
        if available:
            best = min(available, key=lambda key: (
                global_rank[key] + child_rank[key], child_rank[key], global_rank[key]))
            selected[best] = by_key[best]
    return list((selected | by_key).values())


def _retrieve_query_set(pipeline: RetrievalPipeline, question: str, auxiliary: tuple[str, ...], kb: str, *,
                        candidate_budget: int, cover_sub_questions: bool = False, charge=None,
                        include_original: bool = True) -> MultiQueryRun:
    options = pipeline.options
    if options.mode.reranked and pipeline.scorer is None and pipeline.instance_pairs != []:
        raise RerankingPipelineError("所选模式缺少 Reranker。")
    queries = (question, *auxiliary) if include_original else auxiliary
    if (not queries or len({_normalized(query) for query in queries}) != len(queries)
            or any(not query.strip() or len(query) > MAX_REWRITE_CHARS for query in auxiliary)
            or type(candidate_budget) is not int or not options.final_top_k <= candidate_budget <= MAX_TOTAL_CANDIDATES):
        raise MultiQueryBudgetError("多查询的数量、长度或候选预算无效。")
    if pipeline.instance_pairs == []:
        return MultiQueryRun(RetrievalRun(options, [], (), 0.0, None), (), (), 0.0, 0, 0)
    scorer_cap = pipeline.scorer.config.max_candidates if options.mode.reranked and pipeline.scorer else candidate_budget
    ceiling = min(candidate_budget, scorer_cap)
    branches = 2 if options.mode.hybrid else 1
    if ceiling < max(options.final_top_k, branches * len(queries)):
        raise MultiQueryBudgetError("总候选预算不足以分配至所有查询。")
    for query in auxiliary:
        if pipeline.provider.count_tokens(query, input_type="query") > pipeline.provider.max_tokens:
            raise MultiQueryBudgetError("辅助查询超出 Embedding Token 上限。")

    dense_limit = min(options.dense_candidate_k, pipeline.store.config.max_top_k)
    sparse_limit = options.sparse_candidate_k if options.mode.hybrid else 0
    slots, remaining = divmod(ceiling, len(queries))
    rows = []
    started = perf_counter()
    stage_name = "sub_question_retrieval" if cover_sub_questions else "multi_query_retrieval"
    with stage(stage_name) as span:
        sparse, pairs = pipeline._open_sparse(kb, reuse_snapshot=False) if options.mode.hybrid else (None, [])
        for index, query in enumerate(queries):
            query_slots = slots + (index < remaining)
            dense_depth = min(dense_limit, (query_slots + branches - 1) // branches)
            sparse_depth = min(sparse_limit, query_slots - dense_depth)
            dense_depth = min(dense_limit, query_slots - sparse_depth)
            before = perf_counter()
            with stage("retrieval", query_index=index) as substage:
                if charge is not None:
                    charge(branches, dense_depth + sparse_depth)
                hits = tuple(pipeline._gather(query, kb, dense_depth, sparse_depth, sparse))
                if len(hits) > dense_depth + sparse_depth:
                    raise DataIntegrityError("检索返回的候选数超出请求窗口。")
                substage.metadata["candidate_count"] = len(hits)
            rows.append(QueryCandidates(query, hits, dense_depth, sparse_depth, perf_counter() - before))
        fused_start = perf_counter()
        with stage("candidate_fusion") as fusion:
            ranked, original_only, added = _fuse(
                rows, kb, {pair.sparse_instance_id: pair.dense_instance_id for pair in pairs}, options.rrf_constant)
            fusion.metadata.update(unique_candidates=len(ranked), original_only_candidates=original_only,
                                   rewrite_added_candidates=added)
        fusion_seconds = perf_counter() - fused_start
        span.metadata.update(query_count=len(rows), candidate_count=sum(len(row.hits) for row in rows),
                             unique_candidates=len(ranked), original_only_candidates=original_only)
        if cover_sub_questions:
            span.metadata.update(candidate_budget=candidate_budget,
                                 candidate_slots=sum(row.dense_limit + row.sparse_limit for row in rows))
        else:
            span.metadata["rewrite_added_candidates"] = added
    candidates = [hit for hit, _ in ranked]
    select = (lambda hits: _coverage_order(hits, rows)) if cover_sub_questions else None
    run = pipeline._finish(question, candidates, perf_counter() - started, ranks_are_fused=True, select=select)
    final = {logical_chunk_key(hit): rank for rank, hit in enumerate(run.results, 1)}
    diagnostics = tuple(FusedCandidate(hit, score, rank, final.get(logical_chunk_key(hit)))
                        for rank, (hit, score) in enumerate(ranked, 1))
    return MultiQueryRun(run, tuple(rows), diagnostics, fusion_seconds, original_only, added,
                         tuple((pair.sparse_instance_id, pair.dense_instance_id) for pair in pairs))
