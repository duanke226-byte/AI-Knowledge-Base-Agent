"""Select and trace the retrieval stages used by RAG and the web interface."""

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from time import perf_counter

from .embedding import EmbeddingProvider
from .hybrid_retriever import HybridConfig, HybridDocumentFilter, HybridRetriever, HybridSearchResult, logical_chunk_key
from .index_maintenance import IndexUnavailableError, check_index_alignment
from .models import SearchResult
from contextlib import nullcontext

from .observability import STAGE_OBSERVER, stage
from .resource_diagnostics import record_resource
from .reranker import PairScorer, RerankerError, rerank
from .retriever import retrieve
from .sparse_retriever import SparseIndex
from .vector_store import QdrantVectorStore

EvidenceResult = SearchResult | HybridSearchResult


class RetrievalMode(StrEnum):
    DENSE = "Dense"
    DENSE_RERANK = "Dense + Reranker"
    HYBRID = "Hybrid"
    HYBRID_RERANK = "Hybrid + Reranker"

    @property
    def hybrid(self) -> bool:
        return self in (self.HYBRID, self.HYBRID_RERANK)

    @property
    def reranked(self) -> bool:
        return self in (self.DENSE_RERANK, self.HYBRID_RERANK)


@dataclass(frozen=True)
class RetrievalOptions:
    mode: RetrievalMode = RetrievalMode.DENSE
    dense_candidate_k: int = 20
    sparse_candidate_k: int = 20
    final_top_k: int = 5
    rrf_constant: int = 60
    dense_weight: float = 1.0
    sparse_weight: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.mode, RetrievalMode):
            raise ValueError("未知检索模式。")
        for k in (self.dense_candidate_k, self.sparse_candidate_k, self.final_top_k):
            if type(k) is not int or not 1 <= k <= 100:
                raise ValueError("候选 K 和最终 Top-K 必须为 1 至 100 的整数。")
        if type(self.rrf_constant) is not int or not 1 <= self.rrf_constant <= 1_000_000:
            raise ValueError("RRF 常数超出允许范围。")
        for weight in (self.dense_weight, self.sparse_weight):
            if type(weight) not in (int, float) or not 0 < weight <= 1e100:
                raise ValueError("RRF 权重必须为正数且不超过 1e100。")
        if self.mode == RetrievalMode.DENSE_RERANK and self.final_top_k > self.dense_candidate_k:
            raise ValueError("最终 Top-K 不能超过 Dense 候选 K。")
        if self.mode.hybrid and self.final_top_k > min(self.dense_candidate_k, self.sparse_candidate_k):
            raise ValueError("最终 Top-K 不能超过任一路候选 K。")

    def hybrid_config(self, *, top_k: int | None = None) -> HybridConfig:
        return HybridConfig(rrf_constant=self.rrf_constant, dense_weight=self.dense_weight,
                            sparse_weight=self.sparse_weight, dense_candidate_k=self.dense_candidate_k,
                            sparse_candidate_k=self.sparse_candidate_k,
                            top_k=self.final_top_k if top_k is None else top_k)


@dataclass(frozen=True)
class CandidateTrace:
    hit: EvidenceResult
    dense_rank: int | None
    dense_score: float | None
    sparse_rank: int | None
    sparse_score: float | None
    rrf_score: float | None
    reranker_score: float | None
    final_rank: int | None


@dataclass(frozen=True)
class RetrievalRun:
    options: RetrievalOptions
    results: list[EvidenceResult]
    candidates: tuple[CandidateTrace, ...]
    retrieval_seconds: float
    rerank_seconds: float | None


class RerankingPipelineError(ValueError):
    """A selected reranker could not produce a usable ranking."""


class RetrievalPipeline:
    def __init__(self, provider: EmbeddingProvider, store: QdrantVectorStore,
                 options: RetrievalOptions, *, sparse_path: Path | None = None,
                 scorer: PairScorer | None = None, instance_pairs: list[HybridDocumentFilter] | None = None,
                 _verified_snapshot: tuple[str, SparseIndex] | None = None):
        self.provider = provider
        self.store = store
        self.options = options
        self.sparse_path = sparse_path
        self.scorer = scorer
        self.instance_pairs = instance_pairs
        self._verified_snapshot = _verified_snapshot

    def _open_sparse(self, kb: str, *, reuse_snapshot: bool = True) -> tuple[SparseIndex, list[HybridDocumentFilter]]:
        if self.sparse_path is None:
            raise IndexUnavailableError("所选模式缺少 Sparse 索引路径。")
        if reuse_snapshot and self._verified_snapshot is not None and self._verified_snapshot[0] == kb:
            record_resource("consistency_reuses")
            return self._verified_snapshot[1], []
        if self.instance_pairs is None:
            pairs = check_index_alignment(self.store, self.sparse_path, kb, self.provider.info)
        else:
            pairs = check_index_alignment(self.store, self.sparse_path, kb, self.provider.info,
                                          expected_pairs=self.instance_pairs)
        try:
            return SparseIndex(self.sparse_path, read_only=True), pairs
        except (OSError, ValueError, sqlite3.Error) as exc:
            raise IndexUnavailableError("Sparse 索引不可用或版本不兼容。") from exc

    def _gather(self, query: str, kb: str, dense_depth: int, sparse_depth: int,
                sparse: SparseIndex | None = None) -> list[EvidenceResult]:
        if sparse is not None:
            options = self.options
            config = HybridConfig(rrf_constant=options.rrf_constant, dense_weight=options.dense_weight,
                                  sparse_weight=options.sparse_weight, dense_candidate_k=dense_depth,
                                  sparse_candidate_k=sparse_depth, top_k=dense_depth + sparse_depth)
            with (stage("agent_hybrid_retrieval") if STAGE_OBSERVER.get() is not None else nullcontext()):
                return list(HybridRetriever(self.provider, self.store, sparse, config,
                                            instance_pairs=self.instance_pairs).retrieve(query, kb))
        scope = {} if self.instance_pairs is None else {
            "instance_ids": frozenset(pair.dense_instance_id for pair in self.instance_pairs)
        }
        return retrieve(query, kb, self.provider, self.store, top_k=dense_depth, **scope)

    def __call__(self, query: str, kb: str) -> RetrievalRun:
        options = self.options
        if self.instance_pairs == []:
            return RetrievalRun(options, [], (), 0.0, None)
        if options.mode.reranked and self.scorer is None:
            raise RerankingPipelineError("所选模式缺少 Reranker。")
        started = perf_counter()
        with stage("retrieval") as span:
            sparse, _ = self._open_sparse(kb) if options.mode.hybrid else (None, [])
            depth = options.dense_candidate_k if options.mode.hybrid or options.mode.reranked else options.final_top_k
            candidates = self._gather(query, kb, depth, options.sparse_candidate_k, sparse)
            span.metadata["candidate_count"] = len(candidates)
        return self._finish(query, candidates, perf_counter() - started)

    def _finish(self, query: str, candidates: list[EvidenceResult], retrieval_seconds: float, *,
                ranks_are_fused: bool = False,
                select: Callable[[list[EvidenceResult]], list[EvidenceResult]] | None = None) -> RetrievalRun:
        options = self.options
        if options.mode.reranked and self.scorer is None:
            raise RerankingPipelineError("所选模式缺少 Reranker。")
        ranked = candidates
        rerank_seconds = None
        scores = {}
        if options.mode.reranked and candidates:
            try:
                run = rerank(query, candidates, self.scorer, top_k=len(candidates))
            except TimeoutError as exc:
                raise RerankingPipelineError("Reranker 请求超时。") from exc
            except (RerankerError, RuntimeError, OSError, MemoryError) as exc:
                raise RerankingPipelineError("Reranker 加载或推理失败，请检查本地模型缓存。") from exc
            ranked = [item.candidate for item in run.results]
            scores = {logical_chunk_key(item.candidate): item.reranker_score for item in run.results}
            rerank_seconds = run.elapsed_seconds

        selected = (select(ranked) if select else ranked)[:options.final_top_k]
        ranks = {logical_chunk_key(hit): rank for rank, hit in enumerate(selected, 1)}
        diagnostics = []
        for rank, hit in enumerate(candidates, 1):
            key = logical_chunk_key(hit)
            if ranks_are_fused:
                # Per-query ranks and raw scores belong to MultiQueryRun, not a fused rank.
                fields = None, None, None, None, None
            elif isinstance(hit, HybridSearchResult):
                fields = hit.dense_rank, hit.dense_score, hit.sparse_rank, hit.sparse_score, hit.rrf_score
            else:
                fields = rank, hit.score, None, None, None
            diagnostics.append(CandidateTrace(hit, *fields, scores.get(key), ranks.get(key)))
        return RetrievalRun(options, selected, tuple(diagnostics), retrieval_seconds, rerank_seconds)
