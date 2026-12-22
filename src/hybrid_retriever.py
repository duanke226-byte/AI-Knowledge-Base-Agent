"""Independent reciprocal-rank fusion over dense and sparse candidates."""

import math
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass

from .embedding import EmbeddingProvider
from .models import SearchResult, TextChunk
from .observability import timed
from .retriever import retrieve as retrieve_dense
from .sparse_retriever import MAX_TOP_K, SparseIndex, SparseSearchResult
from .vector_store import QdrantVectorStore, validate_knowledge_base

Candidate = SearchResult | SparseSearchResult
ChunkKey = tuple[str, str, str]


class HybridRetrievalError(ValueError):
    """A retrieval route failed or returned inconsistent candidates."""


@dataclass(frozen=True)
class HybridConfig:
    rrf_constant: int = 60
    dense_weight: float = 1.0
    sparse_weight: float = 1.0
    dense_candidate_k: int = 20
    sparse_candidate_k: int = 20
    top_k: int = 5

    def __post_init__(self) -> None:
        if type(self.rrf_constant) is not int or not 0 <= self.rrf_constant <= 1_000_000:
            raise ValueError("rrf_constant 必须为 0 至 1000000 的整数。")
        for value in (self.dense_weight, self.sparse_weight):
            if type(value) not in (int, float) or not 0 < value <= 1e100:
                raise ValueError("RRF 权重必须为正数且不超过 1e100。")
        for value in (self.dense_candidate_k, self.sparse_candidate_k, self.top_k):
            if type(value) is not int or value < 1:
                raise ValueError("候选 K 和最终 Top-K 必须为正整数。")
        if self.sparse_candidate_k > MAX_TOP_K:
            raise ValueError(f"Sparse 候选 K 不得超过 {MAX_TOP_K}。")


@dataclass(frozen=True)
class HybridDocumentFilter:
    dense_instance_id: str
    sparse_instance_id: str

    def __post_init__(self) -> None:
        if not all(isinstance(value, str) and value.strip()
                   for value in (self.dense_instance_id, self.sparse_instance_id)):
            raise ValueError("文档过滤需要两套索引各自的非空实例 ID。")


@dataclass(frozen=True)
class HybridSearchResult:
    knowledge_base_id: str
    chunk: TextChunk
    dense_instance_id: str | None
    sparse_instance_id: str | None
    dense_rank: int | None
    sparse_rank: int | None
    dense_score: float | None
    sparse_score: float | None
    rrf_score: float
    final_rank: int

    @property
    def document_instance_id(self) -> str:
        """Return the Dense instance ID when present, otherwise the Sparse ID."""
        return self.dense_instance_id or self.sparse_instance_id

    @property
    def score(self) -> float:
        return self.rrf_score


@dataclass(frozen=True)
class HybridRun:
    dense: tuple[SearchResult, ...]
    sparse: tuple[SparseSearchResult, ...]
    results: tuple[HybridSearchResult, ...]


def logical_chunk_key(hit: Candidate | HybridSearchResult) -> ChunkKey:
    return hit.knowledge_base_id, hit.chunk.source_name, hit.chunk.chunk_id


def _route_ranks(hits: Sequence[Candidate], knowledge_base_id: str, route: str,
                 source_name: str | None, instance_id: str | None) -> dict[ChunkKey, tuple[int, Candidate]]:
    ranking: dict[ChunkKey, tuple[int, Candidate]] = {}
    for rank, hit in enumerate(hits, 1):
        if (hit.knowledge_base_id != knowledge_base_id or
            (source_name is not None and hit.chunk.source_name != source_name) or
            (instance_id is not None and hit.document_instance_id != instance_id)):
            raise HybridRetrievalError(f"{route} 返回了过滤范围以外的切片。")
        if not hit.document_instance_id or not math.isfinite(hit.score):
            raise HybridRetrievalError(f"{route} 候选的实例 ID 或分数无效。")
        key = logical_chunk_key(hit)
        previous = ranking.setdefault(key, (rank, hit))[1]
        if previous.chunk != hit.chunk or previous.document_instance_id != hit.document_instance_id:
            raise HybridRetrievalError(f"{route} 存在切片正文、来源或实例冲突。")
    return ranking


@timed("hybrid_fusion")
def fuse_candidates(dense: Sequence[SearchResult], sparse: Sequence[SparseSearchResult],
                    knowledge_base_id: str, config: HybridConfig | None = None, *,
                    source_name: str | None = None,
                    document_filter: HybridDocumentFilter | None = None) -> tuple[HybridSearchResult, ...]:
    """Fuse ordered candidate lists. A repeated logical chunk uses its first rank."""
    validate_knowledge_base(knowledge_base_id)
    config = config or HybridConfig()
    dense_ranks = _route_ranks(dense[:config.dense_candidate_k], knowledge_base_id, "Dense", source_name,
                               document_filter.dense_instance_id if document_filter else None)
    sparse_ranks = _route_ranks(sparse[:config.sparse_candidate_k], knowledge_base_id, "Sparse", source_name,
                                document_filter.sparse_instance_id if document_filter else None)
    if document_filter and dense_ranks and sparse_ranks:
        documents = {(hit.chunk.source_name, hit.chunk.document_id, hit.chunk.file_type)
                     for route in (dense_ranks, sparse_ranks) for _, hit in route.values()}
        if len(documents) != 1:
            raise HybridRetrievalError("两路文档实例过滤指向了不同来源或版本。")

    scores = {}
    for key in dense_ranks.keys() | sparse_ranks.keys():
        d_rank, d_hit = dense_ranks.get(key, (None, None))
        s_rank, s_hit = sparse_ranks.get(key, (None, None))
        if d_hit is not None and s_hit is not None and d_hit.chunk != s_hit.chunk:
            raise HybridRetrievalError(f"两路切片正文或来源不一致：{key[1]} / {key[2]}。")
        d_score = config.dense_weight / (config.rrf_constant + d_rank) if d_rank is not None else 0.0
        s_score = config.sparse_weight / (config.rrf_constant + s_rank) if s_rank is not None else 0.0
        scores[key] = d_score + s_score
    ordered = sorted(scores, key=lambda key: (-scores[key], key))
    results = []
    for rank, key in enumerate(ordered[:config.top_k], 1):
        dense_rank, dense_hit = dense_ranks.get(key, (None, None))
        sparse_rank, sparse_hit = sparse_ranks.get(key, (None, None))
        results.append(HybridSearchResult(
            knowledge_base_id=knowledge_base_id,
            chunk=(dense_hit or sparse_hit).chunk,
            dense_instance_id=dense_hit.document_instance_id if dense_hit else None,
            sparse_instance_id=sparse_hit.document_instance_id if sparse_hit else None,
            dense_rank=dense_rank,
            sparse_rank=sparse_rank,
            dense_score=dense_hit.score if dense_hit else None,
            sparse_score=sparse_hit.score if sparse_hit else None,
            rrf_score=scores[key],
            final_rank=rank,
        ))
    return tuple(results)


class HybridRetriever:
    def __init__(self, provider: EmbeddingProvider, dense_store: QdrantVectorStore,
                 sparse_index: SparseIndex, config: HybridConfig | None = None, *,
                 instance_pairs: list[HybridDocumentFilter] | None = None):
        self.provider = provider
        self.dense_store = dense_store
        self.sparse_index = sparse_index
        self.config = config or HybridConfig()
        self.instance_pairs = instance_pairs
        if self.config.dense_candidate_k > dense_store.config.max_top_k:
            raise ValueError("Dense 候选 K 超出向量库允许范围。")

    def retrieve(self, query: str, knowledge_base_id: str, *, source_name: str | None = None,
                 document_filter: HybridDocumentFilter | None = None) -> tuple[HybridSearchResult, ...]:
        return self.retrieve_with_trace(query, knowledge_base_id, source_name=source_name,
                                        document_filter=document_filter).results

    def retrieve_with_trace(self, query: str, knowledge_base_id: str, *, source_name: str | None = None,
                            document_filter: HybridDocumentFilter | None = None) -> HybridRun:
        validate_knowledge_base(knowledge_base_id)
        if not isinstance(query, str) or not query.strip() or len(query) > 4096:
            raise ValueError("查询必须为非空字符串且不超过 4096 字符。")
        dense_scope = {} if self.instance_pairs is None else {
            "instance_ids": frozenset(pair.dense_instance_id for pair in self.instance_pairs)
        }
        sparse_scope = {} if self.instance_pairs is None else {
            "instance_ids": frozenset(pair.sparse_instance_id for pair in self.instance_pairs)
        }
        try:
            dense = tuple(retrieve_dense(
                query, knowledge_base_id, self.provider, self.dense_store,
                top_k=self.config.dense_candidate_k, source_name=source_name,
                document_instance_id=document_filter.dense_instance_id if document_filter else None,
                **dense_scope,
            ))
        except (ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
            raise HybridRetrievalError("Dense 检索失败。") from exc
        try:
            sparse = tuple(self.sparse_index.retrieve(
                query, knowledge_base_id, top_k=self.config.sparse_candidate_k, source_name=source_name,
                document_instance_id=document_filter.sparse_instance_id if document_filter else None,
                **sparse_scope,
            ))
        except (ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
            raise HybridRetrievalError("Sparse 检索失败。") from exc
        results = fuse_candidates(dense, sparse, knowledge_base_id, self.config,
                                  source_name=source_name, document_filter=document_filter)
        return HybridRun(dense, sparse, results)
