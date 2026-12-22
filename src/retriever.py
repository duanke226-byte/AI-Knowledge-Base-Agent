"""Scoped dense retrieval over completed knowledge-base instances."""

from .embedding import EmbeddingProvider
from .models import SearchResult
from .observability import stage
from .vector_store import QdrantVectorStore, VectorStoreError, validate_knowledge_base


def retrieve(query: str, knowledge_base_id: str, provider: EmbeddingProvider,
             vector_store: QdrantVectorStore, *, top_k: int | None = None,
             document_instance_id: str | None = None, source_name: str | None = None,
             instance_ids: frozenset[str] | None = None) -> list[SearchResult]:
    validate_knowledge_base(knowledge_base_id)
    if not isinstance(query, str) or not query.strip():
        raise VectorStoreError("查询文本不能为空。")
    limit = vector_store.config.default_top_k if top_k is None else top_k
    if type(limit) is not int or not 1 <= limit <= vector_store.config.max_top_k:
        raise VectorStoreError("top_k 超出允许范围。")
    with stage("dense_retrieval", top_k=limit) as span:
        vector = provider.embed_query(query)
        info = provider.info
        scope = {"instance_ids": instance_ids} if instance_ids is not None else {}
        results = vector_store.search(vector, info, knowledge_base_id, top_k=limit,
                                      document_instance_id=document_instance_id, source_name=source_name, **scope)
        span.metadata.update(model=info.model_name, model_revision=info.model_revision,
                             candidate_count=len(results))
        return results
