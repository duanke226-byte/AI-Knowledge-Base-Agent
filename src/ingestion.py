"""File ingestion through parsing, chunking, embedding and persistent storage."""

import hashlib
import json
import uuid
from dataclasses import asdict

from .chunker import ChunkConfig, chunk_document
from .document_parser import parse_document
from .embedding import EmbeddingProvider, embed_chunks
from .models import DocumentInstance, IngestionResult
from .vector_store import QdrantVectorStore, VectorStoreError, collection_name, point_id, validate_knowledge_base


def dense_instance(document, knowledge_base_id, config, info, version_id=None) -> DocumentInstance:
    # Runtime budgets do not change the content of a valid slice.
    spec = {"version": "chunk-v1", "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap, "strategy": config.strategy}
    fingerprint = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    fields = [knowledge_base_id, document.source_name, document.document_id,
              document.file_type, fingerprint, info.embedding_space_id]
    if version_id is not None:
        fields.append(version_id)
    key = json.dumps(fields, ensure_ascii=True)
    return DocumentInstance(str(uuid.uuid5(uuid.NAMESPACE_URL, key)), knowledge_base_id,
                            document.document_id, document.source_name, document.file_type,
                            info.embedding_space_id, fingerprint)


def ingest_document(file_path, knowledge_base_id: str, provider: EmbeddingProvider,
                    vector_store: QdrantVectorStore, chunk_config: ChunkConfig | None = None, *,
                    version_id: str | None = None) -> IngestionResult:
    validate_knowledge_base(knowledge_base_id)
    config = chunk_config or ChunkConfig()
    document = parse_document(file_path)
    chunks = chunk_document(document, config)
    if not chunks or len(chunks) > vector_store.config.max_ingest_points:
        raise VectorStoreError("切片为空或超过入库上限。")
    info = provider.info
    instance = dense_instance(document, knowledge_base_id, config, info, version_id)
    previous = vector_store.instance(instance.document_instance_id)
    if previous and previous[4] == "complete":
        expected_metadata = json.dumps(asdict(instance), ensure_ascii=False, sort_keys=True)
        if previous[:4] != (knowledge_base_id, info.embedding_space_id, expected_metadata, len(chunks)):
            raise VectorStoreError("已有实例的来源或切片数量不一致。")
        name = vector_store.ensure_collection(info, create=False)
        if name is None:
            raise VectorStoreError("完整实例对应的 Collection 缺失。")
        from .vector_store import _filter
        actual = vector_store.client.count(name, count_filter=_filter(knowledge_base_id, instance.document_instance_id), exact=True).count
        if actual != len(chunks):
            raise VectorStoreError("完整实例的记录数量不一致。")
        expected_ids = {point_id(instance, chunk.chunk_id) for chunk in chunks}
        records, offset = vector_store.client.scroll(name, scroll_filter=_filter(knowledge_base_id, instance.document_instance_id),
                                                      limit=len(chunks) + 1, with_payload=False, with_vectors=False)
        if offset is not None or {str(record.id) for record in records} != expected_ids:
            raise VectorStoreError("完整实例的 Point ID 不一致。")
        return IngestionResult(instance.document_instance_id, knowledge_base_id, document.document_id,
                               name, len(chunks), 0, "already_complete", document.warnings)
    embedded = embed_chunks(chunks, provider)
    written = vector_store.write(instance, embedded)
    return IngestionResult(instance.document_instance_id, knowledge_base_id, document.document_id,
                           collection_name(info.embedding_space_id), len(chunks), written, "complete", document.warnings)
