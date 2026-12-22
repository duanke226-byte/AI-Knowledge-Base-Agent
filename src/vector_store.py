"""Persistent Qdrant Local Mode storage with an explicit completion registry."""

import hashlib
import json
import math
import re
import sqlite3
import uuid
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from collections.abc import Sequence

from qdrant_client import QdrantClient, models

from .config import DENSE_PATH
from .models import DocumentInstance, EmbeddedChunk, EmbeddingInfo, SearchResult, TextChunk
from .resource_diagnostics import record_resource


class VectorStoreError(ValueError):
    """Storage contract, state, or operation failed."""


class DataIntegrityError(VectorStoreError):
    """A stored point does not match its recorded content fingerprint."""


SCHEMA_VERSION = 2


@dataclass(frozen=True)
class VectorStoreConfig:
    storage_path: str | Path = DENSE_PATH
    batch_size: int = 64
    default_top_k: int = 5
    max_top_k: int = 100
    max_ingest_points: int = 4096

    def __post_init__(self):
        if not str(self.storage_path).strip():
            raise VectorStoreError("存储路径不能为空。")
        for name in ("batch_size", "default_top_k", "max_top_k", "max_ingest_points"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise VectorStoreError(f"{name} 必须为正整数。")
        if self.default_top_k > self.max_top_k:
            raise VectorStoreError("默认 top_k 超出上限。")


def validate_knowledge_base(value: str) -> None:
    if not isinstance(value, str) or not value.strip() or len(value) > 200:
        raise VectorStoreError("知识库标识必须为非空字符串且不超过 200 字符。")


def collection_name(space_id: str) -> str:
    if not isinstance(space_id, str) or re.fullmatch(r"[0-9a-f]{64}", space_id) is None:
        raise VectorStoreError("embedding_space_id 必须为 SHA-256 十六进制字符串。")
    return "space_" + space_id


def point_id(instance: DocumentInstance, chunk_id: str) -> str:
    key = json.dumps([instance.knowledge_base_id, instance.document_instance_id,
                      chunk_id, instance.embedding_space_id], ensure_ascii=True)
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def _filter(kb: str, instance_id: str | None = None, source: str | None = None,
            complete_ids: list[str] | None = None) -> models.Filter:
    must = [models.FieldCondition(key="knowledge_base_id", match=models.MatchValue(value=kb))]
    if instance_id is not None:
        must.append(models.FieldCondition(key="document_instance_id", match=models.MatchValue(value=instance_id)))
    if source is not None:
        must.append(models.FieldCondition(key="source_name", match=models.MatchValue(value=source)))
    if complete_ids is not None:
        must.append(models.FieldCondition(key="document_instance_id", match=models.MatchAny(any=complete_ids)))
    return models.Filter(must=must)


class QdrantVectorStore:
    """One client owns a storage directory until close or context exit."""

    def __init__(self, config: VectorStoreConfig | None = None):
        self.config = config or VectorStoreConfig()
        path = Path(self.config.storage_path)
        try:
            path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(path / "vectors"))
        except Exception as exc:
            raise VectorStoreError(f"数据库初始化失败或目录已锁定：{exc}") from exc
        try:
            with ExitStack() as resources:
                resources.callback(self.client.close)
                self.registry = sqlite3.connect(path / "registry.sqlite3")
                resources.callback(self.registry.close)
                self.registry.execute("PRAGMA synchronous=FULL")
                self.registry.execute(
                    "CREATE TABLE IF NOT EXISTS spaces (space_id TEXT PRIMARY KEY, dimensions INTEGER NOT NULL, schema_version INTEGER NOT NULL)"
                )
                self.registry.execute(
                    "CREATE TABLE IF NOT EXISTS space_contracts (space_id TEXT PRIMARY KEY, contract TEXT NOT NULL)"
                )
                self.registry.execute(
                    "CREATE TABLE IF NOT EXISTS instances (instance_id TEXT PRIMARY KEY, kb TEXT NOT NULL, space_id TEXT NOT NULL, "
                    "metadata TEXT NOT NULL, expected INTEGER NOT NULL, status TEXT NOT NULL)"
                )
                self.registry.commit()
                resources.pop_all()
        except Exception as exc:
            raise VectorStoreError(f"注册表初始化失败：{exc}") from exc
        record_resource("qdrant_opens")

    def close(self) -> None:
        try:
            self.registry.close()
        finally:
            self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def ensure_collection(self, info: EmbeddingInfo, *, create: bool = True) -> str | None:
        name = collection_name(info.embedding_space_id)
        if type(info.dimensions) is not int or info.dimensions <= 0:
            raise VectorStoreError("向量维度无效。")
        row = self.registry.execute("SELECT dimensions, schema_version FROM spaces WHERE space_id=?",
                                    (info.embedding_space_id,)).fetchone()
        contract = json.dumps([info.provider, info.model_name, info.model_revision, info.dimensions,
                               info.normalized, info.precision], ensure_ascii=True)
        registered_contract = self.registry.execute("SELECT contract FROM space_contracts WHERE space_id=?",
                                                    (info.embedding_space_id,)).fetchone()
        exists = self.client.collection_exists(name)
        if row is None and not exists:
            if not create:
                return None
            # Registry intent persists before creation. An interrupted creation is detected on retry.
            self.registry.execute("INSERT INTO spaces VALUES (?, ?, ?)", (info.embedding_space_id, info.dimensions, SCHEMA_VERSION))
            self.registry.execute("INSERT INTO space_contracts VALUES (?, ?)", (info.embedding_space_id, contract))
            self.registry.commit()
            try:
                self.client.create_collection(name, vectors_config=models.VectorParams(size=info.dimensions, distance=models.Distance.COSINE))
            except Exception as exc:
                raise VectorStoreError(f"创建 Collection 失败，注册表保留待检查状态：{exc}") from exc
            exists = True
            row = (info.dimensions, SCHEMA_VERSION)
            registered_contract = (contract,)
        if row != (info.dimensions, SCHEMA_VERSION) or registered_contract != (contract,) or not exists:
            raise VectorStoreError("Collection 和持久化空间注册信息缺失或不兼容。")
        params = self.client.get_collection(name).config.params.vectors
        if not isinstance(params, models.VectorParams) or params.size != info.dimensions or params.distance != models.Distance.COSINE:
            raise VectorStoreError("Collection 的向量维度或距离不兼容。")
        return name

    def instance(self, instance_id: str) -> tuple | None:
        return self.registry.execute("SELECT kb, space_id, metadata, expected, status FROM instances WHERE instance_id=?",
                                     (instance_id,)).fetchone()

    def write(self, instance: DocumentInstance, embedded: Sequence[EmbeddedChunk]) -> int:
        validate_knowledge_base(instance.knowledge_base_id)
        if not embedded or len(embedded) > self.config.max_ingest_points:
            raise VectorStoreError("切片数量为空或超出入库上限。")
        info = embedded[0].embedding_info
        if info.embedding_space_id != instance.embedding_space_id:
            raise VectorStoreError("实例向量空间不一致。")
        ids = set()
        points = []
        for index, item in enumerate(embedded):
            chunk, metadata = item.chunk, item.embedding_info
            if (metadata.embedding_space_id != info.embedding_space_id or
                (metadata.provider, metadata.model_name, metadata.model_revision, metadata.dimensions,
                 metadata.normalized, metadata.precision) !=
                (info.provider, info.model_name, info.model_revision, info.dimensions,
                 info.normalized, info.precision)):
                raise VectorStoreError("Embedding 元数据不一致。")
            if not metadata.normalized or metadata.precision != "float32" or type(metadata.token_count) is not int or metadata.token_count <= 0:
                raise VectorStoreError("Embedding 元数据无效。")
            if (chunk.document_id, chunk.source_name, chunk.file_type) != (instance.document_id, instance.source_name, instance.file_type):
                raise VectorStoreError("切片来源与文档实例不一致。")
            if (chunk.chunk_index != index or not chunk.text.strip() or
                chunk.start_offset < 0 or chunk.end_offset - chunk.start_offset != len(chunk.text) or
                chunk.char_count != len(chunk.text) or chunk.block_index < 0 or
                (chunk.file_type == "pdf" and (type(chunk.page_number) is not int or chunk.page_number < 1)) or
                (chunk.file_type != "pdf" and chunk.page_number is not None)):
                raise VectorStoreError("切片来源或偏移无效。")
            vector = item.vector
            if len(vector) != info.dimensions or not all(type(v) in (int, float) and math.isfinite(v) for v in vector):
                raise VectorStoreError("向量维度或数值无效。")
            if not math.isclose(math.hypot(*vector), 1, abs_tol=1e-5):
                raise VectorStoreError("向量必须归一化。")
            identifier = point_id(instance, chunk.chunk_id)
            if identifier in ids:
                raise VectorStoreError("存在重复 Point ID。")
            ids.add(identifier)
            payload = {"schema_version": SCHEMA_VERSION, "knowledge_base_id": instance.knowledge_base_id,
                       "document_instance_id": instance.document_instance_id,
                       **asdict(chunk), **asdict(metadata),
                       "text_hash": hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()}
            points.append(models.PointStruct(id=identifier, vector=vector, payload=payload))
        name = self.ensure_collection(info)
        metadata_json = json.dumps(asdict(instance), ensure_ascii=False, sort_keys=True)
        old = self.instance(instance.document_instance_id)
        expected = len(points)
        if old and (old[0], old[1], old[2], old[3]) != (instance.knowledge_base_id, instance.embedding_space_id, metadata_json, expected):
            raise VectorStoreError("文档实例与已有注册信息冲突。")
        if old and old[4] == "complete":
            raise VectorStoreError("完整实例已存在，禁止覆盖。")
        if old and old[4] != "pending":
            raise VectorStoreError("文档实例处于删除或异常状态。")
        self.registry.execute("INSERT OR IGNORE INTO instances VALUES (?, ?, ?, ?, ?, 'pending')",
                              (instance.document_instance_id, instance.knowledge_base_id,
                               instance.embedding_space_id, metadata_json, expected))
        self.registry.commit()
        try:
            # Pending records are invisible; replay deterministic IDs after interruption.
            for start in range(0, expected, self.config.batch_size):
                self.client.upsert(name, points=points[start:start + self.config.batch_size], wait=True)
            count = self.client.count(name, count_filter=_filter(instance.knowledge_base_id, instance.document_instance_id), exact=True).count
            if count != expected:
                raise VectorStoreError(f"写入数量不一致，预期 {expected}，实际 {count}。")
            self.registry.execute("UPDATE instances SET status='complete' WHERE instance_id=?", (instance.document_instance_id,))
            self.registry.commit()
        except Exception as exc:
            raise VectorStoreError(f"实例写入未完成，可重试：{exc}") from exc
        return expected

    def list_documents(self, knowledge_base_id: str) -> list[DocumentInstance]:
        validate_knowledge_base(knowledge_base_id)
        rows = self.registry.execute("SELECT metadata FROM instances WHERE kb=? AND status='complete' ORDER BY instance_id",
                                     (knowledge_base_id,)).fetchall()
        try:
            return [DocumentInstance(**json.loads(row[0])) for row in rows]
        except (ValueError, TypeError) as exc:
            raise VectorStoreError("实例注册信息损坏。") from exc

    def count(self, knowledge_base_id: str) -> int:
        total = 0
        for doc in self.list_documents(knowledge_base_id):
            row = self.instance(doc.document_instance_id)
            name = collection_name(doc.embedding_space_id)
            if not self.client.collection_exists(name):
                raise VectorStoreError("完整实例对应的 Collection 缺失。")
            actual = self.client.count(name, count_filter=_filter(knowledge_base_id, doc.document_instance_id), exact=True).count
            if actual != row[3]:
                raise VectorStoreError("完整实例记录数量不一致。")
            total += actual
        return total

    def search(self, vector: Sequence[float], info: EmbeddingInfo, knowledge_base_id: str,
               *, top_k: int | None = None, document_instance_id: str | None = None,
               source_name: str | None = None, instance_ids: frozenset[str] | None = None) -> list[SearchResult]:
        validate_knowledge_base(knowledge_base_id)
        top_k = self.config.default_top_k if top_k is None else top_k
        if type(top_k) is not int or not 1 <= top_k <= self.config.max_top_k:
            raise VectorStoreError("top_k 超出允许范围。")
        if (len(vector) != info.dimensions or not all(type(x) in (int, float) and math.isfinite(x) for x in vector)
                or not math.isclose(math.hypot(*vector), 1, abs_tol=1e-5)):
            raise VectorStoreError("查询向量无效。")
        name = self.ensure_collection(info, create=False)
        if name is None:
            return []
        documents = {d.document_instance_id: d for d in self.list_documents(knowledge_base_id)
                     if d.embedding_space_id == info.embedding_space_id
                     and (instance_ids is None or d.document_instance_id in instance_ids)
                     and (document_instance_id is None or d.document_instance_id == document_instance_id)
                     and (source_name is None or d.source_name == source_name)}
        if not documents:
            return []
        hits = self.client.query_points(name, query=list(vector),
                query_filter=_filter(knowledge_base_id, document_instance_id, source_name, list(documents)),
                limit=top_k, with_payload=True, with_vectors=False).points
        return self._restore_hits(hits, documents, info, knowledge_base_id)

    def adjacent_chunks(self, knowledge_base_id, info, instance_id, indices):
        """Fetch exact chunk indices from a caller-authorized active instance."""
        validate_knowledge_base(knowledge_base_id)
        doc = next((doc for doc in self.list_documents(knowledge_base_id)
                    if doc.document_instance_id == instance_id and doc.embedding_space_id == info.embedding_space_id),
                   None)
        if doc is None:
            raise DataIntegrityError("相邻证据的文档实例不可用。")
        name = self.ensure_collection(info, create=False)
        if name is None:
            raise DataIntegrityError("相邻证据的 Collection 不存在。")
        selector = _filter(knowledge_base_id, instance_id)
        selector.must.append(models.FieldCondition(key="chunk_index", match=models.MatchAny(any=sorted(indices))))
        records, continuation = self.client.scroll(name, scroll_filter=selector, limit=len(indices) + 1,
                                                   with_payload=True, with_vectors=False)
        results = self._restore_hits(records, {instance_id: doc}, info, knowledge_base_id, metadata_lookup=True)
        returned = {hit.chunk.chunk_index for hit in results}
        if continuation is not None or not returned <= indices or len(results) != len(returned):
            raise DataIntegrityError("相邻切片位置重复或超出范围。")
        return results

    @staticmethod
    def _restore_hits(hits, documents, info, knowledge_base_id, *, metadata_lookup=False):
        results = []
        for hit in hits:
            try:
                score = 0.0 if metadata_lookup else hit.score
                p = dict(hit.payload)
                if p.pop("schema_version") != SCHEMA_VERSION:
                    raise ValueError("schema version")
                text_hash = p.pop("text_hash", None)
                kb = p.pop("knowledge_base_id")
                instance_id = p.pop("document_instance_id")
                chunk = TextChunk(**{key: p.pop(key) for key in TextChunk.__dataclass_fields__})
                if (not isinstance(chunk.text, str) or not isinstance(text_hash, str) or
                    text_hash != hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()):
                    raise DataIntegrityError("正文完整性校验失败，text_hash 缺失或不匹配。")
                metadata = EmbeddingInfo(**{key: p.pop(key) for key in EmbeddingInfo.__dataclass_fields__})
                doc = documents[instance_id]
                if (p or kb != knowledge_base_id or metadata.embedding_space_id != info.embedding_space_id or
                    metadata.dimensions != info.dimensions or not metadata.normalized or metadata.precision != "float32" or
                    type(chunk.text) is not str or not chunk.text.strip() or
                    any(type(v) is not int or v < 0 for v in (chunk.chunk_index, chunk.block_index, chunk.start_offset, chunk.end_offset, chunk.char_count)) or
                    (chunk.file_type == "pdf" and (type(chunk.page_number) is not int or chunk.page_number < 1)) or
                    (chunk.file_type != "pdf" and chunk.page_number is not None) or
                    type(metadata.token_count) is not int or metadata.token_count <= 0 or
                    (metadata.provider, metadata.model_name, metadata.model_revision) != (info.provider, info.model_name, info.model_revision) or
                    chunk.char_count != len(chunk.text) or chunk.end_offset - chunk.start_offset != len(chunk.text) or
                    (chunk.document_id, chunk.source_name, chunk.file_type) != (doc.document_id, doc.source_name, doc.file_type) or
                    str(hit.id) != point_id(doc, chunk.chunk_id) or not math.isfinite(score)):
                    raise ValueError("payload contract")
                results.append(SearchResult(str(hit.id), instance_id, kb, chunk, metadata, float(score)))
            except DataIntegrityError:
                raise
            except (KeyError, TypeError, ValueError, StopIteration) as exc:
                raise VectorStoreError("检索结果 Payload 损坏或不兼容。") from exc
        return results

    def delete_document(self, knowledge_base_id: str, instance_id: str) -> bool:
        validate_knowledge_base(knowledge_base_id)
        row = self.instance(instance_id)
        if row is None or row[0] != knowledge_base_id:
            return False
        space_id = row[1]
        name = collection_name(space_id)
        self.registry.execute("UPDATE instances SET status='deleting' WHERE instance_id=? AND kb=?", (instance_id, knowledge_base_id))
        self.registry.commit()
        try:
            self.client.delete(name, points_selector=models.FilterSelector(filter=_filter(knowledge_base_id, instance_id)), wait=True)
            if self.client.count(name, count_filter=_filter(knowledge_base_id, instance_id), exact=True).count:
                raise VectorStoreError("删除验证失败。")
            self.registry.execute("DELETE FROM instances WHERE instance_id=? AND kb=?", (instance_id, knowledge_base_id))
            self.registry.commit()
        except Exception as exc:
            raise VectorStoreError(f"删除未完成，可重试：{exc}") from exc
        return True
