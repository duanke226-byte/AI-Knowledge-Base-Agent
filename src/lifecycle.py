"""Persistent lifecycle metadata and recoverable operations over two local indexes."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from .chunker import ChunkConfig
from .document_parser import MAX_FILE_BYTES, parse_document
from .hybrid_retriever import HybridDocumentFilter
from .config import lifecycle_path as metadata_path, load_config, use_runtime_config
from .index_maintenance import _sparse_inventory, check_index_alignment
from .ingestion import dense_instance, ingest_document
from .observability import identify_knowledge_base, operation, stage
from .sparse_retriever import sparse_instance_id

_SCHEMA = """
CREATE TABLE IF NOT EXISTS lifecycle_binding (sparse_path TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS knowledge_bases (
 id TEXT PRIMARY KEY, name TEXT NOT NULL, name_key TEXT UNIQUE NOT NULL,
 created_at TEXT NOT NULL, updated_at TEXT NOT NULL, status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
 id TEXT PRIMARY KEY, kb TEXT NOT NULL REFERENCES knowledge_bases(id),
 display_name TEXT NOT NULL, current_version_id TEXT REFERENCES versions(id),
 created_at TEXT NOT NULL, updated_at TEXT NOT NULL, status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS versions (
 id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id),
 content_hash TEXT NOT NULL, source_name TEXT NOT NULL, file_type TEXT NOT NULL,
 created_at TEXT NOT NULL, dense_id TEXT UNIQUE, sparse_id TEXT UNIQUE,
 status TEXT NOT NULL, dense_status TEXT NOT NULL, sparse_status TEXT NOT NULL,
 error_message TEXT, original BLOB
);
CREATE INDEX IF NOT EXISTS lifecycle_documents_kb ON documents(kb);
CREATE INDEX IF NOT EXISTS lifecycle_versions_document ON versions(document_id);
"""
_VERSION_FIELDS = ("id, document_id, content_hash, source_name, file_type, created_at, dense_id, "
                   "sparse_id, status, dense_status, sparse_status, error_message")


class LifecycleError(ValueError):
    """A lifecycle operation cannot be completed safely."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _name(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > 200:
        raise LifecycleError("名称须为 1 至 200 个字符。")
    return value.strip()


@contextmanager
def _connect(path: Path, *, read_only: bool = False):
    target = path.resolve().as_uri() + "?mode=ro" if read_only else path
    with closing(sqlite3.connect(target, uri=read_only)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        yield db


def list_knowledge_bases(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with _connect(path, read_only=True) as db:
        return [dict(row) for row in db.execute("SELECT * FROM knowledge_bases ORDER BY name_key")]


def active_pairs(path: Path, kb: str) -> list[HybridDocumentFilter] | None:
    """None denotes legacy scope. A managed empty or deleting scope yields []."""
    documents = active_documents(path, kb)
    return None if documents is None else [doc.indexes for doc in documents]


@dataclass(frozen=True)
class ActiveDocument:
    document_id: str
    display_name: str
    version_id: str
    source_name: str
    indexes: HybridDocumentFilter


def active_documents(path: Path, kb: str) -> list[ActiveDocument] | None:
    """Read identity and index bindings from one lifecycle snapshot."""
    if not path.is_file():
        return None
    with _connect(path, read_only=True) as db:
        db.execute("BEGIN")
        base = db.execute("SELECT status FROM knowledge_bases WHERE id=?", (kb,)).fetchone()
        if base is None:
            return None
        if base["status"] != "active":
            return []
        rows = db.execute("""
            SELECT d.id,d.display_name,v.id,v.source_name,
                   v.dense_id,v.sparse_id,v.status,v.dense_status,v.sparse_status
            FROM documents d LEFT JOIN versions v
            ON d.current_version_id=v.id AND d.id=v.document_id
            WHERE d.kb=? AND d.status='active' AND d.current_version_id IS NOT NULL ORDER BY d.id
        """, (kb,))
        documents = []
        for document, name, version, source, dense, sparse, status, dense_status, sparse_status in rows:
            if not dense or not sparse or (status, dense_status, sparse_status) != ("active", "ready", "ready"):
                raise LifecycleError("当前版本引用不一致，请检查知识库。")
            documents.append(ActiveDocument(document, name, version, source, HybridDocumentFilter(dense, sparse)))
        return documents


class LifecycleMetadata:
    """Read lifecycle records without opening either index."""

    def __init__(self, path: Path):
        self.path = path

    def _query(self, sql, params=()) -> list[dict]:
        with _connect(self.path, read_only=True) as db:
            return [dict(row) for row in db.execute(sql, params)]

    def _get(self, sql, params) -> dict:
        rows = self._query(sql, params)
        if not rows:
            raise LifecycleError("找不到指定条目。")
        return rows[0]

    def _base(self, kb: str, *, writable: bool = False) -> dict:
        base = self._get("SELECT * FROM knowledge_bases WHERE id=?", (kb,))
        if writable and base["status"] != "active":
            raise LifecycleError("知识库正在删除。")
        return base

    def list_kbs(self) -> list[dict]:
        return list_knowledge_bases(self.path)

    def documents(self, kb: str) -> list[dict]:
        self._base(kb)
        return self._query("SELECT * FROM documents WHERE kb=? ORDER BY display_name,id", (kb,))

    def versions(self, document_id: str) -> list[dict]:
        return self._query(f"SELECT {_VERSION_FIELDS} FROM versions WHERE document_id=? ORDER BY created_at,id",
                           (document_id,))

    def original(self, version_id: str) -> bytes | None:
        return self._get("SELECT original FROM versions WHERE id=?", (version_id,))["original"]

class Lifecycle(LifecycleMetadata):
    """Use one open Dense client to serialize management of this unified metadata scope."""

    def __init__(self, store, sparse, provider):
        self.store, self.sparse, self.provider = store, sparse, provider
        super().__init__(metadata_path(Path(store.config.storage_path)))
        with _connect(self.path) as db:
            db.executescript(_SCHEMA)
            path = str(sparse.path.resolve())
            binding = db.execute("SELECT sparse_path FROM lifecycle_binding").fetchall()
            if not binding:
                db.execute("INSERT INTO lifecycle_binding VALUES (?)", (path,))
            elif [row[0] for row in binding] != [path]:
                raise LifecycleError("当前 Sparse 路径与生命周期登记不一致。")

    @staticmethod
    def _insert_base(db, kb, name):
        stamp = _now()
        try:
            db.execute("INSERT INTO knowledge_bases VALUES (?,?,?,?,?,'active')",
                       (kb, name, name.casefold(), stamp, stamp))
        except sqlite3.IntegrityError as exc:
            raise LifecycleError("知识库名称或标识已存在。") from exc

    @operation("lifecycle")
    def create_kb(self, name: str) -> str:
        kb = str(uuid4())
        with _connect(self.path) as db:
            self._insert_base(db, kb, _name(name))
        return kb

    @operation("lifecycle")
    def rename_kb(self, kb: str, name: str) -> None:
        self._base(kb, writable=True)
        name = _name(name)
        try:
            with _connect(self.path) as db:
                db.execute("UPDATE knowledge_bases SET name=?,name_key=?,updated_at=? WHERE id=?",
                           (name, name.casefold(), _now(), kb))
        except sqlite3.IntegrityError as exc:
            raise LifecycleError("知识库名称已存在。") from exc

    @operation("lifecycle")
    def upload(self, kb: str, source: str, original: bytes, *, document_id: str | None = None,
               display_name: str | None = None) -> dict:
        self._base(kb, writable=True)
        if (not source or Path(source).name != source or any(c in source for c in '/\\:*?"<>|\0')
                or len(source) > 200 or Path(source).suffix.lower() not in {".txt", ".md", ".pdf", ".docx"}):
            raise LifecycleError("请使用有效的 TXT、Markdown、PDF 或 DOCX 文件名。")
        if not isinstance(original, bytes) or not 0 < len(original) <= MAX_FILE_BYTES:
            raise LifecycleError("上传文件为空或超过解析大小限制。")
        digest = hashlib.sha256(original).hexdigest()
        if document_id is not None:
            doc = self._get("SELECT * FROM documents WHERE id=? AND kb=?", (document_id, kb))
            if doc["status"] != "active":
                raise LifecycleError("文档正在删除。")
            for version in self.versions(document_id):
                same = (version["source_name"], version["content_hash"]) == (source, digest)
                if same and version["status"] == "active":
                    return version
                if version["status"] in ("indexing", "failed", "deleting"):
                    if same and version["status"] != "deleting":
                        return self.retry(version["id"])
                    raise LifecycleError("请先完成或删除该文档的待处理版本。")
        else:
            # An identical upload from the new-document form is idempotent.
            matching = self._query("""
                SELECT v.id,v.status FROM versions v JOIN documents d ON d.id=v.document_id
                WHERE d.kb=? AND d.status='active' AND v.source_name=? AND v.content_hash=?
                AND v.status IN ('active','indexing','failed')
            """, (kb, source, digest))
            if matching:
                row = matching[0]
                if row["status"] == "active":
                    return self._get(f"SELECT {_VERSION_FIELDS} FROM versions WHERE id=?", (row["id"],))
                return self.retry(row["id"])
        other_sources = self._query("""
            SELECT v.source_name FROM versions v JOIN documents d ON d.id=v.document_id
            WHERE d.kb=? AND (? IS NULL OR d.id<>?)
        """, (kb, document_id, document_id))
        if any(row["source_name"].casefold() == source.casefold() for row in other_sources):
            raise LifecycleError("该来源名已属于同一知识库的其他文档，请上传到现有文档的版本记录。")
        version_id, stamp = str(uuid4()), _now()
        with _connect(self.path) as db:
            if document_id is None:
                document_id = str(uuid4())
                db.execute("INSERT INTO documents VALUES (?,?,?,NULL,?,?,'active')",
                           (document_id, kb, _name(display_name if display_name is not None else source), stamp, stamp))
            db.execute("""
                INSERT INTO versions VALUES (?,?,?,?,?,?,NULL,NULL,'indexing','pending','pending',NULL,?)
            """, (version_id, document_id, digest, source, Path(source).suffix.lower()[1:], stamp, original))
        return self.retry(version_id)

    def _version(self, version_id):
        return self._get("""
            SELECT v.*,d.kb,d.status AS document_status FROM versions v
            JOIN documents d ON v.document_id=d.id WHERE v.id=?
        """, (version_id,))

    def _index_side(self, version, parsed, source, side):
        kb, vid = version["kb"], version["id"]
        config = ChunkConfig()
        if side == "dense":
            identifier = dense_instance(parsed, kb, config, self.provider.info, vid).document_instance_id
        else:
            identifier = sparse_instance_id(parsed, kb, config, vid)
        if version[f"{side}_id"] not in (None, identifier):
            raise LifecycleError("重试时索引实例标识发生变化。")
        with _connect(self.path) as db:
            db.execute(f"UPDATE versions SET {side}_id=? WHERE id=?", (identifier, vid))
        if side == "dense":
            result = ingest_document(source, kb, self.provider, self.store, config, version_id=vid)
        else:
            result = self.sparse.ingest_document(source, kb, config, version_id=vid)
        if (result.document_instance_id, result.document_id) != (identifier, version["content_hash"]):
            raise LifecycleError("入库返回的实例或内容哈希不一致。")
        return identifier

    @operation("lifecycle")
    def retry(self, version_id: str) -> dict:
        version = self._version(version_id)
        identify_knowledge_base(version["kb"])
        self._base(version["kb"], writable=True)
        if version["status"] not in ("indexing", "failed") or version["document_status"] != "active":
            raise LifecycleError("该版本无法重试入库。")
        errors = []
        with _connect(self.path) as db:
            db.execute("UPDATE versions SET status='indexing',error_message=NULL WHERE id=?", (version_id,))
        try:
            with TemporaryDirectory(prefix="upload-", dir=self.path.parent) as temp:
                source = Path(temp) / version["source_name"]
                original = version["original"]
                if original is None or hashlib.sha256(original).hexdigest() != version["content_hash"]:
                    raise LifecycleError("保存的原始文件与内容哈希不一致。")
                source.write_bytes(original)
                parsed = parse_document(source)
                for side in ("dense", "sparse"):
                    try:
                        with stage("lifecycle_index", operation=side, version_id=version_id,
                                   from_status=version[f"{side}_status"]) as span:
                            self._index_side(version, parsed, source, side)
                            span.metadata["to_status"] = "ready"
                        status = "ready"
                    except Exception as exc:
                        errors.append(f"{side}: {type(exc).__name__}: {exc}")
                        status = "failed"
                    with _connect(self.path) as db:
                        db.execute(f"UPDATE versions SET {side}_status=? WHERE id=?", (status, version_id))
                if not errors:
                    with stage("lifecycle_verify", version_id=version_id):
                        self._verify_version(self._version(version_id))
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
        stamp = _now()
        with _connect(self.path) as db:
            if errors:
                db.execute("UPDATE versions SET status='failed',error_message=? WHERE id=?",
                           ("\n".join(errors), version_id))
            else:
                with stage("lifecycle_publish", operation="publish", version_id=version_id,
                           from_status="indexing", to_status="active", dense_status="ready", sparse_status="ready"):
                    db.execute("UPDATE versions SET status='superseded' WHERE document_id=? AND status='active'",
                               (version["document_id"],))
                    db.execute("UPDATE versions SET status='active' WHERE id=?", (version_id,))
                    db.execute("UPDATE documents SET current_version_id=?,updated_at=? WHERE id=?",
                               (version_id, stamp, version["document_id"]))
            db.execute("UPDATE knowledge_bases SET updated_at=? WHERE id=?", (stamp, version["kb"]))
        return self._get(f"SELECT {_VERSION_FIELDS} FROM versions WHERE id=?", (version_id,))

    def _verify_version(self, version):
        pair = HybridDocumentFilter(version["dense_id"], version["sparse_id"])
        kb = version["kb"]
        check_index_alignment(self.store, self.sparse.path, kb, self.provider.info, expected_pairs=[pair])
        record = self.store.instance(pair.dense_instance_id)
        dense = json.loads(record[2])
        expected = {"document_id": version["content_hash"], "source_name": version["source_name"],
                    "file_type": version["file_type"], "knowledge_base_id": kb,
                    "document_instance_id": pair.dense_instance_id}
        if any(dense.get(key) != value for key, value in expected.items()):
            raise LifecycleError("版本元数据与索引来源或内容哈希不一致。")
        if version["original"] is not None and hashlib.sha256(version["original"]).hexdigest() != version["content_hash"]:
            raise LifecycleError("保存的原始文件内容哈希不匹配。")

    @operation("lifecycle")
    def _delete_version(self, version_id: str) -> None:
        version = self._version(version_id)
        kb = version["kb"]
        identify_knowledge_base(kb)
        with _connect(self.path) as db:
            db.execute("UPDATE documents SET current_version_id=NULL,updated_at=? WHERE current_version_id=?",
                       (_now(), version_id))
            db.execute("UPDATE versions SET status='deleting',error_message=NULL WHERE id=?", (version_id,))
        errors = []
        for side in ("dense", "sparse"):
            identifier = version[f"{side}_id"]
            try:
                with stage("lifecycle_delete", operation=side, version_id=version_id,
                           from_status=version[f"{side}_status"]) as span:
                    if identifier and side == "dense":
                        record = self.store.instance(identifier)
                        if record is not None and record[0] != kb:
                            raise LifecycleError("Dense 实例不属于该知识库。")
                        self.store.delete_document(kb, identifier)
                    elif identifier:
                        with _connect(self.sparse.path, read_only=True) as db:
                            if db.execute("SELECT 1 FROM instances WHERE instance_id=? AND kb<>?",
                                          (identifier, kb)).fetchone():
                                raise LifecycleError("Sparse 实例不属于该知识库。")
                        self.sparse.delete_document(kb, identifier)
                    span.metadata["to_status"] = "deleted"
                status = "deleted"
            except Exception as exc:
                errors.append(f"{side}: {type(exc).__name__}: {exc}")
                status = "delete_failed"
            with _connect(self.path) as db:
                db.execute(f"UPDATE versions SET {side}_status=? WHERE id=?", (status, version_id))
        with _connect(self.path) as db:
            if errors:
                db.execute("UPDATE versions SET error_message=? WHERE id=?", ("\n".join(errors), version_id))
            else:
                db.execute("DELETE FROM versions WHERE id=?", (version_id,))
            db.execute("UPDATE knowledge_bases SET updated_at=? WHERE id=?", (_now(), kb))
        if errors:
            raise LifecycleError("版本部分删除失败，可重试同一删除操作。")

    @operation("lifecycle")
    def delete_version(self, version_id: str) -> None:
        self._base(self._version(version_id)["kb"], writable=True)
        self._delete_version(version_id)

    @operation("lifecycle")
    def delete_document(self, document_id: str) -> None:
        doc = self._get("SELECT * FROM documents WHERE id=?", (document_id,))
        self._base(doc["kb"])
        identify_knowledge_base(doc["kb"])
        with _connect(self.path) as db:
            db.execute("UPDATE documents SET status='deleting',current_version_id=NULL,updated_at=? WHERE id=?",
                       (_now(), document_id))
        for version in self.versions(document_id):
            self._delete_version(version["id"])
        with _connect(self.path) as db:
            db.execute("DELETE FROM documents WHERE id=?", (document_id,))

    @operation("lifecycle")
    def delete_kb(self, kb: str) -> None:
        self._base(kb)
        with _connect(self.path) as db:
            db.execute("UPDATE knowledge_bases SET status='deleting',updated_at=? WHERE id=?", (_now(), kb))
        for doc in self.documents(kb):
            self.delete_document(doc["id"])
        if (self.store.registry.execute("SELECT 1 FROM instances WHERE kb=?", (kb,)).fetchone()
                or _sparse_inventory(self.sparse.path, kb)):
            raise LifecycleError("知识库还有未登记索引实例，需先核对再删除。")
        with _connect(self.path) as db:
            db.execute("DELETE FROM knowledge_bases WHERE id=?", (kb,))

    def check(self, kb: str) -> dict:
        base = self._base(kb)
        issues, versions = [], []
        states = set()
        tracked_dense, tracked_sparse = set(), set()
        for doc in self.documents(kb):
            rows = self.versions(doc["id"])
            active = {row["id"] for row in rows if row["status"] == "active"}
            expected = {doc["current_version_id"]} if doc["current_version_id"] else set()
            if active != expected or (doc["status"] == "deleting" and active):
                issues.append(f'文档 {doc["id"]} 的当前版本引用不一致。')
            states.add(doc["status"])
            for row in rows:
                state = row["status"]
                if row["dense_id"]:
                    tracked_dense.add(row["dense_id"])
                if row["sparse_id"]:
                    tracked_sparse.add(row["sparse_id"])
                if state in ("active", "superseded"):
                    try:
                        self._verify_version(self._version(row["id"]))
                    except Exception as exc:
                        issues.append(f'{row["id"]}: {type(exc).__name__}: {exc}')
                        state = "inconsistent"
                    else:
                        state = "healthy"
                states.add(state)
                versions.append({**row, "health": state})
        actual_dense = {row[0] for row in self.store.registry.execute("SELECT instance_id FROM instances WHERE kb=?", (kb,))}
        try:
            actual_sparse = set(_sparse_inventory(self.sparse.path, kb))
        except Exception as exc:
            issues.append(f"Sparse 清单无法验证: {exc}")
            actual_sparse = set()
        if actual_dense - tracked_dense or actual_sparse - tracked_sparse:
            issues.append("知识库存在未登记的索引实例。")
        status = next((state for state in ("deleting", "inconsistent", "failed", "indexing")
                       if state == base["status"] or state in states or state == "inconsistent" and issues), "healthy")
        return {"status": status, "issues": issues, "versions": versions}

    @operation("lifecycle")
    def adopt_legacy(self, kb: str, name: str | None = None) -> str:
        """Explicitly register a complete legacy snapshot without rebuilding its indexes."""
        known = self._query("SELECT id FROM knowledge_bases WHERE id=?", (kb,))
        if known:
            return kb
        pairs = check_index_alignment(self.store, self.sparse.path, kb, self.provider.info)
        docs = {doc.document_instance_id: doc for doc in self.store.list_documents(kb)}
        if not pairs or len(pairs) != len(docs):
            raise LifecycleError("迁移需要非空、完全配对且属于当前 Embedding 空间的旧知识库。")
        sources = [doc.source_name.casefold() for doc in docs.values()]
        if len(set(sources)) != len(sources):
            raise LifecycleError("历史来源名重复，无法确定逻辑文档归属。")
        check_index_alignment(self.store, self.sparse.path, kb, self.provider.info, expected_pairs=pairs)
        stamp = _now()
        with _connect(self.path) as db:
            self._insert_base(db, kb, _name(name if name is not None else kb))
            for pair in pairs:
                doc = docs[pair.dense_instance_id]
                did, vid = str(uuid4()), str(uuid4())
                db.execute("INSERT INTO documents VALUES (?,?,?,NULL,?,?,'active')",
                           (did, kb, doc.source_name, stamp, stamp))
                db.execute("""
                    INSERT INTO versions VALUES (?,?,?,?,?,?,?,?,'active','ready','ready',NULL,NULL)
                """, (vid, did, doc.document_id, doc.source_name, doc.file_type, stamp,
                      pair.dense_instance_id, pair.sparse_instance_id))
                db.execute("UPDATE documents SET current_version_id=? WHERE id=?", (vid, did))
        return kb


def main() -> None:
    from .embedding import SentenceTransformerProvider
    from .sparse_retriever import SparseIndex
    from .vector_store import QdrantVectorStore

    parser = argparse.ArgumentParser(description="迁移或核对现有知识库")
    parser.add_argument("action", choices=("migrate", "check"))
    parser.add_argument("--db-path", required=True)
    parser.add_argument("--sparse-path", required=True)
    parser.add_argument("--knowledge-base", required=True)
    parser.add_argument("--name")
    args = parser.parse_args()
    try:
        runtime = load_config("cli", dense_path=args.db_path, sparse_path=args.sparse_path)
        if (not (runtime.dense_path / "registry.sqlite3").is_file()
                or not (runtime.dense_path / "vectors" / "meta.json").is_file()
                or not runtime.sparse_path.is_file()):
            parser.error("需要已存在的 Dense 和 Sparse 索引。")
        if args.action == "check" and not runtime.lifecycle_path.is_file():
            parser.error("没有已登记的生命周期元数据。")
        with use_runtime_config(runtime), QdrantVectorStore(runtime.vector_store) as store:
            service = Lifecycle(store, SparseIndex(runtime.sparse_path, read_only=True),
                                SentenceTransformerProvider(runtime.embedding))
            result = (service.adopt_legacy(args.knowledge_base, args.name) if args.action == "migrate"
                      else service.check(args.knowledge_base))
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
