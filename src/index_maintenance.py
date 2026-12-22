"""Inspect paired Dense/Sparse instances and maintain the independent Sparse index."""

import argparse
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from .embedding import SentenceTransformerProvider
from .hybrid_retriever import HybridDocumentFilter
from .models import EmbeddingInfo, TextChunk
from .resource_diagnostics import measure_consistency
from .sparse_retriever import ALGORITHM_VERSION, APPLICATION_ID, SCHEMA_VERSION, TOKENIZER_VERSION, SparseIndex
from .vector_store import QdrantVectorStore, VectorStoreConfig, _filter, point_id, validate_knowledge_base


class IndexUnavailableError(ValueError):
    """A required physical index does not exist or cannot be opened."""


class IndexAlignmentError(ValueError):
    """The two indexes do not contain the same completed document instances."""


def require_sparse_index(path: Path) -> None:
    if not path.is_file():
        raise IndexUnavailableError("Sparse 索引尚未建立，请先完成双索引维护。")
    if path.stat().st_size == 0:
        raise IndexUnavailableError("Sparse 索引为空文件，请检查索引路径或重建索引。")


def _sparse_inventory(path: Path, kb: str, selected: frozenset[str] | None = None, *,
                      payloads: dict | None = None) -> dict:
    require_sparse_index(path)
    instances = {}
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            if (db.execute("PRAGMA application_id").fetchone()[0] != APPLICATION_ID or
                    db.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION or
                    db.execute("SELECT tokenizer, algorithm FROM contract").fetchall()
                    != [(TOKENIZER_VERSION, ALGORITHM_VERSION)]):
                raise IndexUnavailableError("Sparse 索引文件格式不兼容。")
            scope = json.dumps(sorted(selected)) if selected is not None else None
            rows = db.execute("""
                SELECT i.instance_id, i.source_name, json_extract(c.payload, '$.source_name'),
                       json_extract(c.payload, '$.document_id'), json_extract(c.payload, '$.file_type'),
                       json_extract(c.payload, '$.chunk_id'), c.payload
                FROM instances AS i LEFT JOIN chunks AS c ON c.kb = i.kb AND c.instance_id = i.instance_id
                WHERE i.kb = ? AND (? IS NULL OR i.instance_id IN (SELECT value FROM json_each(?)))
                """, (kb, scope, scope))
            for instance, source, chunk_source, document, file_type, chunk, payload in rows:
                if chunk_source != source or not all(isinstance(value, str) and value
                                                     for value in (document, file_type, chunk)):
                    raise IndexAlignmentError("Sparse 实例的切片清单不完整。")
                key = (source, document, file_type)
                known_key, chunks = instances.setdefault(instance, (key, set()))
                if key != known_key or chunk in chunks:
                    raise IndexAlignmentError("Sparse 实例的切片清单不一致。")
                chunks.add(chunk)
                if payloads is not None:
                    payloads.setdefault(instance, {})[chunk] = json.loads(payload)
    except sqlite3.Error as exc:
        raise IndexUnavailableError("Sparse 索引清单无法读取。") from exc
    return instances


@measure_consistency
def check_index_alignment(store: QdrantVectorStore, sparse_path: Path, kb: str,
                          info: EmbeddingInfo, *, expected_pairs: list[HybridDocumentFilter] | None = None
                          ) -> list[HybridDocumentFilter]:
    """Match each registered Dense instance to exactly one Sparse chunk set."""
    validate_knowledge_base(kb)
    wanted = None if expected_pairs is None else {
        pair.dense_instance_id: pair.sparse_instance_id for pair in expected_pairs
    }
    if wanted is not None and (len(wanted) != len(expected_pairs) or len(set(wanted.values())) != len(wanted)):
        raise IndexAlignmentError("索引配对重复。")
    sparse_payloads = {} if wanted is not None else None
    inventory = _sparse_inventory(sparse_path, kb, frozenset(wanted.values()) if wanted is not None else None,
                                  payloads=sparse_payloads)
    group = defaultdict(dict)
    for instance_id, (key, chunks) in inventory.items():
        group[key][instance_id] = chunks
    states = dict(store.registry.execute(
        "SELECT instance_id, status FROM instances WHERE kb = ? AND space_id = ?",
        (kb, info.embedding_space_id),
    ))
    if wanted is not None:
        states = {key: value for key, value in states.items() if key in wanted}
        if states.keys() != wanted.keys() or inventory.keys() != set(wanted.values()):
            raise IndexAlignmentError("版本对应的 Dense 或 Sparse 实例缺失。")
    if any(state != "complete" for state in states.values()):
        raise IndexAlignmentError("Dense 索引存在待恢复的入库或删除操作。")
    collection = store.ensure_collection(info, create=False)
    if collection is None:
        raise IndexUnavailableError("当前 Embedding 空间的 Dense 索引尚未建立。")

    pairs = []
    paired_sparse = set()
    for document in store.list_documents(kb):
        if document.embedding_space_id != info.embedding_space_id:
            continue
        dense_id = document.document_instance_id
        if wanted is not None and dense_id not in wanted:
            continue
        key = document.source_name, document.document_id, document.file_type
        ids = set()
        expected_payloads = sparse_payloads[wanted[dense_id]] if wanted is not None else None
        offset = None
        expected = store.instance(dense_id)[3]
        while True:
            points, offset = store.client.scroll(collection, scroll_filter=_filter(kb, dense_id),
                                                 offset=offset, limit=256, with_payload=wanted is not None,
                                                 with_vectors=False)
            ids.update(str(point.id) for point in points)
            if expected_payloads is not None:
                for point in points:
                    payload = point.payload or {}
                    chunk = {key: payload.get(key) for key in TextChunk.__dataclass_fields__}
                    if chunk != expected_payloads.get(chunk["chunk_id"]):
                        raise IndexAlignmentError("Dense 与 Sparse 的切片内容不一致。")
            if len(ids) > expected:
                raise IndexAlignmentError("Dense 实例的切片数量与注册信息不一致。")
            if offset is None:
                break
        if len(ids) != expected:
            raise IndexAlignmentError("Dense 实例的切片清单不完整。")
        matches = [instance_id for instance_id, chunks in group[key].items()
                   if (wanted is None or wanted[dense_id] == instance_id)
                   and len(chunks) == expected and {point_id(document, chunk_id) for chunk_id in chunks} == ids]
        if len(matches) != 1 or matches[0] in paired_sparse:
            raise IndexAlignmentError("Dense 与 Sparse 的文档版本或切片不一致，请核对入库和删除记录。")
        paired_sparse.add(matches[0])
        pairs.append(HybridDocumentFilter(dense_id, matches[0]))
    if paired_sparse != inventory.keys():
        raise IndexAlignmentError("Sparse 存在未配对的文档实例，请核对入库和删除记录。")
    return pairs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="独立维护 Sparse 索引并核对 Dense/Sparse 实例映射")
    parser.add_argument("--sparse-path", type=Path, required=True)
    parser.add_argument("--knowledge-base", required=True)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("ingest").add_argument("document", type=Path)
    delete = actions.add_parser("delete")
    delete.add_argument("sparse_instance_id")
    delete.add_argument("--confirm-delete", action="store_true")
    actions.add_parser("check").add_argument("--db-path", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "ingest":
            result = asdict(SparseIndex(args.sparse_path).ingest_document(args.document, args.knowledge_base))
        elif args.action == "delete":
            if not args.confirm_delete:
                parser.error("删除需要 --confirm-delete。")
            require_sparse_index(args.sparse_path)
            result = {"deleted": SparseIndex(args.sparse_path).delete_document(
                args.knowledge_base, args.sparse_instance_id)}
        else:
            if not (args.db_path / "registry.sqlite3").is_file() or not (
                args.db_path / "vectors" / "meta.json"
            ).is_file():
                raise IndexUnavailableError("Dense 数据库不存在或不完整。")
            with QdrantVectorStore(VectorStoreConfig(args.db_path)) as store:
                result = [asdict(pair) for pair in check_index_alignment(
                    store, args.sparse_path, args.knowledge_base, SentenceTransformerProvider().info)]
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.exit(2, f"索引维护失败：{exc}\n")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
