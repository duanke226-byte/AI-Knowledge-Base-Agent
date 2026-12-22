"""Persistent, knowledge-base-scoped BM25 retrieval without model inference."""

import json
import math
import re
import sqlite3
import unicodedata
import uuid
from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass
from heapq import nsmallest
from itertools import pairwise
from pathlib import Path

from .chunker import ChunkConfig, chunk_document
from .config import SPARSE_PATH
from .document_parser import parse_document
from .models import TextChunk
from .observability import timed
from .resource_diagnostics import record_resource

TOKENIZER_VERSION = "nfkc-word-cjk12-v1"
ALGORITHM_VERSION = "bm25-okapi-v1"
K1 = 1.2
B = 0.75
MAX_TOP_K = 100
APPLICATION_ID = 0x53505253
SCHEMA_VERSION = 1
DEFAULT_PATH = SPARSE_PATH
_CJK = (
    "[\u3041-\u3096\u309d-\u309f\u30a1-\u30fa\u30fc-\u30ff\u31f0-\u31ff"
    "\u3400-\u4dbf\u4e00-\u9fff"
    "\uf900-\ufaff\U00020000-\U0002fa1f\U00030000-\U000323af]"
)
_TOKEN = re.compile(rf"{_CJK}+|(?:(?!{_CJK})[^\W_])+")
_SCHEMA = (
    "CREATE TABLE contract (tokenizer TEXT NOT NULL, algorithm TEXT NOT NULL)",
    """CREATE TABLE instances (
           kb TEXT NOT NULL, instance_id TEXT NOT NULL, source_name TEXT NOT NULL,
           PRIMARY KEY (kb, instance_id))""",
    """CREATE TABLE chunks (
           id INTEGER PRIMARY KEY, kb TEXT NOT NULL, instance_id TEXT NOT NULL,
           chunk_index INTEGER NOT NULL, length INTEGER NOT NULL, payload TEXT NOT NULL,
           UNIQUE (kb, id), UNIQUE (kb, instance_id, chunk_index),
           FOREIGN KEY (kb, instance_id) REFERENCES instances ON DELETE CASCADE)""",
    """CREATE TABLE postings (
           kb TEXT NOT NULL, term TEXT NOT NULL, chunk_id INTEGER NOT NULL, frequency INTEGER NOT NULL,
           PRIMARY KEY (kb, term, chunk_id),
           FOREIGN KEY (kb, chunk_id) REFERENCES chunks (kb, id) ON DELETE CASCADE)""",
    "CREATE INDEX postings_chunk ON postings (kb, chunk_id)",
)
_MATCHES = """
    WITH matches AS (
        SELECT p.term, p.chunk_id, p.frequency, c.length, c.instance_id, c.chunk_index,
               i.source_name, COUNT(*) OVER (PARTITION BY p.term) AS df
        FROM postings AS p
        JOIN chunks AS c ON c.kb = p.kb AND c.id = p.chunk_id
        JOIN instances AS i ON i.kb = c.kb AND i.instance_id = c.instance_id
        WHERE p.kb = ? AND p.term IN (SELECT value FROM json_each(?))
          AND (? IS NULL OR c.instance_id IN (SELECT value FROM json_each(?)))
    )
    SELECT chunk_id, frequency, length, instance_id, chunk_index, source_name, df
    FROM matches
    WHERE (? IS NULL OR source_name = ?) AND (? IS NULL OR instance_id = ?)
    ORDER BY term, chunk_id
"""


@dataclass(frozen=True)
class SparseSearchResult:
    document_instance_id: str
    knowledge_base_id: str
    chunk: TextChunk
    score: float
    rank: int


@dataclass(frozen=True)
class SparseIngestionResult:
    document_instance_id: str
    document_id: str
    chunk_count: int
    written_count: int


def tokenize(text: str) -> list[str]:
    """Preserve whole non-CJK words and emit CJK character unigrams and bigrams."""
    terms = []
    for match in _TOKEN.finditer(unicodedata.normalize("NFKC", text).casefold()):
        word = match.group()
        if re.match(_CJK, word):
            terms.extend(word)
            terms.extend(a + b for a, b in pairwise(word))
        else:
            terms.append(word)
    return terms


def _validate_kb(value: str) -> None:
    if not isinstance(value, str) or not value.strip() or len(value) > 200:
        raise ValueError("知识库标识必须为非空字符串且不超过 200 字符。")


def sparse_instance_id(document, knowledge_base_id, config, version_id=None) -> str:
    fields = [knowledge_base_id, document.source_name, document.document_id, document.file_type,
              "chunk-v1", config.chunk_size, config.chunk_overlap, config.strategy]
    if version_id is not None:
        fields.append(version_id)
    return str(uuid.uuid5(uuid.NAMESPACE_URL, json.dumps(fields)))


class SparseIndex:
    """SQLite index with atomic ingestion and deletion scoped by knowledge base."""

    def __init__(self, path: str | Path = DEFAULT_PATH, *, read_only: bool = False):
        self.path = Path(path)
        self.read_only = read_only
        if not read_only:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN" if read_only else "BEGIN IMMEDIATE")
            application = db.execute("PRAGMA application_id").fetchone()[0]
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if not read_only and application == version == 0 and not db.execute("SELECT 1 FROM sqlite_schema").fetchone():
                for statement in _SCHEMA:
                    db.execute(statement)
                db.execute("INSERT INTO contract VALUES (?, ?)", (TOKENIZER_VERSION, ALGORITHM_VERSION))
                db.execute(f"PRAGMA application_id = {APPLICATION_ID}")
                db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            elif (application != APPLICATION_ID or version != SCHEMA_VERSION or
                  db.execute("SELECT tokenizer, algorithm FROM contract").fetchall()
                  != [(TOKENIZER_VERSION, ALGORITHM_VERSION)]):
                raise ValueError("SQLite 文件与 Sparse 索引不兼容。")
        record_resource("sparse_opens")

    def _connect(self) -> sqlite3.Connection:
        if self.read_only:
            db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        else:
            db = sqlite3.connect(self.path)
        try:
            db.execute("PRAGMA foreign_keys = ON")
        except BaseException:
            db.close()
            raise
        return db

    def chunks_at(self, kb: str, instance_id: str, indices: set[int]) -> dict[int, TextChunk]:
        _validate_kb(kb)
        with closing(self._connect()) as db:
            rows = db.execute("""SELECT chunk_index, payload FROM chunks
                WHERE kb=? AND instance_id=? AND chunk_index IN (SELECT value FROM json_each(?))""",
                              (kb, instance_id, json.dumps(sorted(indices)))).fetchall()
        return {index: TextChunk(**json.loads(payload)) for index, payload in rows}

    def ingest_document(self, file_path: str | Path, knowledge_base_id: str,
                        chunk_config: ChunkConfig | None = None, *,
                        version_id: str | None = None) -> SparseIngestionResult:
        _validate_kb(knowledge_base_id)
        config = chunk_config or ChunkConfig()
        document = parse_document(file_path)
        chunks = chunk_document(document, config)
        if not 1 <= len(chunks) <= 4096:
            raise ValueError("Sparse 入库需要 1 至 4096 个切片。")
        instance_id = sparse_instance_id(document, knowledge_base_id, config, version_id)
        with closing(self._connect()) as db, db:
            inserted = db.execute(
                "INSERT INTO instances VALUES (?, ?, ?) ON CONFLICT (kb, instance_id) DO NOTHING",
                (knowledge_base_id, instance_id, document.source_name),
            ).rowcount
            if inserted:
                for chunk in chunks:
                    counts = Counter(tokenize(chunk.text))
                    cursor = db.execute(
                        "INSERT INTO chunks (kb, instance_id, chunk_index, length, payload) VALUES (?, ?, ?, ?, ?)",
                        (knowledge_base_id, instance_id, chunk.chunk_index, counts.total(),
                         json.dumps(asdict(chunk), ensure_ascii=False)),
                    )
                    db.executemany("INSERT INTO postings VALUES (?, ?, ?, ?)",
                                   ((knowledge_base_id, term, cursor.lastrowid, count)
                                    for term, count in counts.items()))
        return SparseIngestionResult(instance_id, document.document_id, len(chunks), len(chunks) if inserted else 0)

    def delete_document(self, knowledge_base_id: str, document_instance_id: str) -> bool:
        _validate_kb(knowledge_base_id)
        with closing(self._connect()) as db, db:
            return db.execute("DELETE FROM instances WHERE kb = ? AND instance_id = ?",
                              (knowledge_base_id, document_instance_id)).rowcount == 1

    @timed("sparse_retrieval")
    def retrieve(self, query: str, knowledge_base_id: str, *, top_k: int = 5,
                 source_name: str | None = None, document_instance_id: str | None = None,
                 instance_ids: frozenset[str] | None = None) -> list[SparseSearchResult]:
        _validate_kb(knowledge_base_id)
        if type(top_k) is not int or not 1 <= top_k <= MAX_TOP_K:
            raise ValueError(f"top_k 必须为 1 至 {MAX_TOP_K} 的整数。")
        if not isinstance(query, str) or not query.strip() or len(query) > 4096:
            raise ValueError("查询必须为非空字符串且不超过 4096 字符。")
        terms = sorted(set(tokenize(query)))
        if not terms:
            return []
        scope = json.dumps(sorted(instance_ids)) if instance_ids is not None else None

        with closing(self._connect()) as db, db:
            # Pin statistics, postings and result payloads to the same read snapshot.
            db.execute("BEGIN")
            total, avg_length = db.execute(
                "SELECT COUNT(*), AVG(length) FROM chunks WHERE kb = ? AND "
                "(? IS NULL OR instance_id IN (SELECT value FROM json_each(?)))",
                (knowledge_base_id, scope, scope),
            ).fetchone()
            if not avg_length:
                return []
            scores: dict[int, float] = {}
            identities: dict[int, tuple[str, str, int]] = {}
            matches = db.execute(_MATCHES, (knowledge_base_id, json.dumps(terms), scope, scope, source_name, source_name,
                                            document_instance_id, document_instance_id))
            for chunk_id, frequency, length, instance_id, chunk_index, source, df in matches:
                idf = math.log1p((total - df + 0.5) / (df + 0.5))
                norm = K1 * (1 - B + B * length / avg_length)
                contribution = idf * frequency * (K1 + 1) / (frequency + norm)
                scores[chunk_id] = scores.get(chunk_id, 0.0) + contribution
                identities[chunk_id] = (source, instance_id, chunk_index)
            ranked = nsmallest(top_k, scores, key=lambda item: (-scores[item], *identities[item]))
            results = []
            for rank, chunk_id in enumerate(ranked, 1):
                payload, = db.execute("SELECT payload FROM chunks WHERE kb = ? AND id = ?",
                                      (knowledge_base_id, chunk_id)).fetchone()
                results.append(SparseSearchResult(identities[chunk_id][1], knowledge_base_id,
                                                  TextChunk(**json.loads(payload)), scores[chunk_id], rank))
            return results
