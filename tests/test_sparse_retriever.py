"""Regression tests for the independent SQLite/BM25 retrieval path."""

import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from src.evaluation.dataset import EvaluationCase, EvaluationDataset, load_dataset
from src.evaluation.sparse_evaluator import evaluate_sparse
from src.sparse_retriever import SparseIndex, tokenize
from test_document_parser import make_pdf


@pytest.fixture
def index(tmp_path):
    return SparseIndex(tmp_path / "sparse.sqlite3")


def _ingest(index, tmp_path, name, text, kb="main"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return index.ingest_document(path, kb)


def test_bm25_ranking_and_provenance(index, tmp_path):
    first = _ingest(index, tmp_path, "repeated.txt", "leave leave other")
    _ingest(index, tmp_path, "once.txt", "leave other other")
    _ingest(index, tmp_path, "unmatched.txt", "other other other")

    ranked = index.retrieve("ＬＥＡＶＥ leave", "main")
    assert [hit.chunk.source_name for hit in ranked] == ["repeated.txt", "once.txt"]
    assert [hit.rank for hit in ranked] == [1, 2]
    assert ranked[0].document_instance_id == first.document_instance_id
    assert ranked[0].chunk.document_id == first.document_id
    assert ranked[0].chunk.chunk_id
    assert ranked[0].chunk.text == "leave leave other"
    assert ranked[0].chunk.page_number is None
    assert (ranked[0].chunk.start_offset, ranked[0].chunk.end_offset) == (0, 17)
    idf = math.log1p(1.5 / 2.5)
    assert ranked[0].score == pytest.approx(idf * 2 * 2.2 / 3.2)
    assert ranked[1].score == pytest.approx(idf)
    assert index.retrieve("leave", "main", top_k=1) == ranked[:1]


def test_filters_are_exact_and_stay_inside_kb(index, tmp_path):
    primary = _ingest(index, tmp_path, "policy.txt", "leave vacation")
    _ingest(index, tmp_path, "other.txt", "leave")
    foreign = _ingest(index, tmp_path, "policy.txt", "leave foreign", "other-kb")
    all_hits = index.retrieve("leave", "main")
    expected = [hit for hit in all_hits if hit.document_instance_id == primary.document_instance_id]
    assert len(all_hits) == 2 and len(expected) == 1
    assert {hit.knowledge_base_id for hit in all_hits} == {"main"}
    for filters in ({"source_name": "policy.txt"}, {"document_instance_id": primary.document_instance_id}):
        filtered, = index.retrieve("leave", "main", **filters)
        assert filtered.score == expected[0].score and filtered.rank == 1
    assert not index.retrieve("leave", "main", source_name="Policy.txt")
    assert not index.retrieve("leave", "main", source_name="%' OR 1=1 --")
    assert not index.retrieve("leave", "main", source_name="other.txt",
                              document_instance_id=primary.document_instance_id)
    assert not index.retrieve("leave", "main", source_name="policy.txt",
                              document_instance_id=foreign.document_instance_id)
    assert not index.retrieve("leave", "unknown")


def test_duplicate_reload_and_delete_cascades(index, tmp_path):
    initial = _ingest(index, tmp_path, "policy.txt", "vacation days")
    duplicate = _ingest(index, tmp_path, "policy.txt", "vacation days")
    assert duplicate.document_instance_id == initial.document_instance_id
    assert initial.written_count == duplicate.chunk_count == 1
    assert duplicate.written_count == 0

    reloaded = SparseIndex(index.path)
    before = index.retrieve("vacation", "main")
    assert len(before) == 1 and reloaded.retrieve("vacation", "main") == before
    assert not reloaded.delete_document("unrelated", initial.document_instance_id)
    assert reloaded.delete_document("main", initial.document_instance_id)
    assert not reloaded.delete_document("main", initial.document_instance_id)
    assert not SparseIndex(index.path).retrieve("vacation", "main")
    with closing(sqlite3.connect(index.path)) as db:
        assert db.execute("SELECT COUNT(*) FROM postings").fetchone()[0] == 0
    assert _ingest(index, tmp_path, "policy.txt", "vacation days").written_count == 1


def test_failed_ingestion_rolls_back(index, tmp_path):
    with closing(sqlite3.connect(index.path)) as db, db:
        db.execute("""CREATE TRIGGER reject_term BEFORE INSERT ON postings WHEN NEW.term = 'fail'
                      BEGIN SELECT RAISE(ABORT, 'test failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="test failure"):
        _ingest(index, tmp_path, "policy.txt", "vacation fail")
    assert not index.retrieve("vacation", "main")
    with closing(sqlite3.connect(index.path)) as db, db:
        assert db.execute("SELECT COUNT(*) FROM instances").fetchone()[0] == 0
        db.execute("DROP TRIGGER reject_term")
    assert _ingest(index, tmp_path, "policy.txt", "vacation fail").written_count == 1


@pytest.mark.parametrize("document,query", [
    ("员工享有带薪年假", "年假"),
    ("Expenses include lodging", "LODGING"),
    ("セキュリティ研修を受けます", "セキュリティ研修"),
])
def test_multilingual_retrieval(index, tmp_path, document, query):
    _ingest(index, tmp_path, "policy.txt", document)
    _ingest(index, tmp_path, "other.txt", "another document")
    assert [hit.chunk.source_name for hit in index.retrieve(query, "main")] == ["policy.txt"]


def test_tokenization_boundaries():
    assert tokenize("Ｐａｉｄ・年假 研修") == ["paid", "年", "假", "年假", "研", "修", "研修"]
    assert tokenize("ｾｷ") == ["セ", "キ", "セキ"]


def test_physical_page_is_preserved(index, tmp_path):
    path = tmp_path / "policy.pdf"
    make_pdf(path, [None, b"BT /F1 12 Tf 10 90 Td (Paid leave applies.) Tj ET"])
    index.ingest_document(path, "main")
    hit, = index.retrieve("leave", "main")
    assert hit.chunk.page_number == 2
    assert hit.chunk.start_offset == 0
    assert hit.chunk.end_offset == len(hit.chunk.text)


@pytest.mark.parametrize("query", ["", "  ", None])
def test_empty_query(index, query):
    with pytest.raises(ValueError, match="查询"):
        index.retrieve(query, "main")
    assert not index.retrieve("?!", "main")


@pytest.mark.parametrize("top_k", [0, -1, 101, True, 2.5])
def test_invalid_top_k(index, top_k):
    with pytest.raises(ValueError, match="top_k"):
        index.retrieve("leave", "main", top_k=top_k)


def test_ties_are_stable_across_reversed_ingestion(index, tmp_path):
    other = SparseIndex(tmp_path / "other.sqlite3")
    for store, order in ((index, ["z.txt", "a.txt"]), (other, ["a.txt", "z.txt"])):
        for name in order:
            _ingest(store, tmp_path, name, "same leave")
    assert index.retrieve("leave", "main") == other.retrieve("leave", "main")
    assert [hit.chunk.source_name for hit in index.retrieve("leave", "main")] == ["a.txt", "z.txt"]


def test_refuses_unrelated_sqlite_database(tmp_path):
    path = tmp_path / "registry.sqlite3"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE unrelated (id INTEGER PRIMARY KEY)")
    with pytest.raises(ValueError, match="不兼容"):
        SparseIndex(path)


def test_evaluation_keeps_phase_61_denominator_deduplication_and_fixed_k(index, tmp_path):
    _ingest(index, tmp_path, "policy.txt", "leave", "main")
    _ingest(index, tmp_path, "policy.txt", "leave rights", "main")
    dataset = EvaluationDataset("test-v1", (
        EvaluationCase("partial", "leave", ("policy.txt", "missing.txt"), True),
        EvaluationCase("miss", "dental", ("policy.txt",), True),
        EvaluationCase("no-evidence", "leave", (), False),
    ))
    report = json.loads(json.dumps(evaluate_sparse(dataset, index, "main"), allow_nan=False))
    assert report["recall_at_k"] == 0.25
    assert report["precision_at_k"] == 0.1
    assert report["mrr"] == report["hit_rate_at_k"] == 0.5
    assert report["failure_case_ids"] == ["partial", "miss"]
    assert report["no_evidence_case_ids"] == ["no-evidence"]
    assert report["unanswerable_with_results"] == 1
    assert report["cases"][2]["recall_at_k"] is None
    assert report["cases"][0]["ranked_sources"] == ["policy.txt"]
    assert len(report["cases"][0]["retrieved_results"]) == 2


def test_original_18_cases_and_corpus(index):
    root = Path(__file__).resolve().parents[1]
    dataset = load_dataset(root / "evaluation" / "retrieval_v1.jsonl")
    for path in sorted((root / "evaluation" / "corpus").iterdir()):
        index.ingest_document(path, "main")
    report = evaluate_sparse(dataset, index, "main")
    assert report["dataset_version"] == "synthetic-policy-v1.0"
    assert (report["total_cases"], report["answerable_cases"], report["unanswerable_cases"]) == (18, 15, 3)
    assert [row["case_id"] for row in report["cases"]] == [case.case_id for case in dataset.cases]
