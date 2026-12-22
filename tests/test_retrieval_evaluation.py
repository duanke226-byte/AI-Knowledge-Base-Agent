import json
from pathlib import Path

import pytest

from src.evaluation.dataset import DatasetError, load_dataset
from src.evaluation.metrics import (
    hit_rate_at_k, mean_reciprocal_rank, precision_at_k, recall_at_k, reciprocal_rank,
)
from src.evaluation.retrieval_evaluator import evaluate_retrieval, main, render_markdown
from src.ingestion import ingest_document
from src.vector_store import QdrantVectorStore, VectorStoreConfig
from test_vector_store import Fake


def test_recall_at_k():
    assert recall_at_k(["a", "a", "b"], {"a", "b"}, 2) == 0.5
    assert recall_at_k(["a", "a", "b"], {"a", "b"}, 3) == 1
    assert recall_at_k([], {"a"}, 3) == 0
    assert recall_at_k(["a"], set(), 1) is None


def test_precision_at_k():
    assert precision_at_k(["a", "a", "b"], {"a", "b"}, 3) == 2 / 3
    assert precision_at_k(["a"], {"a"}, 3) == 1 / 3
    assert precision_at_k([], {"a"}, 3) == 0
    assert precision_at_k([], set(), 3) is None


def test_reciprocal_rank():
    assert reciprocal_rank(["b", "b", "a"], {"a"}, 3) == 0.5
    assert reciprocal_rank(["b", "b", "a"], {"a"}, 2) == 0
    assert reciprocal_rank([], {"a"}, 2) == 0
    assert reciprocal_rank(["a"], set(), 1) is None


def test_mean_reciprocal_rank():
    assert mean_reciprocal_rank([(["b", "a"], {"a"}), ([], {"a"}), (["a"], set())], 2) == 0.25
    assert mean_reciprocal_rank([], 2) is None


def test_hit_rate_at_k():
    cases = [(["b", "a"], {"a"}), ([], {"a"}), (["a"], set())]
    assert hit_rate_at_k(cases, 1) == 0
    assert hit_rate_at_k(cases, 2) == 0.5
    assert hit_rate_at_k([( [], set())], 2) is None


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_invalid_k(k):
    for metric in (recall_at_k, precision_at_k, reciprocal_rank):
        with pytest.raises(ValueError):
            metric([], set(), k)
    for metric in (hit_rate_at_k, mean_reciprocal_rank):
        with pytest.raises(ValueError):
            metric([], k)


def _case(case_id="q1", labels=None, answerable=True, version="v1"):
    return {"case_id": case_id, "question": "leave", "relevant_sources": ["a.txt"] if labels is None else labels,
            "expected_answerability": answerable, "dataset_version": version}


def _dataset(tmp_path, *cases):
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(json.dumps(case, ensure_ascii=False) for case in cases), encoding="utf-8")
    return path


@pytest.mark.parametrize(("cases", "line"), [
    ([_case(labels=[])], 1),
    ([_case(labels=["a.txt", "a.txt"])], 1),
    ([_case(labels=["../a.txt"])], 1),
    ([_case(labels=["folder\\a.txt"])], 1),
    ([_case(), _case()], 2),
    ([_case(), _case("q2", version="v2")], 2),
    ([_case(answerable=1)], 1),
])
def test_invalid_dataset(tmp_path, cases, line):
    with pytest.raises(DatasetError, match=f"第 {line} 行"):
        load_dataset(_dataset(tmp_path, *cases))


def test_malformed_json(tmp_path):
    path = tmp_path / "invalid.jsonl"
    path.write_text('{"question":', encoding="utf-8")
    with pytest.raises(DatasetError, match="第 1 行"):
        load_dataset(path)


def test_fake_provider_qdrant_evaluation_and_report(tmp_path):
    dataset = load_dataset(_dataset(tmp_path, _case(), _case("q2", ["a.txt", "b.txt"]),
                                    _case("q3", [], False)))
    provider = Fake()
    with QdrantVectorStore(VectorStoreConfig(tmp_path / "db")) as store:
        for name, body in (("a.txt", "leave policy"), ("b.txt", "engine maintenance")):
            path = tmp_path / name
            path.write_text(body, encoding="utf-8")
            ingest_document(path, "evaluation", provider, store)
        report = evaluate_retrieval(dataset, provider, store, "evaluation", 1)
        empty = evaluate_retrieval(dataset, provider, store, "empty", 2)
        assert not empty["cases"][0]["retrieved_results"] and empty["recall_at_k"] == 0
    restored = json.loads(json.dumps(report, allow_nan=False))
    assert restored["cases"][0]["ranked_sources"] == ["a.txt"]
    assert restored["cases"][1]["missing_sources"] == ["b.txt"]
    assert restored["cases"][2]["recall_at_k"] is None
    assert restored["recall_at_k"] == 0.75
    assert restored["recall_at_k"] != 2 / 3  # Micro recall across the three labels.
    assert "宏平均" in restored["metric_definitions"]["recall_aggregation"]
    assert "Chunk Top-K" in restored["metric_definitions"]["precision_at_k"]
    assert restored["mrr"] == restored["hit_rate_at_k"] == restored["precision_at_k"] == 1
    assert restored["unanswerable_with_results"] == 1
    assert restored["failure_case_ids"] == ["q2"]
    assert "Recall@1 0.750000" in render_markdown(report)
    assert "同名文件" in render_markdown(report)


def test_cli_refuses_existing_database_and_its_children(tmp_path):
    db = tmp_path / "existing"
    db.mkdir()
    (db / "registry.sqlite3").touch()
    for target in (db, db / "child"):
        with pytest.raises(SystemExit) as exc:
            main(["--db-path", str(target), "--output-dir", str(tmp_path / "reports")])
        assert exc.value.code == 2
    assert list(db.iterdir()) == [db / "registry.sqlite3"]


@pytest.mark.real_model
def test_real_evaluation_index_and_retrieval(tmp_path):
    root = Path(__file__).resolve().parents[1]
    dataset_path = root / "evaluation" / "retrieval_v1.jsonl"
    dataset = load_dataset(dataset_path)
    assert len(dataset.cases) == 18
    assert sum(case.expected_answerability for case in dataset.cases) == 15
    output = tmp_path / "reports"
    assert main(["--dataset", str(dataset_path), "--top-k", "5", "--output-dir", str(output),
                 "--db-path", str(tmp_path / "db")]) == 0
    json_file, = output.glob("*/retrieval_report.json")
    report = json.loads(json_file.read_text(encoding="utf-8"))
    assert report["total_cases"] == 18 and len(report["corpus"]) == 8
    assert report["embedding"]["model_name"] == "intfloat/multilingual-e5-small"
    assert report["cases"][0]["retrieved_results"]
    for row in report["cases"]:
        hits = row["retrieved_results"]
        assert len(hits) <= 5
        assert [hit["score"] for hit in hits] == sorted((hit["score"] for hit in hits), reverse=True)
    assert json_file.with_suffix(".md").is_file()
