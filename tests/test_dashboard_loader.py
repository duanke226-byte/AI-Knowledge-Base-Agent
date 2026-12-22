"""Regression coverage for saved report compatibility and read-only navigation."""

import json
import pytest
from streamlit.testing.v1 import AppTest

from src.evaluation.dashboard_loader import scan_reports


def _write(root, run, filename, report):
    path = root / run / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    return path


def _retrieval():
    def hit(name, score):
        return {"chunk": {"source_name": name, "text": "合成政策"}, "score": score}

    return {
        "dataset_version": "synthetic-policy-v1.0",
        "embedding": {"model_name": "intfloat/multilingual-e5-small"},
        "top_k": 3, "total_cases": 3, "answerable_cases": 2, "unanswerable_cases": 1,
        "recall_at_k": 0.5, "mrr": 0.25, "hit_rate_at_k": 0.5, "precision_at_k": 1 / 6,
        "failure_case_ids": ["en-05"],
        "cases": [
            {"case_id": "en-05", "question": "When does leave expire?", "expected_answerability": True,
             "relevant_sources": ["leave.md"], "missing_sources": ["leave.md"],
             "retrieved_results": [hit("travel.md", 0.9)], "recall_at_k": 0},
            {"case_id": "ja-04", "question": "給与日はいつですか？", "expected_answerability": True,
             "relevant_sources": ["payroll.md"], "missing_sources": [], "recall_at_k": 1,
             "retrieved_results": [hit("travel.md", 0.9), hit("travel.md", 0.8), hit("payroll.md", 0.7)]},
            {"case_id": "zh-06", "question": "公司有产假吗？", "expected_answerability": False,
             "relevant_sources": [], "missing_sources": [], "retrieved_results": [hit("leave.md", 0.8)]},
        ],
    }


def _generation():
    return {
        "dataset_version": "synthetic-generation-v1.0", "top_k": 3,
        "total_cases": 1, "evaluable_cases": 1, "generator_models": ["deepseek-flash"],
        "judge_models": ["deepseek-flash"], "judge_prompt_version": "generation-judge-v1",
        "timestamp": "2026-12-06T10:00:00+08:00",
        "metrics": {"faithfulness": {"mean": 0, "evaluated_cases": 1},
                    "answer_correctness": {"mean": None, "evaluated_cases": 0}},
        "cases": [{
            "case_id": "en-05", "question": "When does leave expire?", "expected_answerability": True,
            "relevant_sources": ["leave.md"], "outcome": "retrieval_failure",
            "missing_context_sources": ["leave.md"], "failures": ["missing_relevant_context"],
            "context": [{"source_id": "S1", "source_name": "travel.md", "text": "Travel policy"}],
            "response": {"status": "answered", "answer": "It expires after a year. [S1]",
                         "citations": [{"source_id": "S1", "source_name": "travel.md"}]},
            "judge": {"result": {"reason": "No leave evidence"}},
            "metrics": {"faithfulness": 0, "citation_id_validity": 1, "citation_support_rate": 0},
        }],
    }


@pytest.fixture
def report_dirs(tmp_path):
    retrieval = tmp_path / "retrieval-evaluation"
    generation = tmp_path / "generation-evaluation"
    retrieval.mkdir()
    generation.mkdir()
    return retrieval, generation


def test_retrieval_report_and_failure(report_dirs):
    retrieval, _ = report_dirs
    _write(retrieval, "run-1", "retrieval_report.json", _retrieval())
    result = scan_reports(*report_dirs)
    run, = result.runs
    assert not result.warnings
    assert run.kind == "retrieval"
    assert run.metrics["mrr"].value == 0.25
    assert run.metrics["mrr"].sample_count == 2
    assert run.no_evidence_cases == 1
    failed, successful, no_evidence = run.cases
    assert failed.failure_categories == ("retrieval_failure",)
    assert failed.missing_sources == ("leave.md",)
    assert [record.source_rank for record in successful.retrieved] == [1, 1, 2]
    assert [record.chunk_rank for record in successful.retrieved] == [1, 2, 3]
    assert [record.hit for record in successful.retrieved] == [False, False, True]
    assert successful.language == "ja"
    assert not no_evidence.failure_categories
    assert no_evidence.retrieved[0].hit is None


def test_generation_report_preserves_measured_zero_and_null(report_dirs):
    _, generation = report_dirs
    _write(generation, "pilot", "generation_report.json", _generation())
    run, = scan_reports(*report_dirs).runs
    assert run.timestamp == "2026-12-06T10:00:00+08:00"
    assert run.evaluable_cases == 1
    assert run.metrics["faithfulness"].value == 0
    assert run.metrics["answer_correctness"].value is None
    assert run.metrics["answer_correctness"].sample_count == 0
    case, = run.cases
    assert case.rag_status == "answered"
    assert case.citations[0]["source_id"] == case.context[0]["source_id"]
    assert case.judge_result["reason"] == "No leave evidence"
    assert case.failure_categories == (
        "retrieval_failure", "unfaithful_answer", "citation_failure", "missing_relevant_context",
    )


@pytest.mark.parametrize("version,name,answer_field,score", [
    ("v1", "judge_adversarial.json", "answer_with_citation", 0.5),
    ("v2", "judge_adversarial_v2.json", "generator_answer", 1),
])
def test_historical_adversarial_shapes(report_dirs, version, name, answer_field, score):
    _, generation = report_dirs
    _write(generation, "unrelated-directory-name", name, {
        "case_id": "en-05", "original_context": [], "citation": {"source_id": "S1"},
        "judge_model": "deepseek-flash", "judge_prompt_version": f"generation-judge-{version}",
        answer_field: "12 months [S1]", "metrics": {"answer_relevancy": score, "faithfulness": 0},
        "judge": {"result": {"reason": "Unsupported"}}, "missing_context_sources": ["leave.md"],
    })
    run, = scan_reports(*report_dirs).runs
    assert run.kind == "adversarial"
    assert run.prompt_version == f"generation-judge-{version}"
    assert run.judge_models == ("deepseek-flash",)
    assert run.generator_models == ()
    assert run.dataset_version is run.timestamp is None
    assert run.metrics["answer_relevancy"].value == score
    assert run.metrics["answer_relevancy"].sample_count == 1
    assert run.metrics["answer_correctness"].value is None
    assert run.cases[0].answer == "12 months [S1]"


def test_empty_and_missing_directories(report_dirs):
    assert not scan_reports(*report_dirs).runs
    missing = scan_reports(report_dirs[0] / "missing", report_dirs[1])
    assert not missing.runs
    assert len(missing.warnings) == 1


def test_multiple_runs_remain_available_with_corrupt_and_wrong_type_reports(report_dirs):
    retrieval, generation = report_dirs
    for run_id in ("run-1", "run-2"):
        _write(retrieval, run_id, "retrieval_report.json", _retrieval())
    corrupt = _write(retrieval, "bad", "retrieval_report.json", {})
    corrupt.write_text("{ invalid", encoding="utf-8")
    _write(generation, "wrong", "generation_report.json", _retrieval())
    _write(generation, "ignored", "en-05.json", {})
    catalog = scan_reports(*report_dirs)
    assert [run.run_id for run in catalog.runs] == ["run-1", "run-2"]
    assert len(catalog.warnings) == 2
    assert "JSONDecodeError" in catalog.warnings[0]


def test_partial_report_keeps_known_fields_and_skips_malformed_cases(report_dirs):
    retrieval, _ = report_dirs
    _write(retrieval, "partial", "retrieval_report.json", {
        "mrr": None, "cases": [{"case_id": "custom"}, {}, {"case_id": "custom"}],
    })
    catalog = scan_reports(*report_dirs)
    run, = catalog.runs
    case, = run.cases
    assert run.dataset_version is run.answerable_cases is None
    assert not run.metrics
    assert case.question is case.answerable is case.retrieved is case.language is None
    assert len(catalog.warnings) == 1


def test_dashboard_displays_failures_citations_and_na(report_dirs, monkeypatch):
    import evaluation_dashboard

    retrieval, generation = report_dirs
    _write(retrieval, "ok", "retrieval_report.json", _retrieval())
    _write(generation, "pilot", "generation_report.json", _generation())
    _write(retrieval, "bad", "retrieval_report.json", [])
    monkeypatch.setattr(evaluation_dashboard, "DATA_DIR", retrieval.parent)
    # AppTest.from_file runs a separate module namespace. Use an explicit entry point
    # into the imported module to reuse this test's isolated report roots.
    app = AppTest.from_string(
        "from evaluation_dashboard import main\nmain()", default_timeout=15,
    ).run()
    assert not app.exception
    assert any("读取提示" in warning.value for warning in app.warning)
    assert "N/A" in app.dataframe[1].value["得分"].tolist()

    app.radio[0].set_value("Retrieval Analysis").run()
    app.text_input[0].set_value("en-05").run()
    assert not app.exception
    assert any("Retrieval Failure" in warning.value for warning in app.warning)
    assert "travel.md" in app.dataframe[1].value["来源"].tolist()

    app.radio[0].set_value("Generation Analysis").run()
    assert not app.exception
    assert app.dataframe[0].value["source_id"].tolist() == ["S1"]
    assert any("No leave evidence" in item.value for item in app.json)
    assert "N/A" in app.dataframe[1].value["得分"].tolist()

    app.radio[0].set_value("Run Comparison").run()
    assert not app.exception
    assert app.dataframe[0].value["运行 ID"].tolist() == ["ok"]

    app.radio[0].set_value("Failure Cases").run()
    assert not app.exception
    assert len(app.selectbox[1].options) == 2
