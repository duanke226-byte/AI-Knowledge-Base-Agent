"""Offline coverage for the fixed four-mode generation pilot."""

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from src.context_builder import ContextTokenBudget, build_context
from src.evaluation.end_to_end_evaluator import (
    CASE_IDS,
    MODES,
    _evaluate_end_to_end,
    evaluate_end_to_end,
    load_pilot,
    main,
    run_on_existing_indexes,
    write_report,
)
from src.index_maintenance import IndexUnavailableError
from src.llm import LLMTimeoutError
from src.rag import answer_question
from src.resource_diagnostics import capture_resources
from src.retrieval_pipeline import RetrievalMode, RetrievalOptions, RetrievalPipeline, RetrievalRun, RerankingPipelineError
from test_generation_evaluation import FakeLLM, _judge_json
from test_retrieval_pipeline import FakeReranker, indexes


def _synthetic_labels():
    dataset = load_pilot()
    cases = []
    for case in dataset.cases:
        case_id = case.retrieval.case_id
        labels = () if case_id == "zh-06" else (("second.txt",) if case_id == "en-05" else ("first.txt",))
        retrieval = replace(case.retrieval, relevant_sources=labels)
        cases.append(replace(case, retrieval=retrieval))
    return replace(dataset, cases=tuple(cases))


def _context_probe(dataset):
    labels = {case.retrieval.question: case for case in dataset.cases}

    def reply(payload):
        case = labels[payload["question"]]
        context = {row["source_name"]: row["source_id"] for row in payload["evidence"]}
        if not case.retrieval.expected_answerability or set(case.retrieval.relevant_sources) - context.keys():
            return "INSUFFICIENT_EVIDENCE"
        return case.reference_answer + " " + " ".join(f"[{context[source]}]" for source in case.retrieval.relevant_sources)

    return FakeLLM(reply)


def test_four_modes_isolate_context_and_grade_with_v2(indexes, monkeypatch):
    provider, store, sparse = indexes
    count_tokens = provider.count_tokens

    def strict_count(text, *, input_type):
        assert input_type in ("document", "query")
        return count_tokens(text, input_type=input_type)

    monkeypatch.setattr(provider, "count_tokens", strict_count)
    dataset = _synthetic_labels()
    generator = _context_probe(dataset)
    judge = FakeLLM(_judge_json)
    report = evaluate_end_to_end(dataset, provider, store, sparse.path, "main", generator, judge, FakeReranker(),
                                 options=RetrievalOptions(final_top_k=1), context_tokens=256)
    assert report["judge_prompt_version"] == "generation-judge-v2"
    assert report["planned_cases"] == len(report["cases"]) == len(generator.requests) == 16
    assert {(row["case_id"], row["mode"]) for row in report["cases"]} == {
        (case_id, mode) for case_id in CASE_IDS for mode in MODES
    }
    assert set(report["summary"]) == set(MODES)
    assert {settings["final_top_k"] for settings in report["modes"].values()} == {1}
    for row, request in zip(report["cases"], generator.requests, strict=True):
        assert row["context"] == request["evidence"]
        assert 0 < row["context_tokens"] <= 256
        assert len(row["context"]) == row["candidate_counts"]["final"] == 1
        assert row["response"]["retrieval"]["options"]["final_top_k"] == 1
        if row["response"]["status"] == "answered":
            citation, = row["response"]["citations"]
            context, = row["context"]
            assert (citation["source_id"], citation["source_name"]) == (context["source_id"], context["source_name"])
            assert row["citation_validation"]["verified_ids"] == ["S1"]
            assert json.loads(row["judge_api"]["raw_content"])["relevancy"] == 1
        else:
            assert row["judge_api"]["calls"] == 0 and not row["response"]["citations"]
            assert row["generator"]["raw_content"] == "INSUFFICIENT_EVIDENCE"
        if row["case_id"] == "zh-06":
            assert row["metrics"]["refusal_accuracy"] == 1
            assert row["metrics"]["faithfulness"] is None
    assert all("score" not in str(request) for request in judge.requests)
    assert report["totals"]["usage"]["generator"]["tokens"]["total_tokens"] == 160
    assert report["totals"]["usage"]["judge"]["tokens"]["total_tokens"] == 10 * len(judge.requests)


def test_private_evaluation_reuses_alignment_and_preserves_four_modes(indexes):
    provider, store, sparse = indexes
    dataset = _synthetic_labels()

    def run(private_snapshot):
        args = (dataset, provider, store, sparse.path, "main",
                _context_probe(dataset), FakeLLM(_judge_json), FakeReranker())
        if not private_snapshot:
            return evaluate_end_to_end(*args)
        return _evaluate_end_to_end(*args, private_snapshot=True, options=None,
                                    context_tokens=2048, max_context_chars=12000, stop_on_api_error=False)

    with capture_resources() as live:
        before = run(False)
    with capture_resources() as fixed:
        after = run(True)
    assert live.consistency_checks == 9 and live.consistency_reuses == 0
    assert fixed.consistency_checks == fixed.sparse_opens == 1
    assert fixed.consistency_reuses == 8
    assert before["paired_instances"] == after["paired_instances"]
    for old, new in zip(before["cases"], after["cases"], strict=True):
        for field in ("context", "metrics", "citation_validation", "candidate_counts"):
            assert old[field] == new[field]
        assert old["response"]["retrieval"]["candidates"] == new["response"]["retrieval"]["candidates"]


def test_configured_character_budget_is_used_to_generate_and_verify_evidence(indexes):
    provider, store, sparse = indexes
    dataset = _synthetic_labels()
    report = evaluate_end_to_end(dataset, provider, store, sparse.path, "main",
                                 _context_probe(dataset), FakeLLM(_judge_json), FakeReranker(),
                                 max_context_chars=105)
    assert report["configuration"]["profile"] == "evaluation"
    assert report["context_budget"]["max_chars"] == 105
    for row in report["cases"]:
        assert len(row["context"]) == 1
        assert row["citation_validation"] is not None
        assert row["outcome"] != "data_integrity_error"


def test_token_budget_keeps_exact_prefix_and_legacy_response(indexes):
    provider, store, _ = indexes
    trace = RetrievalPipeline(provider, store, RetrievalOptions())("leave", "main")
    one = json.loads(build_context(trace.results[:1]).text)
    budget = ContextTokenBudget(len(json.dumps(one, ensure_ascii=False)), len)
    limited = build_context(trace.results, token_budget=budget)
    assert json.loads(limited.text) == one
    assert len(build_context(trace.results).sources) == 2
    response = answer_question("leave", "main", provider, store, FakeLLM(lambda _: "answer [S1]"))
    assert not hasattr(response, "retrieval")
    new_response = answer_question("leave", "main", provider, store, FakeLLM(lambda _: "answer [S2]"),
                                   retrieval_strategy=lambda *_: trace, context_token_budget=budget)
    assert new_response.used_source_ids == ["S1"] and new_response.invalid_source_ids == ["S2"]


def test_malformed_judge_saved_without_retry(indexes):
    provider, store, sparse = indexes
    generator = FakeLLM(lambda _: "unsupported [S1]")
    judge = FakeLLM(lambda _: "bad-json")
    report = evaluate_end_to_end(_synthetic_labels(), provider, store, sparse.path, "main",
                                 generator, judge, FakeReranker())
    row = report["cases"][0]
    assert row["judge_failure"] and row["judge_api"]["calls"] == 1
    assert row["judge_api"]["raw_content"] == "bad-json"
    assert row["metrics"]["citation_id_validity"] == 1 and row["metrics"]["faithfulness"] is None
    assert len(judge.requests) == len(report["cases"]) == 16


def test_missing_context_leaves_correctness_null_but_allows_faithfulness(indexes):
    provider, store, sparse = indexes
    report = evaluate_end_to_end(_synthetic_labels(), provider, store, sparse.path, "main",
                                 FakeLLM(lambda _: "first [S1]"), FakeLLM(_judge_json), FakeReranker(),
                                 options=RetrievalOptions(final_top_k=1))
    row = next(item for item in report["cases"] if item["case_id"] == "en-05" and item["mode"] == "dense")
    assert row["missing_relevant_context"] and row["retrieval_failure"]
    assert row["metrics"]["answer_correctness"] is None and row["metrics"]["faithfulness"] == 1


def test_retrieval_error_and_api_error_are_separate_and_partial_report_is_saved(indexes, monkeypatch, tmp_path):
    provider, store, sparse = indexes
    original = RetrievalPipeline.__call__

    def retrieve(self, query, kb):
        if self.options.mode == RetrievalMode.DENSE:
            raise RerankingPipelineError("private diagnostic")
        return original(self, query, kb)

    class Timeout:
        def __init__(self):
            self.calls = 0

        def generate(self, messages):
            self.calls += 1
            raise LLMTimeoutError("private diagnostic")

    generator = Timeout()
    judge = FakeLLM(_judge_json)
    monkeypatch.setattr(RetrievalPipeline, "__call__", retrieve)
    report = evaluate_end_to_end(_synthetic_labels(), provider, store, sparse.path, "main",
                                 generator, judge, FakeReranker(), stop_on_api_error=True)
    first, second = report["cases"]
    assert first["retrieval_error"] and not first["generation_failure"]
    assert first["missing_relevant_context"] is None
    assert second["generation_failure"] and not second["retrieval_error"]
    assert second["context"] and second["retrieval"]["candidates"]
    assert report["stopped"]["reason"] == "LLMTimeoutError" and generator.calls == 1
    assert not judge.requests
    assert report["totals"]["usage"]["generator"]["tokens"]["total_tokens"] is None
    output = write_report(report, tmp_path)
    assert "private diagnostic" not in (output / "end_to_end_report.json").read_text(encoding="utf-8")


def test_missing_sparse_blocks_all_modes_before_generation(indexes, tmp_path):
    provider, store, _ = indexes
    generator = FakeLLM(lambda _: "unused")
    with pytest.raises(IndexUnavailableError):
        evaluate_end_to_end(_synthetic_labels(), provider, store, tmp_path / "missing", "main",
                            generator, FakeLLM(_judge_json), FakeReranker())
    assert not generator.requests and not (tmp_path / "missing").exists()


def test_no_candidates_do_not_trigger_generator_or_judge(indexes, monkeypatch):
    provider, store, sparse = indexes
    monkeypatch.setattr(RetrievalPipeline, "__call__", lambda self, *_: RetrievalRun(self.options, [], (), 0, None))
    generator, judge = FakeLLM(lambda _: "unused"), FakeLLM(_judge_json)
    report = evaluate_end_to_end(_synthetic_labels(), provider, store, sparse.path, "main",
                                 generator, judge, FakeReranker())
    assert not generator.requests and not judge.requests
    assert all(row["response"]["status"] == "no_evidence" for row in report["cases"])
    refused = [row for row in report["cases"] if row["case_id"] == "zh-06"]
    assert all(row["metrics"]["refusal_accuracy"] == 1 for row in refused)


def test_report_uses_new_directory_and_redacts_both_raw_outputs(indexes, tmp_path):
    provider, store, sparse = indexes
    existing = tmp_path / "generation_report.json"
    existing.write_text('{"historical":true}', encoding="utf-8")
    secret = "secret-value"
    report = evaluate_end_to_end(
        _synthetic_labels(), provider, store, sparse.path, "main",
        FakeLLM(lambda _: f"{secret} [S1]"), FakeLLM(_judge_json), FakeReranker(),
    )
    one = write_report(report, tmp_path, secret=secret)
    two = write_report(report, tmp_path, secret=secret)
    assert one != two and existing.read_text(encoding="utf-8") == '{"historical":true}'
    for path in (*one.iterdir(), *two.iterdir()):
        assert secret not in path.read_text(encoding="utf-8")
    restored = json.loads((one / "end_to_end_report.json").read_text(encoding="utf-8"))
    assert "[redacted]" in restored["cases"][0]["generator"]["raw_content"]
    assert "[redacted]" in restored["cases"][0]["judge_api"]["raw_content"]


def test_paid_cli_is_separately_gated(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    for args in ([], ["--allow-paid-api"]):
        with pytest.raises(SystemExit) as exc:
            main(["--index-run", "unused", *args])
        assert exc.value.code == 2


@pytest.mark.real_model
def test_real_indexes_end_to_end_with_scripted_generation(tmp_path):
    fixture = os.environ.get("RAG_PIPELINE_ACCEPTANCE_DB")
    if not fixture:
        pytest.skip("Set RAG_PIPELINE_ACCEPTANCE_DB to a closed local evaluation snapshot.")
    # This probe can inspect the labels because it validates plumbing only.
    probe = _context_probe(load_pilot())

    class NoAPICall(FakeLLM):
        def generate(self, messages):
            return replace(super().generate(messages), usage=None)

    with capture_resources() as resources:
        report = run_on_existing_indexes(
            Path(fixture), os.environ.get("RAG_PIPELINE_ACCEPTANCE_KB", "reranker-evaluation"),
            NoAPICall(probe.respond), NoAPICall(_judge_json),
        )
    assert resources.consistency_checks == 1 and resources.consistency_reuses == 8
    report["execution_mode"] = "offline_scripted_providers"
    output = write_report(report, tmp_path)
    print(output)
    assert len(report["cases"]) == 16 and report["stopped"] is None
    assert not report["totals"]["failures"]["retrieval_error"]
    assert not report["totals"]["failures"]["generation_failure"]
    assert not report["totals"]["failures"]["judge_failure"]
    assert report["totals"]["usage"]["generator"]["tokens"]["total_tokens"] is None
    for row in report["cases"]:
        assert row["context_tokens"] <= report["context_budget"]["max_tokens"]
        if row["case_id"] == "zh-06":
            assert row["response"]["status"] == "insufficient_evidence" and row["judge_api"]["calls"] == 0
        if row["case_id"] == "en-05" and row["mode"].endswith("reranker"):
            assert row["citation_validation"]["verified_ids"] == ["S1"]
        if row["case_id"] == "ja-04" and row["mode"].endswith("reranker"):
            assert row["citation_validation"]["verified_ids"] == ["S1", "S3"]
