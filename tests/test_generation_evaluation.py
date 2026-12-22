import json
import os
from dataclasses import replace

import pytest

from src.evaluation.dataset import DatasetError, EvaluationCase, EvaluationDataset, load_dataset
from src.evaluation.generation_dataset import GenerationCase, GenerationDataset, load_generation_dataset
from src.evaluation.generation_evaluator import _verify_evidence, evaluate_generation, main, render_markdown
from src.evaluation.generation_judge import JSONJudge, JudgeOutputError, parse_judgment
from src.evaluation.retrieval_evaluator import ROOT
from src.ingestion import ingest_document
from src.llm import LLMResponse
from src.rag import answer_question
from src.vector_store import QdrantVectorStore, VectorStoreConfig
from test_vector_store import Fake


class FakeLLM:
    def __init__(self, respond):
        self.respond = respond
        self.requests = []

    def generate(self, messages):
        payload = json.loads(messages[-1]["content"])
        self.requests.append(payload)
        return LLMResponse(self.respond(payload), "test", "fake", {"total_tokens": 10}, "stop")


@pytest.fixture
def store(tmp_path):
    embedding = Fake()
    with QdrantVectorStore(VectorStoreConfig(tmp_path / "db")) as db:
        for name, body in (("annual.txt", "leave: 10 days"), ("expenses.txt", "Hotel reimbursement: 650 yuan.")):
            path = tmp_path / name
            path.write_text(body, encoding="utf-8")
            ingest_document(path, "evaluation", embedding, db)
        yield embedding, db


def _case(sources=("annual.txt",), question="How many leave days?", facts=("10 days",)):
    return GenerationCase(EvaluationCase("case-1", question, sources, bool(sources)),
                          "; ".join(facts) if facts else None, facts)


def _judge_json(payload, *, faithful=True, relevance=1, correct=True, support=True, material_error=False,
                relevancy_reason="The answer directly addresses the question."):
    return json.dumps({
        "claims": [{"text": payload["answer"], "supported": faithful, "reason": "Evidence assessment.",
                    "citation_support": dict.fromkeys(payload["verified_citations"], support)}],
        "relevancy": relevance, "relevancy_reason": relevancy_reason,
        "facts_covered": [correct] * len(payload["required_facts"]),
        "material_error": material_error, "reason": "Compared against actual evidence.",
        "failures": [] if faithful else ["Unsupported statement."],
    })


def _run(store, case, answer, judge_reply=_judge_json, top_k=5, knowledge_base="evaluation"):
    embedding, db = store
    generator = FakeLLM(answer if callable(answer) else lambda _: answer)
    judge = FakeLLM(judge_reply)
    dataset = GenerationDataset("generation-v1", "retrieval-v1", (case,))
    report = evaluate_generation(dataset, embedding, db, knowledge_base, generator, JSONJudge(judge), top_k=top_k)
    return report, report["cases"][0], generator, judge


@pytest.mark.parametrize(("answer_text", "options", "expected"), [
    ("10 days", {}, (1, 1, 1, 1)),
    ("10 days", {"faithful": False, "support": False}, (0, 1, 1, 0)),
    ("12 days", {"faithful": False, "correct": False, "support": False, "material_error": True}, (0, 1, 0, 0)),
    ("Reimbursements are 650 yuan", {"relevance": 0, "correct": False}, (1, 0, 0, 1)),
    ("10 days", {"support": False}, (1, 1, 1, 0)),
])
def test_semantic_scores_are_independent(store, answer_text, options, expected):
    def answer(payload):
        name = "expenses.txt" if options.get("relevance") == 0 else "annual.txt"
        source = next(item["source_id"] for item in payload["evidence"] if item["source_name"] == name)
        return f"{answer_text} [{source}]"

    report, row, generator, judge = _run(store, _case(), answer, lambda data: _judge_json(data, **options))
    metrics = row["metrics"]
    assert tuple(metrics[name] for name in ("faithfulness", "answer_relevancy", "answer_correctness",
                                            "citation_support_rate")) == expected
    assert metrics["citation_id_validity"] == 1
    assert ("irrelevant_answer" in row["failures"]) == (expected[1] == 0)
    assert row["context"] == generator.requests[0]["evidence"]
    assert len(judge.requests) == 1 and "score" not in str(judge.requests[0])
    restored = json.loads(json.dumps(report, allow_nan=False))
    assert restored["cases"][0]["response"]["answer"] == row["response"]["answer"]
    assert restored["usage"]["generator"]["usage"] == {"total_tokens": 10}
    assert "## 逐题记录" in render_markdown(restored)


def test_invalid_citation_and_multilingual_multi_source(store):
    case = _case(("annual.txt", "expenses.txt"), "年休と出張費用の上限は？", ("年休は10日", "650元"))
    _, row, _, judge = _run(store, case, "年休は10日 [S1]。出張費は650元 [S2] [S999]。")
    assert row["response"]["status"] == "invalid_citation"
    assert row["citation_validation"]["invalid_ids"] == ["S999"]
    assert row["metrics"]["citation_id_validity"] == 0
    assert not row["response"]["citations"]
    assert "650元" not in row["response"]["answer"]
    assert not judge.requests


@pytest.mark.parametrize(("question", "claim", "relevancy_reason", "faithful", "relevance"), [
    pytest.param("When does carried-over leave expire?", "Leave can be carried forward for 12 months.",
                 "It directly provides the requested carryover duration.", False, 1, id="on_topic_unsupported"),
    pytest.param("How many leave days do employees get?", "Hotel reimbursement is 650 yuan.",
                 "It addresses hotel expenses and does not give a leave allowance.", True, 0,
                 id="supported_off_topic"),
])
def test_adversarial_relevancy_and_faithfulness(store, question, claim, relevancy_reason, faithful, relevance):
    def answer(payload):
        source = next(item["source_id"] for item in payload["evidence"] if item["source_name"] == "expenses.txt")
        return f"{claim} [{source}]"

    def judge_reply(payload):
        assert payload["question"] == question
        assert payload["answer"].startswith(claim)
        assert any("650 yuan" in item["text"] for item in payload["context"])
        assert all("12 months" not in item["text"] for item in payload["context"])
        return _judge_json(payload, faithful=faithful, relevance=relevance, correct=False,
                           support=faithful, relevancy_reason=relevancy_reason)

    _, row, _, judge = _run(store, _case(question=question), answer, judge_reply)
    assert len(judge.requests) == 1
    assert row["judge"]["prompt_version"] == "generation-judge-v2"
    assert row["judge"]["result"]["relevancy_reason"] == relevancy_reason
    assert row["metrics"]["answer_relevancy"] == relevance
    assert row["metrics"]["faithfulness"] == int(faithful)
    assert row["metrics"]["answer_correctness"] == 0
    assert row["metrics"]["citation_id_validity"] == 1
    assert row["metrics"]["citation_support_rate"] == int(faithful)


def test_existing_id_with_wrong_source_metadata_is_invalid(store):
    embedding, db = store
    generator = FakeLLM(lambda _: "10 days [S1]")
    response = answer_question("leave?", "evaluation", embedding, db, generator)
    forged = replace(response.citations[0], start_offset=99)
    observed, valid = _verify_evidence(replace(response, citations=[forged]),
                                       generator.requests[0]["evidence"])
    assert observed == ["S1"] and valid == []


def test_refusals_and_missing_context(store):
    _, row, _, judge = _run(store, _case((), "产假多少天？", ()), "INSUFFICIENT_EVIDENCE")
    assert row["outcome"] == "insufficient_evidence" and not judge.requests
    assert row["metrics"]["refusal_accuracy"] == 1
    assert row["metrics"]["faithfulness"] is row["metrics"]["answer_correctness"] is None
    _, row, _, _ = _run(store, _case(), "INSUFFICIENT_EVIDENCE")
    assert row["metrics"]["refusal_accuracy"] == row["metrics"]["answer_correctness"] == 0
    _, row, generator, _ = _run(store, _case(), "unused", knowledge_base="empty")
    assert row["response"]["status"] == "no_evidence" and not generator.requests
    assert row["outcome"] == "retrieval_failure" and row["metrics"]["refusal_accuracy"] is None
    _, row, _, judge = _run(store, _case(("expenses.txt",)), "10 days [S1]", top_k=1)
    assert row["outcome"] == "retrieval_failure" and row["missing_context_sources"] == ["expenses.txt"]
    assert row["metrics"]["faithfulness"] == 1 and row["metrics"]["answer_correctness"] is None
    assert not judge.requests[0]["evaluate_correctness"]
    assert judge.requests[0]["reference_answer"] is None


def test_invalid_judge_json_is_reported_without_retry(store):
    report, row, _, judge = _run(store, _case(), "10 days [S1]", lambda _: "invalid-json")
    assert len(judge.requests) == 1 and "judge_error" in row["failures"]
    assert row["judge"]["usage"] == {"total_tokens": 10}
    assert report["failure_case_ids"] == ["case-1"]
    assert row["metrics"]["faithfulness"] is None
    assert row["metrics"]["citation_id_validity"] == 1


@pytest.mark.parametrize("relevance", [1.01, -1, True, float("nan")])
def test_judge_rejects_illegal_scores(relevance):
    payload = {"answer": "text", "verified_citations": [], "evaluate_correctness": False, "required_facts": []}
    with pytest.raises(JudgeOutputError):
        parse_judgment(_judge_json(payload, relevance=relevance), payload)


def test_judge_requires_separate_relevancy_reason():
    payload = {"answer": "text", "verified_citations": [], "evaluate_correctness": False, "required_facts": []}
    judgment = json.loads(_judge_json(payload))
    del judgment["relevancy_reason"]
    with pytest.raises(JudgeOutputError):
        parse_judgment(json.dumps(judgment), payload)


def test_missing_required_facts_or_mismatched_labels(tmp_path):
    retrieval = EvaluationDataset("v1", (_case().retrieval,))
    row = {"case_id": "case-1", "dataset_version": "g1", "retrieval_dataset_version": "v1",
           "expected_answerability": True, "relevant_sources": ["annual.txt"], "reference_answer": "10 days"}
    path = tmp_path / "dataset.jsonl"
    path.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(DatasetError, match="required_facts"):
        load_generation_dataset(path, retrieval)
    path.write_text(json.dumps({**row, "required_facts": ["10 days"], "relevant_sources": ["other.txt"]}), encoding="utf-8")
    with pytest.raises(DatasetError, match="不一致"):
        load_generation_dataset(path, retrieval)


def test_versioned_fixture_has_all_18_cases():
    retrieval = load_dataset(ROOT / "evaluation" / "retrieval_v1.jsonl")
    dataset = load_generation_dataset(ROOT / "evaluation" / "datasets" / "generation_v1.jsonl", retrieval)
    assert len(dataset.cases) == 18
    assert [case.retrieval for case in dataset.cases] == list(retrieval.cases)
    assert sum(case.reference_answer is None for case in dataset.cases) == 3


def test_cli_requires_paid_opt_in_and_review():
    with pytest.raises(SystemExit) as exc:
        main(["--case-id", "zh-01"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        main(["--allow-paid-api", "--max-cases", "4"])
    assert exc.value.code == 2


@pytest.mark.real_api
def test_paid_generation_judge_pilot(tmp_path, monkeypatch):
    if os.environ.get("ALLOW_GENERATION_EVAL_PAID") != "1":
        pytest.skip("Explicit authorization required for the generation and judge calls.")
    monkeypatch.setattr("src.evaluation.generation_evaluator.OUTPUT_ROOT", tmp_path)
    assert main(["--allow-paid-api", "--case-id", "zh-01", "--max-cases", "1"]) == 0
    report_path, = tmp_path.glob("*/generation_report.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    row, = report["cases"]
    assert row["response"]["status"] == "answered"
    assert row["judge"]["result"]["claims"]
