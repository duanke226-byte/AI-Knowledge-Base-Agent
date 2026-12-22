from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

import pytest

from src.config import load_config
from src.evaluation.answer_validation_acceptance import PROBES, probe_need_sources, probe_payload
from src.evaluation.v11_quality_evaluator import ScriptedProvider, aggregate, load_frozen, score
from src.evaluation.v11_quality_probes import FaultProvider, TimeoutValidator
from src.ingestion import ingest_document
from src.llm import DeepSeekProvider, LLMResponse
from src.question_workflow import run_question
from src.vector_store import QdrantVectorStore
from src.answer_validator import V4_EXAMPLE, V4_PROMPT, V4_REJECTED_EXAMPLE, V4_VERSION, validate_answer
from src.rag import citation_source_ids
from test_corrective_rag import Scorer
from test_vector_store import Fake


def test_frozen_spans_splits_and_pilot():
    manifest, docs, cases, pilot = load_frozen()
    assert manifest["version"] == "v11-quality-1.0.0"
    assert len(docs) == 27 and len(pilot) == 12
    assert Counter(case["split"] for case in cases) == {"dev": 10, "holdout": 20}
    assert len(Counter(case["category"] for case in cases)) == 10
    assert all(case["split"] == "holdout" for case in cases if case["case_id"] in pilot)


def test_failure_kept_in_task_denominator_and_no_citation_is_null():
    case = next(case for case in load_frozen()[2] if case["case_id"] == "S01")
    metrics, _ = score(case, None, {}, [], {})
    scores = aggregate([{"metrics": metrics, "failures": ["execution_error"], "model_calls": [],
                         "stages": [], "response": None}])
    assert scores["metrics"]["task_completion"] == {"value": 0, "n": 1}
    assert scores["metrics"]["recall"] == {"value": 0, "n": 1}
    assert scores["metrics"]["citation_validity"] == {"value": None, "n": 0}


@pytest.fixture
def ask_leave(tmp_path):
    from types import SimpleNamespace

    runtime = load_config("evaluation", environ={}, dense_path=tmp_path / "dense", observability_enabled=False)
    provider = Fake()
    file = Path(tmp_path) / "leave.md"
    file.write_text("Permanent employees receive 10 paid annual leave days per calendar year.\n"
                    "Leave requests must be submitted 5 business days before departure.\n"
                    "Fixed-term employees receive 6 paid annual leave days per calendar year.", encoding="utf8")
    with QdrantVectorStore(runtime.vector_store) as store:
        ingest_document(file, "audit", provider, store)

    def ask(generator, question="How many paid annual leave days do permanent employees receive?", **kwargs):
        return run_question(question, "audit", generator,
                            runtime=runtime, resources=SimpleNamespace(embedding=lambda _: provider,
                                                                      reranker=lambda _: Scorer()), **kwargs)

    return ask


def test_wrong_number_with_valid_citation_requires_publication_guard(ask_leave):
    wrong = "Permanent employees receive 25 paid annual leave days per calendar year. {source}"
    normal = ask_leave(FaultProvider(wrong))
    assert normal.response.citations and normal.response.quality.citation == "valid"
    assert normal.response.quality.semantic == "unverified" and normal.response.quality.task == "unknown"
    assert [call["role"] for call in normal.usage] == ["generator"]
    reliable = ask_leave(FaultProvider(wrong), high_reliability=True, evidence_evaluator=ScriptedProvider(),
                         answer_validator=ScriptedProvider())
    assert reliable.response.quality.semantic == "unsupported" and reliable.response.quality.publication == "withheld"
    assert reliable.response.quality.citation == "valid"
    assert not reliable.response.citations and "25" not in reliable.response.answer


@pytest.mark.parametrize("reliable", [False, True])
def test_truncation_with_valid_citation_requires_publication_guard(ask_leave, reliable):
    run = ask_leave(FaultProvider("Permanent employees receive 10 days. {source} But", finish_reason="length"),
                    high_reliability=reliable, evidence_evaluator=ScriptedProvider(), answer_validator=ScriptedProvider())
    assert run.response.status == "generation_incomplete"
    assert run.response.finish_reason == "length" and run.response.quality.generation == "incomplete"
    assert run.response.quality.task != "complete" and run.response.quality.publication == "withheld"
    assert "But" not in run.response.answer and not run.response.citations
    assert all(call["role"] != "answer_validator" for call in run.usage)


def test_validator_timeout_withholds_draft(ask_leave):
    run = ask_leave(ScriptedProvider(), fixed_corrective_strategy=True, corrective_enabled=True,
                    evidence_evaluator=ScriptedProvider(), answer_validator=TimeoutValidator())
    assert run.response.status == "validation_failed"
    assert not run.response.citations and "10" not in run.response.answer
    assert run.diagnostics.corrective.original_response.citations


def test_deepseek_finish_reason_survives_response_parsing(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake-local-test-key")

    class FakeHTTP:
        status_code = 200

        def json(self):
            return {"model": "deepseek-flash", "choices": [{"finish_reason": "length", "message": {"content": ""}}],
                    "usage": {"completion_tokens": 64}}

    monkeypatch.setattr("src.llm.requests.post", lambda *args, **kwargs: FakeHTTP())
    response = DeepSeekProvider().generate([])
    assert response.finish_reason == "length" and response.usage == {"completion_tokens": 64}


@pytest.mark.parametrize("reason,expected", [(None, "unknown"), ("new-provider-reason", "unknown"),
                                             ("content_filter", "failed")])
def test_non_normal_completion_is_never_verified(ask_leave, reason, expected):
    run = ask_leave(FaultProvider("Permanent employees receive 10 days. {source}", finish_reason=reason),
                    high_reliability=True, evidence_evaluator=ScriptedProvider(), answer_validator=ScriptedProvider())
    assert run.response.quality.generation == expected
    assert run.response.quality.publication == "withheld"
    assert run.response.quality.task != "complete"


@pytest.mark.parametrize("malformed", ["not json", '{"units": [], "need_units": [[9]]}'])
def test_invalid_high_reliability_validator_output_fails_closed(ask_leave, malformed):
    class Malformed:
        def generate(self, messages):
            return LLMResponse(malformed, "fake", "invalid", None, "stop")

    run = ask_leave(ScriptedProvider(), high_reliability=True, answer_validator=Malformed())
    assert run.response.status == "validation_failed"
    assert run.response.quality.semantic == "failed" and not run.response.citations


def test_correct_complete_answer_has_bound_need_and_citation(ask_leave):
    run = ask_leave(ScriptedProvider(), high_reliability=True)
    serialized = json.loads(json.dumps(asdict(run), allow_nan=False))
    quality = serialized["response"]["quality"]
    assert quality["task"] == "complete" and quality["publication"] == "verified"
    assert quality["needs"][0]["verified"] and quality["needs"][0]["source_ids"] == ["S1"]


@pytest.mark.parametrize("draft", ["Permanent employees receive 10 paid annual leave days. {source}",
                                  "Fixed-term employees receive 6 paid annual leave days per calendar year. {source}"])
def test_omission_and_evidence_faithful_irrelevance_are_rejected(ask_leave, draft):
    class Reject:
        def generate(self, messages):
            payload = json.loads(messages[-1]["content"])
            assert "per calendar year" in payload["evidence"][0]["text"]
            omission = "per calendar year" not in draft
            data = {"version": V4_VERSION, "units": [{"id": "U1",
                              "faithfulness": "pass", "answer_relevancy": "pass" if omission else "fail",
                              "constraint_preservation": "fail" if omission else "pass"}],
                    "unlisted_needs": "none", "unresolved_conflict": False,
                    "needs": [{"id": "N1", "coverage": "missing", "unit_ids": []}]}
            return LLMResponse(json.dumps(data), "fake", "fixture", None, "stop")

    run = ask_leave(FaultProvider(draft), high_reliability=True, evidence_evaluator=ScriptedProvider(),
                    answer_validator=Reject())
    assert run.response.status == "unsupported_answer" and run.response.quality.task != "complete"


def test_verified_partial_keeps_only_published_units(ask_leave):
    class TwoNeeds:
        def generate(self, messages):
            source = json.loads(messages[-1]["content"])["evidence"][0]["source_id"]
            data = {"needs": [{"need": "Annual leave days", "status": "supported", "source_ids": [source]},
                              {"need": "Carried-over expiry", "status": "missing", "source_ids": []}],
                    "recommended_action": None, "reason": "One known requirement"}
            return LLMResponse(json.dumps(data), "fake", "fixture", None, "stop")

    class Judge:
        def generate(self, messages):
            data = {"version": V4_VERSION, "units": [{"id": "U1",
                               "faithfulness": "pass", "answer_relevancy": "pass", "constraint_preservation": "pass"},
                              {"id": "U2",
                               "faithfulness": "fail", "answer_relevancy": "pass", "constraint_preservation": "unknown"}],
                    "unlisted_needs": "none", "unresolved_conflict": False,
                    "needs": [{"id": "N1", "coverage": "complete", "unit_ids": ["U1"]},
                              {"id": "N2", "coverage": "missing", "unit_ids": []}]}
            return LLMResponse(json.dumps(data), "fake", "fixture", None, "stop")

    run = ask_leave(FaultProvider("Permanent employees receive 10 paid annual leave days per calendar year. {source}"
                                  "\n\nCarried-over leave expires in April. {source}"), high_reliability=True,
                    evidence_evaluator=TwoNeeds(), answer_validator=Judge())
    assert run.response.quality.task == "partial" and run.response.quality.publication == "partially_verified"
    assert "April" not in run.response.answer and "无法确认" in run.response.answer
    assert run.response.quality.needs[1].need == "Carried-over expiry"
    assert [need.answered for need in run.response.quality.needs] == [True, False]
    assert [need.coverage for need in run.response.quality.needs] == ["complete", "missing"]
    assert run.response.quality.needs[1].source_ids == ()
    assert [citation.source_id for citation in run.response.citations] == ["S1"]


def test_high_reliability_no_evidence_skips_generator_and_validator(ask_leave):
    run = ask_leave(ScriptedProvider(), question="Are private helium balloons reimbursable?", high_reliability=True)
    assert run.response.status == "insufficient_evidence"
    assert run.response.quality.task == "insufficient_evidence" and run.response.quality.publication == "notice"
    assert [call["role"] for call in run.usage] == ["evidence_evaluator"]


def test_decomposed_truncation_returns_structured_withheld_response(ask_leave):
    from src.decomposition_rag import SYSTEM_PROMPT

    class Truncated(ScriptedProvider):
        def generate(self, messages):
            if messages[0]["content"] == SYSTEM_PROMPT:
                return LLMResponse('{"answers": [{"answer": "partial [S1]', "fake", "fixture", None, "length")
            return super().generate(messages)

    run = ask_leave(Truncated(), question="How many paid annual leave days do permanent employees receive; when are leave requests submitted?",
                    auto_route=True, decomposition_enabled=True)
    assert run.diagnostics.decomposition.applied
    assert run.response.quality.generation == "incomplete" and run.response.quality.publication == "withheld"
    assert len(run.response.quality.needs) == 2 and all(need.answered is None for need in run.response.quality.needs)


def _probe_verdict(probe):
    faithfulness, relevancy, coverage, constraints = probe.expected_axes
    supported = coverage in {"complete", "partial"}
    links = [["U1"] if supported and i == 0 else [] for i in range(len(probe.needs))]
    return {
        "version": V4_VERSION,
        "units": [{"id": "U1",
                   "faithfulness": faithfulness, "answer_relevancy": relevancy, "constraint_preservation": constraints}],
        "needs": [{"id": f"N{i}", "coverage": "complete" if ids else "missing", "unit_ids": ids}
                  for i, ids in enumerate(links, 1)],
        "unlisted_needs": "none",
        "unresolved_conflict": False,
    }


def _validate_probe(probe, verdict, *, need_sources=None):
    class FixedValidator:
        calls = 0

        def generate(self, messages):
            self.calls += 1
            assert messages[0]["content"] == V4_PROMPT
            payload = json.loads(messages[-1]["content"])
            assert payload["version"] == V4_VERSION
            assert payload["question"] == probe.question
            assert [need["text"] for need in payload["needs"]] == list(probe.needs)
            assert [unit["text"] for unit in payload["units"]] == list(probe.units)
            return LLMResponse(verdict if isinstance(verdict, str) else json.dumps(verdict),
                               "fake", "fixture", None, "stop")

    provider = FixedValidator()
    result = validate_answer(provider, probe_payload(probe), list(probe.units),
                             set(citation_source_ids(probe.units[0])),
                             need_sources=need_sources if need_sources is not None else probe_need_sources(probe))
    assert provider.calls == 1
    return result


@pytest.mark.parametrize("probe", PROBES, ids=lambda probe: probe.case_id)
def test_validator_dimensions_are_independent(probe):
    result = _validate_probe(probe, _probe_verdict(probe))
    assert result.status == probe.expected_status
    assert tuple(asdict(result.dimensions).values()) == probe.expected_axes


@pytest.mark.parametrize("damage", ["missing_axis", "unknown_bound", "false_coverage", "unbound_complete",
                                    "extra_source_ids", "top_level_axis", "invalid_version", "numeric_id",
                                    "unknown_unit", "duplicate_link", "duplicate_need", "unknown_need",
                                    "duplicate_unit", "wrong_evidence", "illegal_json"])
def test_malformed_or_contradictory_verdict_fails_closed(damage):
    probe = PROBES[0]
    if damage == "duplicate_need":
        probe = next(probe for probe in PROBES if probe.case_id == "partial")
    verdict = _probe_verdict(probe)
    if damage == "missing_axis":
        del verdict["units"][0]["answer_relevancy"]
    elif damage == "unknown_bound":
        verdict["units"][0]["answer_relevancy"] = "unknown"
    elif damage == "false_coverage":
        verdict["needs"][0]["coverage"] = "missing"
    elif damage == "unbound_complete":
        verdict["needs"][0]["unit_ids"] = []
    elif damage == "extra_source_ids":
        verdict["units"][0]["source_ids"] = ["S999"]
    elif damage == "top_level_axis":
        verdict["answer_relevancy"] = verdict["units"][0].pop("answer_relevancy")
    elif damage == "invalid_version":
        verdict["version"] = "answer-validator-v3-dimensions"
    elif damage == "numeric_id":
        verdict["units"][0]["id"] = 1
    elif damage == "unknown_unit":
        verdict["needs"][0]["unit_ids"] = ["U9"]
    elif damage == "duplicate_link":
        verdict["needs"][0]["unit_ids"] = ["U1", "U1"]
    elif damage == "duplicate_need":
        verdict["needs"][1]["id"] = "N1"
    elif damage == "unknown_need":
        verdict["needs"][0]["id"] = "N9"
    elif damage == "duplicate_unit":
        from dataclasses import replace

        probe = replace(probe, units=probe.units * 2)
        verdict["units"] *= 2
    elif damage == "illegal_json":
        verdict = "not json"
    result = _validate_probe(probe, verdict, need_sources=(("S2",),) if damage == "wrong_evidence" else None)
    assert result.status == "validation_failed" and result.error == "invalid_output"
    assert set(asdict(result.dimensions).values()) == {"unknown"}


def test_coherent_semantic_lie_is_outside_deterministic_validation():
    incorrect_number = PROBES[1]
    result = _validate_probe(incorrect_number, _probe_verdict(PROBES[0]))
    assert result.status == "verified"


def test_v4_prompt_example_matches_parser():
    probe = next(probe for probe in PROBES if probe.case_id == "partial")
    assert json.loads(V4_PROMPT.splitlines()[-1]) == V4_EXAMPLE
    assert _validate_probe(probe, V4_EXAMPLE).status == "partially_supported"
    assert json.dumps(V4_REJECTED_EXAMPLE, ensure_ascii=False) in V4_PROMPT.splitlines()
    numeric_error = next(probe for probe in PROBES if probe.case_id == "incorrect_number")
    result = _validate_probe(numeric_error, V4_REJECTED_EXAMPLE)
    assert result.status == "unsupported" and result.need_units == ((),)


@pytest.mark.parametrize(("case_id", "axis"), [("incorrect_number", "faithfulness"),
                                               ("missing_condition", "constraint_preservation")])
@pytest.mark.parametrize("attempted_binding", [False, True])
def test_relevant_failed_draft_never_covers_or_publishes_need(ask_leave, case_id, axis, attempted_binding):
    probe = next(probe for probe in PROBES if probe.case_id == case_id)
    verdict = _probe_verdict(probe)
    if attempted_binding:
        verdict["needs"][0] = {"id": "N1", "coverage": "partial", "unit_ids": ["U1"]}

    class Validator:
        def generate(self, messages):
            assert messages[0]["content"] == V4_PROMPT
            return LLMResponse(json.dumps(verdict), "fake", "fixture", None, "stop")

    run = ask_leave(FaultProvider(probe.units[0].replace("[S1]", "{source}")), high_reliability=True,
                    evidence_evaluator=ScriptedProvider(), answer_validator=Validator())
    result = run.diagnostics.corrective
    assert result.original_response.citations
    assert not run.response.citations
    assert run.response.status == ("validation_failed" if attempted_binding else "unsupported_answer")
    assert run.response.quality.task != "complete" and run.response.quality.publication == "withheld"
    assert all(not need.verified and not need.source_ids for need in run.response.quality.needs)
    if attempted_binding:
        assert result.validation.error == "invalid_output" and not result.validation.requirement_coverage
    else:
        assert result.validation.units[0].answer_relevancy == "pass"
        assert getattr(result.validation.units[0], axis) == "fail"
        assert result.validation.requirement_coverage == ("missing",)
        assert result.validation.need_units == ((),)
        assert not result.validation.units[0].source_ids


@pytest.mark.parametrize("override", [{"unlisted_needs": "present"}, {"unresolved_conflict": True}])
def test_v4_never_marks_unlisted_need_or_conflict_complete(override):
    probe = PROBES[0]
    result = _validate_probe(probe, {**_probe_verdict(probe), **override})
    assert result.status == "partially_supported" and not result.complete


def test_v4_timeout_withholds_draft(ask_leave):
    run = ask_leave(ScriptedProvider(), high_reliability=True, answer_validator=TimeoutValidator())
    assert run.response.status == "validation_failed"
    assert run.response.quality.publication == "withheld" and not run.response.citations
    assert [call["role"] for call in run.usage].count("answer_validator") == 1
